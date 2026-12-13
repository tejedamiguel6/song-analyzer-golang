package main

// ChatGPT hand-off: analyze songs with a ChatGPT subscription instead of the
// API. -export saves the recording, a ready-to-paste prompt and the details
// needed to line the answer up (offset, DSP beat grid) in <out>/chatgpt/.
// After asking ChatGPT, -import takes its reply (from the .reply.txt file or
// the clipboard) through the same steps as an API result, then deletes the
// export.

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// exportMode is set from -export.
var exportMode bool

func chatgptDir(outDir string) string { return filepath.Join(outDir, "chatgpt") }

// exportFiles are the paths of one export. The prompt, details and reply
// are named after the song so you can find them; the audio gets a neutral
// name (recording-N.mp3) so the model can't tell which song it is hearing.
type exportFiles struct{ Base, MP3, Prompt, Meta, Reply string }

func exportPathsFromMeta(metaPath string) exportFiles {
	b := strings.TrimSuffix(metaPath, ".meta.json")
	f := exportFiles{Base: b, MP3: b + ".mp3", Prompt: b + ".prompt.txt", Meta: metaPath, Reply: b + ".reply.txt"}
	if m, err := readMeta(metaPath); err == nil && m.AudioFile != "" {
		f.MP3 = filepath.Join(filepath.Dir(metaPath), filepath.Base(m.AudioFile))
	}
	return f
}

// neutralAudioName returns the first recording-N.mp3 not already in dir.
func neutralAudioName(dir string) string {
	for n := 1; ; n++ {
		name := fmt.Sprintf("recording-%d.mp3", n)
		if _, err := os.Stat(filepath.Join(dir, name)); os.IsNotExist(err) {
			return name
		}
	}
}

// chatgptPrompt is the full text to paste into ChatGPT with the MP3 attached.
func chatgptPrompt(prompt string) string {
	return instructions + "\n\n" + prompt + " The recording is the attached MP3. Reply with the JSON object only."
}

func saveExport(outDir string, rec *Recording, prompt string) error {
	dir := chatgptDir(outDir)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	b := filepath.Join(dir, resultBase(rec.Name, rec.Artist))
	audio := neutralAudioName(dir)
	if old, err := readMeta(b + ".meta.json"); err == nil && old.AudioFile != "" {
		audio = filepath.Base(old.AudioFile) // re-export of the same song: reuse its name
	}
	f := exportFiles{Base: b, MP3: filepath.Join(dir, audio), Prompt: b + ".prompt.txt", Meta: b + ".meta.json", Reply: b + ".reply.txt"}
	meta, err := json.MarshalIndent(pendingMeta{
		AudioFile:  audio,
		Name:       rec.Name,
		Artist:     rec.Artist,
		OffsetS:    rec.OffsetS,
		DurationS:  rec.DurationS,
		LabelsPath: rec.LabelsPath,
		Profile:    rec.Profile,
		SavedAt:    time.Now(),
	}, "", "  ")
	if err != nil {
		return err
	}
	for _, w := range []struct {
		path string
		data []byte
	}{
		{f.MP3, rec.MP3},
		{f.Prompt, []byte(chatgptPrompt(prompt))},
		{f.Meta, meta},
		{f.Reply, nil},
	} {
		if err := os.WriteFile(w.path, w.data, 0o600); err != nil {
			return err
		}
	}
	fmt.Printf(`Exported for ChatGPT (no API call made). The audio has a neutral name so the test stays blind:
  audio:  %s   (this is “%s”)
  prompt: %s
Next:
  1. In ChatGPT (GPT-6.3 Astra), attach the MP3 and paste the whole prompt file.
  2. Copy ChatGPT's reply, then run:  go run ./cmd/astra-test -import
     (or paste the reply into %s first)
`, f.MP3, filepath.Base(b), f.Prompt, filepath.Base(f.Reply))
	return nil
}

// listExports returns export metadata files whose name contains filter
// (case-insensitive; "" matches all).
func listExports(outDir, filter string) ([]string, error) {
	paths, err := filepath.Glob(filepath.Join(chatgptDir(outDir), "*.meta.json"))
	if err != nil {
		return nil, err
	}
	var out []string
	for _, p := range paths {
		if strings.Contains(strings.ToLower(filepath.Base(p)), strings.ToLower(filter)) {
			out = append(out, p)
		}
	}
	sort.Strings(out)
	return out, nil
}

// clipboard reads the macOS clipboard; replaced in tests.
var clipboard = func() (string, error) {
	out, err := exec.Command("pbpaste").Output()
	return string(out), err
}

// importExports finishes exports matching filter. Each reply comes from its
// .reply.txt when that file has text; otherwise, when exactly one export
// matches, from the clipboard. A reply that doesn't parse leaves the export
// in place so it can be fixed and imported again.
func importExports(outDir, filter string) (imported int, err error) {
	metas, err := listExports(outDir, filter)
	if err != nil {
		return 0, err
	}
	if len(metas) == 0 {
		if filter != "" {
			return 0, fmt.Errorf("no exported song matches %q in %s", filter, chatgptDir(outDir))
		}
		return 0, fmt.Errorf("nothing to import: no exports in %s (record one with -listen -export)", chatgptDir(outDir))
	}

	var problems []string
	for _, meta := range metas {
		f := exportPathsFromMeta(meta)
		label := filepath.Base(f.Base)

		reply, _ := os.ReadFile(f.Reply)
		text, from := strings.TrimSpace(string(reply)), filepath.Base(f.Reply)
		if text == "" {
			if len(metas) > 1 {
				problems = append(problems, fmt.Sprintf("%s: no reply yet (paste it into %s, or run -import %q to use the clipboard)",
					label, filepath.Base(f.Reply), label))
				continue
			}
			clip, cerr := clipboard()
			if cerr != nil {
				return imported, fmt.Errorf("%s: reading the clipboard: %w", label, cerr)
			}
			text, from = strings.TrimSpace(clip), "the clipboard"
		}
		if _, perr := parseSongMap(text); perr != nil {
			problems = append(problems, fmt.Sprintf("%s: the reply in %s isn't a song map (%v); copy ChatGPT's whole JSON reply and try again",
				label, from, perr))
			continue
		}

		rec, lerr := recordingFromMeta(f.Meta)
		if lerr != nil {
			problems = append(problems, fmt.Sprintf("%s: %v", label, lerr))
			continue
		}
		fmt.Printf("\n━━━ import: %s (reply from %s) ━━━\n", label, from)
		if ferr := finishResult(rec, text, outDir, map[string]any{
			"source": "chatgpt",
			"model":  "ChatGPT (GPT-6.3 Astra)",
		}); ferr != nil {
			problems = append(problems, fmt.Sprintf("%s: %v", label, ferr))
			continue
		}
		for _, p := range []string{f.MP3, f.Prompt, f.Meta, f.Reply} {
			os.Remove(p)
		}
		imported++
	}
	if len(problems) > 0 {
		return imported, fmt.Errorf("%s", strings.Join(problems, "\n"))
	}
	return imported, nil
}

// recordingFromMeta rebuilds the details of an export (no audio needed).
func recordingFromMeta(metaPath string) (*Recording, error) {
	m, err := readMeta(metaPath)
	if err != nil {
		return nil, err
	}
	return &Recording{
		Name:       m.Name,
		Artist:     m.Artist,
		Profile:    m.Profile,
		DurationS:  m.DurationS,
		OffsetS:    m.OffsetS,
		LabelsPath: m.LabelsPath,
	}, nil
}
