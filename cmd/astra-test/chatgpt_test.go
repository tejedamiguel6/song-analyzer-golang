package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	analyzer "github.com/tejedamiguel6/song-analyzer-golang"
)

const chatgptReply = "Here is the map:\n```json\n" +
	`{"bpm": 110, "key": "E minor", "sections": [
		{"start_s": 0, "end_s": 18.9, "label": "intro"},
		{"start_s": 18.9, "end_s": 36.4, "label": "verse"},
		{"start_s": 36.4, "end_s": 53.8, "label": "chorus"},
		{"start_s": 53.8, "end_s": 71.3, "label": "verse"}],
	 "events": [{"time_s": 27.1, "type": "vocal_in", "confidence": 0.9}]}` + "\n```"

func exportSong(t *testing.T, out, name string) exportFiles {
	t.Helper()
	exportMode = true
	defer func() { exportMode = false }()
	rec := &Recording{
		Name: name, Artist: "Chromatics", MP3: []byte("fake mp3"),
		Profile:   &analyzer.TrackProfile{BPM: 105.5, TempoConfidence: 0.49},
		DurationS: 150, OffsetS: 11.4,
	}
	// No client: export must not touch the API.
	if _, err := analyzeRecording(nil, rec, out, false, false); err != nil {
		t.Fatal(err)
	}
	return exportPathsFromMeta(filepath.Join(chatgptDir(out), resultBase(name, "Chromatics")+".meta.json"))
}

func TestExportWritesFilesWithoutAPICall(t *testing.T) {
	out := t.TempDir()
	f := exportSong(t, out, "Shadow")
	if b, _ := os.ReadFile(f.MP3); string(b) != "fake mp3" {
		t.Errorf("mp3 = %q", b)
	}
	prompt, _ := os.ReadFile(f.Prompt)
	if !strings.HasPrefix(string(prompt), instructions) || !strings.Contains(string(prompt), "attached MP3") {
		t.Errorf("prompt file doesn't hold the full instructions")
	}
	if _, err := os.Stat(f.Reply); err != nil {
		t.Errorf("empty reply file should exist: %v", err)
	}
}

func TestImportFromReplyFile(t *testing.T) {
	out := t.TempDir()
	f := exportSong(t, out, "In The City")
	os.WriteFile(f.Reply, []byte(chatgptReply), 0o600)

	n, err := importExports(out, "")
	if err != nil || n != 1 {
		t.Fatalf("n=%d err=%v", n, err)
	}
	b, err := os.ReadFile(resultPath(out, "In The City", "Chromatics"))
	if err != nil {
		t.Fatal(err)
	}
	var r struct {
		Source  string  `json:"source"`
		SongMap SongMap `json:"song_map"`
		Grid    Grid    `json:"grid"`
	}
	json.Unmarshal(b, &r)
	if r.Source != "chatgpt" {
		t.Errorf("source = %q", r.Source)
	}
	// Times moved onto the song's clock by the 11.4 s offset.
	if got := r.SongMap.Sections[1].StartS; got < 30.29 || got > 30.31 {
		t.Errorf("verse start = %v, want 30.3", got)
	}
	// Weak DSP tempo that disagrees: snapped to ChatGPT's 110 BPM.
	if r.Grid.Source != "astra" || r.Grid.BPM != 110 {
		t.Errorf("grid = %+v", r.Grid)
	}
	for _, p := range []string{f.MP3, f.Prompt, f.Meta, f.Reply} {
		if _, err := os.Stat(p); !os.IsNotExist(err) {
			t.Errorf("%s should be deleted after import", p)
		}
	}
	if !alreadyMapped(out, "In The City", "Chromatics") {
		t.Error("imported song should count as mapped")
	}
}

func TestImportFromClipboardAndBadReply(t *testing.T) {
	out := t.TempDir()
	f := exportSong(t, out, "Shadow")
	defer func(c func() (string, error)) { clipboard = c }(clipboard)

	// A clipboard without a song map leaves the export in place.
	clipboard = func() (string, error) { return "some other copied text", nil }
	if n, err := importExports(out, ""); n != 0 || err == nil || !strings.Contains(err.Error(), "isn't a song map") {
		t.Fatalf("bad reply: n=%d err=%v", n, err)
	}
	if _, err := os.Stat(f.MP3); err != nil {
		t.Fatal("export should survive a bad reply")
	}

	clipboard = func() (string, error) { return chatgptReply, nil }
	if n, err := importExports(out, ""); n != 1 || err != nil {
		t.Fatalf("clipboard import: n=%d err=%v", n, err)
	}
}

func TestImportWithSeveralExports(t *testing.T) {
	out := t.TempDir()
	a := exportSong(t, out, "Shadow")
	exportSong(t, out, "Cherry")
	defer func(c func() (string, error)) { clipboard = c }(clipboard)
	clipboard = func() (string, error) { return chatgptReply, nil }

	// With two exports and no reply files, the clipboard is ambiguous.
	n, err := importExports(out, "")
	if n != 0 || err == nil || strings.Count(err.Error(), "no reply yet") != 2 {
		t.Fatalf("n=%d err=%v", n, err)
	}
	// Naming one makes the clipboard unambiguous.
	if n, err := importExports(out, "cherry"); n != 1 || err != nil {
		t.Fatalf("filtered: n=%d err=%v", n, err)
	}
	// A reply file works without naming.
	os.WriteFile(a.Reply, []byte(chatgptReply), 0o600)
	if n, err := importExports(out, ""); n != 1 || err != nil {
		t.Fatalf("reply file: n=%d err=%v", n, err)
	}
	if _, err := importExports(out, ""); err == nil || !strings.Contains(err.Error(), "nothing to import") {
		t.Fatalf("empty: err=%v", err)
	}
	if _, err := importExports(out, "nope"); err == nil || !strings.Contains(err.Error(), "matches") {
		t.Fatalf("no match: err=%v", err)
	}
}

func TestExportIsBlind(t *testing.T) {
	out := t.TempDir()
	a := exportSong(t, out, "Shadow")
	b := exportSong(t, out, "Cherry")
	if filepath.Base(a.MP3) != "recording-1.mp3" || filepath.Base(b.MP3) != "recording-2.mp3" {
		t.Fatalf("audio names = %s, %s", filepath.Base(a.MP3), filepath.Base(b.MP3))
	}
	for _, f := range []exportFiles{a, b} {
		prompt, _ := os.ReadFile(f.Prompt)
		for _, giveaway := range []string{"Shadow", "Cherry", "Chromatics"} {
			if strings.Contains(string(prompt), giveaway) || strings.Contains(filepath.Base(f.MP3), giveaway) {
				t.Errorf("%q leaks into what the model sees (%s)", giveaway, filepath.Base(f.MP3))
			}
		}
	}
	// Re-exporting a song keeps its audio name instead of piling up files.
	if again := exportSong(t, out, "Shadow"); again.MP3 != a.MP3 {
		t.Errorf("re-export audio = %s, want %s", again.MP3, a.MP3)
	}
	// Import removes the neutrally named audio too.
	os.WriteFile(a.Reply, []byte(chatgptReply), 0o600)
	if n, err := importExports(out, "shadow"); n != 1 || err != nil {
		t.Fatalf("n=%d err=%v", n, err)
	}
	if _, err := os.Stat(a.MP3); !os.IsNotExist(err) {
		t.Error("recording-1.mp3 should be deleted after import")
	}
	if _, err := os.Stat(b.MP3); err != nil {
		t.Error("the other export's audio must be left alone")
	}
}
