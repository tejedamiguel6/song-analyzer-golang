// Command astra-test is a one-off bake-off: it sends whole songs to OpenAI's
// GPT-6.3 Astra (audio input via the Responses API), asks for a detailed
// song map (sections, drops, instrument and vocal entries, energy curve),
// and snaps every timestamp onto the beat grid measured by this package's
// DSP analyzer. If you write down your own timings for a song, it scores
// Astra against them.
//
// Usage:
//
//	export OPENAI_API_KEY=...
//	go run ./cmd/astra-test song1.mp3 song2.m4a   # from files
//	go run ./cmd/astra-test -listen               # record what Spotify plays
//	go run ./cmd/astra-test -listen -device "Studio Display"   # via a mic (e.g. Sonos)
//
// Listen mode records one song through BlackHole while it plays, keeps the
// audio in memory only, and uses the Spotify desktop app (via AppleScript)
// to name the song and put every timestamp on the song's own clock.
//
// Optional ground truth: next to song1.mp3, create song1.labels.txt with one
// moment per line, e.g. "1:04.5 drop" or "64.5 drop" (# starts a comment).
// In listen mode, pass it with -labels.
//
// Requires ffmpeg and ffprobe on PATH, and PortAudio for -listen
// (brew install portaudio ffmpeg).
package main

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	analyzer "github.com/tejedamiguel6/song-analyzer-golang"
)

const (
	responsesURL = "https://api.openai.com/v1/responses"

	// Approximate list prices (USD per million tokens) from launch coverage
	// of GPT-6.3 Astra; check OpenAI's pricing page before relying on them.
	priceInPerM  = 8.0
	priceOutPerM = 40.0

	// Inline data URLs are capped at 50 MiB including base64 overhead.
	maxInlineBytes = 36 << 20
	// Astra accepts recordings up to 20 minutes.
	maxDurationSec = 20 * 60
)

// SongMap is what Astra is asked to return.
type SongMap struct {
	BPM           float64   `json:"bpm"`
	Key           string    `json:"key"`
	TimeSignature string    `json:"time_signature"`
	Genre         []string  `json:"genre"`
	KnownTrack    bool      `json:"known_track"`
	TrackGuess    string    `json:"track_guess"`
	Sections      []Section `json:"sections"`
	Events        []Event   `json:"events"`
	EnergyCurve   []Energy  `json:"energy_curve"`
	Notes         string    `json:"notes"`
}

type Section struct {
	StartS      float64 `json:"start_s"`
	EndS        float64 `json:"end_s"`
	Label       string  `json:"label"`
	Energy      float64 `json:"energy"`
	Description string  `json:"description"`
	SnappedS    float64 `json:"snapped_s,omitempty"`
	Beat        int     `json:"beat,omitempty"`
}

type Event struct {
	TimeS       float64 `json:"time_s"`
	Type        string  `json:"type"`
	Instrument  string  `json:"instrument"`
	Description string  `json:"description"`
	Confidence  float64 `json:"confidence"`
	SnappedS    float64 `json:"snapped_s,omitempty"`
	Beat        int     `json:"beat,omitempty"`
}

type Energy struct {
	TimeS  float64 `json:"time_s"`
	Energy float64 `json:"energy"`
}

type Usage struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
}

func (u Usage) CostUSD() float64 {
	return float64(u.InputTokens)/1e6*priceInPerM + float64(u.OutputTokens)/1e6*priceOutPerM
}

// Label is one ground-truth moment from a .labels.txt file.
type Label struct {
	TimeS float64
	Name  string
}

const instructions = `You are the music analyst for a beat-synced stage-lighting rig. Listen to the ENTIRE recording and map its structure so lights can change exactly when the music does.

Return STRICT JSON only (no markdown, no prose) with this shape:
{
  "bpm": number,
  "key": "e.g. F# minor",
  "time_signature": "e.g. 4/4",
  "genre": ["..."],
  "known_track": boolean,          // true only if you recognize this specific recording
  "track_guess": "Title - Artist", // "" if unknown
  "sections": [
    {"start_s": number, "end_s": number,
     "label": "intro|verse|pre-chorus|chorus|build|drop|breakdown|bridge|solo|outro|other",
     "energy": number,             // 0-1
     "description": "what is playing, briefly"}
  ],
  "events": [
    {"time_s": number,
     "type": "drop|build_start|riser|impact|instrument_in|instrument_out|vocal_in|vocal_out|silence|key_change|tempo_change|other",
     "instrument": "e.g. kick, bass, synth lead, guitar; \"\" if n/a",
     "description": "brief",
     "confidence": number}         // 0-1
  ],
  "energy_curve": [{"time_s": number, "energy": number}],  // one point every ~5 s
  "notes": "anything else useful for lighting"
}

Rules:
- All times are seconds from the start of THIS recording, to 0.1 s precision.
- Sections must be contiguous and cover the whole recording.
- Report what you actually hear. Do not fill in structure from memory of the song.
- Use only this audio: do not search the web or look up the song, its tempo or its key.
- Prefer fewer, confident events over many guesses; include every drop, build, and entry or exit of a main instrument or the vocals.`

func main() {
	model := flag.String("model", "gpt-6.3-astra", "OpenAI model ID")
	effort := flag.String("effort", "medium", "reasoning effort: low, medium, high, xhigh, max")
	outDir := flag.String("out", "astra-results", "directory for JSON results")
	dryRun := flag.Bool("dry-run", false, "decode and run DSP only; do not call the API")
	hint := flag.Bool("hint", false, "tell Astra the DSP-measured BPM and key (off = blind test)")
	listen := flag.Bool("listen", false, "record one song from Spotify through BlackHole instead of reading files")
	device := flag.String("device", "BlackHole", "audio input for -listen: BlackHole for audio played on this Mac, or a mic name (e.g. \"Studio Display\") to hear speakers like Sonos")
	labels := flag.String("labels", "", "ground-truth timings file for -listen mode")
	noSpotify := flag.Bool("no-spotify", false, "in -listen mode, don't read the Spotify app (use when playing from something else)")
	retry := flag.Bool("retry", false, "resend recordings saved after a failed Astra call (in <out>/pending)")
	force := flag.Bool("force", false, "analyze songs again even if they already have a song map")
	flag.StringVar(&gridMode, "grid", "auto", "beat grid to snap to: auto (DSP unless its confidence is low and it disagrees with Astra), dsp, or astra")
	regrid := flag.Bool("regrid", false, "re-snap existing results in <out> to the beat grid (no API calls)")
	flag.BoolVar(&exportMode, "export", false, "with -listen or files: save the MP3 and a prompt for ChatGPT instead of calling the API")
	doImport := flag.Bool("import", false, "finish ChatGPT exports from their reply (.reply.txt or clipboard); optional song name filter as argument")
	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "usage: astra-test [flags] song.mp3 [song2.m4a ...]\n       astra-test [flags] -listen [-export]\n       astra-test [flags] -retry\n       astra-test [flags] -regrid\n       astra-test [flags] -import [song name]\n\n")
		flag.PrintDefaults()
	}
	flag.Parse()
	switch gridMode {
	case "auto", "dsp", "astra":
	default:
		fmt.Fprintln(os.Stderr, "-grid must be auto, dsp or astra")
		os.Exit(2)
	}
	hasFiles := flag.NArg() > 0 && !*doImport
	modes := 0
	for _, on := range []bool{*listen, *retry, *regrid, *doImport, hasFiles} {
		if on {
			modes++
		}
	}
	if modes != 1 || (exportMode && !*listen && !hasFiles) || (*doImport && flag.NArg() > 1) {
		flag.Usage()
		os.Exit(2)
	}

	if *regrid {
		if err := regridResults(*outDir); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	if *doImport {
		n, err := importExports(*outDir, flag.Arg(0))
		fmt.Printf("\nImported %d song(s).\n", n)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}

	apiKey := os.Getenv("OPENAI_API_KEY")
	if apiKey == "" {
		apiKey = envFileValue(".env", "OPENAI_API_KEY")
	}
	if apiKey == "" && !*dryRun && !exportMode {
		fmt.Fprintln(os.Stderr, "OPENAI_API_KEY is not set. Export it, or put OPENAI_API_KEY=... in a .env file here (or pass -dry-run).")
		os.Exit(2)
	}
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	client := &Client{
		URL:    responsesURL,
		APIKey: apiKey,
		Model:  *model,
		Effort: *effort,
		HTTP:   &http.Client{Timeout: 20 * time.Minute},
	}

	var total Usage
	failed := 0
	run := func(label string, load func() (*Recording, error)) {
		fmt.Printf("\n━━━ %s ━━━\n", label)
		rec, err := load()
		if err == nil {
			var u Usage
			u, err = analyzeRecording(client, rec, *outDir, *dryRun, *hint)
			total.InputTokens += u.InputTokens
			total.OutputTokens += u.OutputTokens
		}
		if errors.Is(err, errCanceled) {
			fmt.Println("\nCanceled; nothing was sent.")
			os.Exit(130)
		}
		if errors.Is(err, errAlreadyMapped) {
			fmt.Printf("%v. Skipped; use -force to analyze it again.\n", err)
			return
		}
		if err != nil {
			failed++
			fmt.Fprintf(os.Stderr, "\n%s: %v\n", label, err)
		}
	}
	if *listen {
		run("listening", func() (*Recording, error) {
			skip := func(name, artist string) bool { return !*force && alreadyMapped(*outDir, name, artist) }
			rec, err := listenRecording(*device, !*noSpotify, skip)
			if rec != nil {
				rec.LabelsPath = *labels
			}
			return rec, err
		})
	}
	if *retry {
		pending, err := listPending(*outDir)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		if len(pending) == 0 {
			fmt.Println("No saved recordings to retry.")
		}
		for _, meta := range pending {
			run("retry: "+strings.TrimSuffix(filepath.Base(meta), ".json"), func() (*Recording, error) { return loadPending(meta) })
		}
	}
	for _, path := range flag.Args() {
		run(filepath.Base(path), func() (*Recording, error) {
			name := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
			if !*force && alreadyMapped(*outDir, name, "") {
				return nil, fmt.Errorf("%q is %w", name, errAlreadyMapped)
			}
			return fileRecording(path)
		})
	}
	if !*dryRun && !exportMode {
		fmt.Printf("\nTotal: %d input + %d output tokens ≈ $%.3f (approx. prices)\n",
			total.InputTokens, total.OutputTokens, total.CostUSD())
	}
	if failed > 0 {
		os.Exit(1)
	}
}

// Recording is one song ready to send, from a file or from listen mode.
type Recording struct {
	Name, Artist string
	MP3          []byte
	Profile      *analyzer.TrackProfile
	DurationS    float64
	// OffsetS is where in the song the recording begins; it is added to
	// Astra's times so everything is on the song's own clock.
	OffsetS    float64
	LabelsPath string
	// PendingPath is set when the recording was loaded for -retry; the
	// saved copy is deleted once Astra succeeds.
	PendingPath string
}

func fileRecording(path string) (*Recording, error) {
	dur, err := probeDuration(path)
	if err != nil {
		return nil, err
	}
	if dur > maxDurationSec {
		return nil, fmt.Errorf("%.0fs long; Astra accepts at most %d minutes", dur, maxDurationSec/60)
	}
	profile, err := dspProfile(path, dur)
	if err != nil {
		return nil, fmt.Errorf("DSP analysis: %w", err)
	}
	audio, err := encodeMP3(path)
	if err != nil {
		return nil, err
	}
	return &Recording{
		Name:       strings.TrimSuffix(filepath.Base(path), filepath.Ext(path)),
		MP3:        audio,
		Profile:    profile,
		DurationS:  dur,
		LabelsPath: strings.TrimSuffix(path, filepath.Ext(path)) + ".labels.txt",
	}, nil
}

func analyzeRecording(c *Client, rec *Recording, outDir string, dryRun, hint bool) (Usage, error) {
	profile := rec.Profile
	fmt.Printf("Duration %s · DSP: %.1f BPM (conf %.2f), %s, beat phase %.0f ms\n",
		fmtTime(rec.DurationS), profile.BPM, profile.TempoConfidence, profile.Key, profile.BeatPhaseMS)
	if len(rec.MP3) > maxInlineBytes {
		return Usage{}, fmt.Errorf("encoded audio is %d MB, too large to send inline", len(rec.MP3)>>20)
	}
	fmt.Printf("Encoded %.1f MB mono MP3 for upload\n", float64(len(rec.MP3))/1e6)

	if dryRun {
		fmt.Println("Dry run: skipping Astra.")
		return Usage{}, nil
	}
	prompt := buildPrompt(profile, hint)
	if exportMode {
		return Usage{}, saveExport(outDir, rec, prompt)
	}

	fmt.Printf("Asking %s (effort %s)… ", c.Model, c.Effort)
	start := time.Now()
	text, usage, err := c.Analyze(rec.MP3, prompt)
	elapsed := time.Since(start)
	if err != nil {
		fmt.Println("failed.")
		if rec.PendingPath == "" {
			if p, serr := savePending(outDir, rec, err); serr == nil {
				fmt.Printf("Kept the recording (%s) so you can resend it without listening again:\n  go run ./cmd/astra-test -retry\n", p)
			} else {
				fmt.Printf("Could not keep the recording for a retry: %v\n", serr)
			}
		}
		return usage, err
	}
	if rec.PendingPath != "" {
		removePending(rec.PendingPath)
	}
	fmt.Printf("done in %s · %d in / %d out tokens ≈ $%.3f\n",
		elapsed.Round(time.Second), usage.InputTokens, usage.OutputTokens, usage.CostUSD())

	return usage, finishResult(rec, text, outDir, map[string]any{
		"source":    "api",
		"model":     c.Model,
		"effort":    c.Effort,
		"hint":      hint,
		"elapsed_s": elapsed.Seconds(),
		"usage":     usage,
	})
}

// buildPrompt is the per-recording request sent after the instructions.
func buildPrompt(profile *analyzer.TrackProfile, hint bool) string {
	prompt := "Map this recording."
	if hint {
		prompt += fmt.Sprintf(" A DSP beat tracker measured %.1f BPM and key %s; use these only if they match what you hear.",
			profile.BPM, profile.Key)
	}
	return prompt
}

// finishResult turns a model reply into a saved result: it parses the song
// map, moves it onto the song's clock, snaps it to the beat grid, scores it
// against any labels, prints the report and writes the results file. extra
// is merged into the file (source, model, usage, ...).
func finishResult(rec *Recording, text, outDir string, extra map[string]any) error {
	profile := rec.Profile
	result := map[string]any{
		"track":      rec.Name,
		"artist":     rec.Artist,
		"offset_s":   rec.OffsetS,
		"dsp":        profile,
		"raw_output": text,
	}
	for k, v := range extra {
		result[k] = v
	}

	m, perr := parseSongMap(text)
	if perr == nil {
		shiftTimes(m, rec.OffsetS)
		grid := chooseGrid(profile, m, gridMode)
		snapToBeats(m, grid.BPM, grid.PhaseMS)
		result["song_map"] = m
		result["grid"] = grid
		printReport(m, profile, grid)

		if rec.LabelsPath != "" {
			if labels, err := readLabels(rec.LabelsPath); err == nil {
				s := score(m, labels)
				result["score"] = s
				printScore(s)
			} else if !errors.Is(err, os.ErrNotExist) {
				fmt.Printf("Could not read %s: %v\n", filepath.Base(rec.LabelsPath), err)
			} else if !strings.HasSuffix(rec.LabelsPath, ".labels.txt") {
				fmt.Printf("Labels file %s not found\n", rec.LabelsPath)
			}
		}
	}

	out := resultPath(outDir, rec.Name, rec.Artist)
	if b, err := json.MarshalIndent(result, "", "  "); err == nil {
		if err := os.WriteFile(out, b, 0o644); err == nil {
			fmt.Printf("Saved %s\n", out)
		}
	}
	if perr != nil {
		return fmt.Errorf("could not parse the reply (raw text saved): %w", perr)
	}
	return nil
}

// shiftTimes moves every time from recording time to song time.
func shiftTimes(m *SongMap, offset float64) {
	if offset == 0 {
		return
	}
	for i := range m.Sections {
		m.Sections[i].StartS += offset
		m.Sections[i].EndS += offset
	}
	for i := range m.Events {
		m.Events[i].TimeS += offset
	}
	for i := range m.EnergyCurve {
		m.EnergyCurve[i].TimeS += offset
	}
}

func safeFileName(s string) string {
	s = strings.Map(func(r rune) rune {
		if strings.ContainsRune(`/\:*?"<>|`, r) || r < 32 {
			return '_'
		}
		return r
	}, s)
	return strings.TrimSpace(s)
}

// regridResults re-snaps every results file in outDir to the beat grid that
// chooseGrid picks now, rewriting the files and printing each report.
func regridResults(outDir string) error {
	paths, err := filepath.Glob(filepath.Join(outDir, "*.json"))
	if err != nil {
		return err
	}
	done := 0
	for _, path := range paths {
		b, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		var r map[string]json.RawMessage
		if json.Unmarshal(b, &r) != nil || r["song_map"] == nil || r["dsp"] == nil {
			continue
		}
		var m SongMap
		var p analyzer.TrackProfile
		if json.Unmarshal(r["song_map"], &m) != nil || json.Unmarshal(r["dsp"], &p) != nil {
			fmt.Printf("%s: unreadable, skipped\n", filepath.Base(path))
			continue
		}
		g := chooseGrid(&p, &m, gridMode)
		snapToBeats(&m, g.BPM, g.PhaseMS)
		fmt.Printf("\n━━━ %s ━━━\n", strings.TrimSuffix(filepath.Base(path), ".json"))
		printReport(&m, &p, g)
		for k, v := range map[string]any{"song_map": m, "grid": g} {
			if r[k], err = json.Marshal(v); err != nil {
				return err
			}
		}
		out, err := json.MarshalIndent(r, "", "  ")
		if err != nil {
			return err
		}
		if err := os.WriteFile(path, out, 0o644); err != nil {
			return err
		}
		done++
	}
	fmt.Printf("\nRe-snapped %d result(s) in %s\n", done, outDir)
	return nil
}

// envFileValue reads KEY=value from a dotenv-style file; "" if absent.
func envFileValue(path, key string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(b), "\n") {
		line = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(line), "export "))
		k, v, ok := strings.Cut(line, "=")
		if !ok || strings.TrimSpace(k) != key {
			continue
		}
		v = strings.TrimSpace(v)
		if len(v) >= 2 && (v[0] == '"' || v[0] == '\'') && v[len(v)-1] == v[0] {
			v = v[1 : len(v)-1]
		}
		return v
	}
	return ""
}

// ---- Audio (ffmpeg) ----

func probeDuration(path string) (float64, error) {
	out, err := exec.Command("ffprobe", "-v", "error", "-show_entries", "format=duration",
		"-of", "default=noprint_wrappers=1:nokey=1", path).Output()
	if err != nil {
		return 0, fmt.Errorf("ffprobe: %w", err)
	}
	d, err := strconv.ParseFloat(strings.TrimSpace(string(out)), 64)
	if err != nil {
		return 0, fmt.Errorf("ffprobe duration %q: %w", strings.TrimSpace(string(out)), err)
	}
	return d, nil
}

// dspProfile decodes up to 60 s of the song (skipping the first 30 s when the
// song is long enough, to get past quiet intros) and runs the analyzer.
func dspProfile(path string, dur float64) (*analyzer.TrackProfile, error) {
	offset := 0.0
	if dur >= 30+analyzer.TargetSeconds {
		offset = 30
	}
	cmd := exec.Command("ffmpeg", "-v", "error", "-ss", fmt.Sprint(offset), "-t", "60", "-i", path,
		"-ac", "1", "-ar", strconv.Itoa(analyzer.SampleRate), "-f", "f32le", "-")
	raw, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("ffmpeg decode: %w", err)
	}
	samples := make([]float64, len(raw)/4)
	for i := range samples {
		samples[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:])))
	}

	name := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	return dspFromSamples(samples, name, "", int(offset*1000))
}

// dspFromSamples runs the analyzer on mono 44.1 kHz samples that start
// startMS into the song.
func dspFromSamples(samples []float64, track, artist string, startMS int) (*analyzer.TrackProfile, error) {
	sess := analyzer.NewSession(track, artist, startMS)
	const chunk = 4096
	for i := 0; i < len(samples); i += chunk {
		sess.Feed(samples[i:min(i+chunk, len(samples))])
	}
	return sess.Finalize()
}

// encodeMP3 re-encodes any input to mono 128 kbps MP3 so every format ffmpeg
// reads becomes something Astra accepts, at a small inline size.
func encodeMP3(path string) ([]byte, error) {
	var stderr bytes.Buffer
	// -map_metadata -1 drops title/artist tags so the model hears the
	// audio only and can't read the song's name from the file.
	cmd := exec.Command("ffmpeg", "-v", "error", "-i", path, "-vn", "-map_metadata", "-1", "-ac", "1", "-ar", "44100",
		"-b:a", "128k", "-f", "mp3", "-")
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("ffmpeg encode: %w: %s", err, strings.TrimSpace(stderr.String()))
	}
	return out, nil
}

// ---- Astra (Responses API) ----

type Client struct {
	URL    string
	APIKey string
	Model  string
	Effort string
	HTTP   *http.Client
}

// Analyze sends one MP3 recording plus a prompt and returns the reply text.
func (c *Client) Analyze(mp3 []byte, prompt string) (string, Usage, error) {
	body := map[string]any{
		"model":             c.Model,
		"instructions":      instructions,
		"max_output_tokens": 32000,
		"input": []map[string]any{{
			"role": "user",
			"content": []map[string]any{
				{"type": "input_audio", "audio_url": "data:audio/mpeg;base64," + base64.StdEncoding.EncodeToString(mp3)},
				{"type": "input_text", "text": prompt},
			},
		}},
	}
	if c.Effort != "" {
		body["reasoning"] = map[string]any{"effort": c.Effort}
	}
	reqBody, err := json.Marshal(body)
	if err != nil {
		return "", Usage{}, err
	}

	req, err := http.NewRequest("POST", c.URL, bytes.NewReader(reqBody))
	if err != nil {
		return "", Usage{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+c.APIKey)

	resp, err := c.HTTP.Do(req)
	if err != nil {
		return "", Usage{}, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", Usage{}, err
	}

	var r struct {
		Status string `json:"status"`
		Output []struct {
			Type    string `json:"type"`
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"output"`
		Usage             Usage `json:"usage"`
		IncompleteDetails *struct {
			Reason string `json:"reason"`
		} `json:"incomplete_details"`
		Error *struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(raw, &r); err != nil {
		return "", Usage{}, fmt.Errorf("HTTP %d, unreadable response: %.300s", resp.StatusCode, raw)
	}
	if r.Error != nil {
		return "", r.Usage, fmt.Errorf("API error (HTTP %d, %s): %s", resp.StatusCode, r.Error.Code, r.Error.Message)
	}
	if resp.StatusCode/100 != 2 {
		return "", r.Usage, fmt.Errorf("HTTP %d: %.300s", resp.StatusCode, raw)
	}

	var text strings.Builder
	for _, item := range r.Output {
		if item.Type != "message" {
			continue
		}
		for _, c := range item.Content {
			if c.Type == "output_text" {
				text.WriteString(c.Text)
			}
		}
	}
	if r.Status == "incomplete" {
		reason := "unknown"
		if r.IncompleteDetails != nil {
			reason = r.IncompleteDetails.Reason
		}
		return text.String(), r.Usage, fmt.Errorf("response incomplete: %s", reason)
	}
	if text.Len() == 0 {
		return "", r.Usage, fmt.Errorf("empty reply (status %q)", r.Status)
	}
	return text.String(), r.Usage, nil
}

// parseSongMap pulls the JSON object out of the reply, tolerating fences or
// stray prose, and sorts/cleans it.
func parseSongMap(text string) (*SongMap, error) {
	start := strings.Index(text, "{")
	end := strings.LastIndex(text, "}")
	if start < 0 || end <= start {
		return nil, fmt.Errorf("no JSON object in reply")
	}
	var m SongMap
	if err := json.Unmarshal([]byte(text[start:end+1]), &m); err != nil {
		return nil, err
	}
	sections := m.Sections[:0]
	for _, s := range m.Sections {
		if s.StartS >= 0 && s.Label != "" {
			sections = append(sections, s)
		}
	}
	m.Sections = sections
	events := m.Events[:0]
	for _, e := range m.Events {
		if e.TimeS >= 0 && e.Type != "" {
			events = append(events, e)
		}
	}
	m.Events = events
	sort.Slice(m.Sections, func(i, j int) bool { return m.Sections[i].StartS < m.Sections[j].StartS })
	sort.Slice(m.Events, func(i, j int) bool { return m.Events[i].TimeS < m.Events[j].TimeS })
	return &m, nil
}

// ---- Beat grid ----

// snapBeat returns the beat nearest to t (seconds): its index (1 = first
// beat of the track) and its time.
func snapBeat(t, bpm, phaseMS float64) (int, float64) {
	if bpm <= 0 {
		return 0, t
	}
	period := 60.0 / bpm
	phase := phaseMS / 1000
	k := math.Round((t - phase) / period)
	if k < 0 {
		k = 0
	}
	return int(k) + 1, phase + k*period
}

func snapToBeats(m *SongMap, bpm, phaseMS float64) {
	for i := range m.Sections {
		m.Sections[i].Beat, m.Sections[i].SnappedS = snapBeat(m.Sections[i].StartS, bpm, phaseMS)
	}
	for i := range m.Events {
		m.Events[i].Beat, m.Events[i].SnappedS = snapBeat(m.Events[i].TimeS, bpm, phaseMS)
	}
}

// ---- Ground truth ----

// readLabels parses lines like "1:04.5 drop", "64.5 drop" or "64.5".
func readLabels(path string) ([]Label, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var labels []Label
	for n, line := range strings.Split(string(b), "\n") {
		if i := strings.Index(line, "#"); i >= 0 {
			line = line[:i]
		}
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		t, err := parseTime(fields[0])
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", n+1, err)
		}
		labels = append(labels, Label{TimeS: t, Name: strings.Join(fields[1:], " ")})
	}
	sort.Slice(labels, func(i, j int) bool { return labels[i].TimeS < labels[j].TimeS })
	return labels, nil
}

func parseTime(s string) (float64, error) {
	if m, sec, ok := strings.Cut(s, ":"); ok {
		mins, err1 := strconv.Atoi(m)
		secs, err2 := strconv.ParseFloat(sec, 64)
		if err1 != nil || err2 != nil || mins < 0 || secs < 0 || secs >= 60 {
			return 0, fmt.Errorf("bad time %q", s)
		}
		return float64(mins)*60 + secs, nil
	}
	t, err := strconv.ParseFloat(s, 64)
	if err != nil || t < 0 {
		return 0, fmt.Errorf("bad time %q", s)
	}
	return t, nil
}

type Match struct {
	Label     string  `json:"label"`
	LabelS    float64 `json:"label_s"`
	AstraS    float64 `json:"astra_s"`
	AstraWhat string  `json:"astra_what"`
	ErrorS    float64 `json:"error_s"`
}

type Score struct {
	Matches      []Match `json:"matches"`
	MedianErrorS float64 `json:"median_error_s"`
	Within1s     int     `json:"within_1s"`
	Within2s     int     `json:"within_2s"`
	Total        int     `json:"total"`
}

// score matches each ground-truth moment to the nearest moment Astra named
// (a section start or an event), using raw (unsnapped) times.
func score(m *SongMap, labels []Label) Score {
	type moment struct {
		t    float64
		what string
	}
	var moments []moment
	for _, s := range m.Sections {
		moments = append(moments, moment{s.StartS, "section: " + s.Label})
	}
	for _, e := range m.Events {
		what := e.Type
		if e.Instrument != "" {
			what += " (" + e.Instrument + ")"
		}
		moments = append(moments, moment{e.TimeS, what})
	}

	s := Score{Total: len(labels)}
	if len(moments) == 0 {
		return s
	}
	var errs []float64
	for _, l := range labels {
		best := moments[0]
		for _, mo := range moments[1:] {
			if math.Abs(mo.t-l.TimeS) < math.Abs(best.t-l.TimeS) {
				best = mo
			}
		}
		e := math.Abs(best.t - l.TimeS)
		errs = append(errs, e)
		if e <= 1 {
			s.Within1s++
		}
		if e <= 2 {
			s.Within2s++
		}
		s.Matches = append(s.Matches, Match{l.Name, l.TimeS, best.t, best.what, math.Round(e*100) / 100})
	}
	sort.Float64s(errs)
	if n := len(errs); n > 0 {
		if n%2 == 1 {
			s.MedianErrorS = errs[n/2]
		} else {
			s.MedianErrorS = (errs[n/2-1] + errs[n/2]) / 2
		}
	}
	return s
}

// ---- Output ----

func fmtTime(s float64) string {
	m := int(s) / 60
	return fmt.Sprintf("%d:%04.1f", m, s-float64(m*60))
}

func printReport(m *SongMap, p *analyzer.TrackProfile, g Grid) {
	known := "doesn't recognize it"
	if m.KnownTrack {
		known = "thinks it's " + m.TrackGuess
	}
	fmt.Printf("\nAstra hears: %.1f BPM, %s, %s · %s · %s\n",
		m.BPM, m.Key, m.TimeSignature, strings.Join(m.Genre, ", "), known)
	fmt.Printf("DSP measured: %.1f BPM (confidence %.2f), %s\n", p.BPM, p.TempoConfidence, p.Key)
	fmt.Printf("Beat grid: %.1f BPM from %s (%s); Astra's moments sit %.0f ms from its beats on average\n",
		g.BPM, map[string]string{"dsp": "the DSP", "astra": "Astra"}[g.Source], g.Reason, g.FitMS)

	fmt.Printf("\nSections (%d)\n", len(m.Sections))
	for _, s := range m.Sections {
		fmt.Printf("  %7s → beat %-4d %-11s energy %.2f  %s\n",
			fmtTime(s.StartS), s.Beat, s.Label, s.Energy, s.Description)
	}
	fmt.Printf("\nEvents (%d)\n", len(m.Events))
	for _, e := range m.Events {
		what := e.Type
		if e.Instrument != "" {
			what += " (" + e.Instrument + ")"
		}
		fmt.Printf("  %7s → beat %-4d %-28s %.2f  %s\n",
			fmtTime(e.TimeS), e.Beat, what, e.Confidence, e.Description)
	}
	if m.Notes != "" {
		fmt.Printf("\nNotes: %s\n", m.Notes)
	}
}

func printScore(s Score) {
	fmt.Printf("\nAgainst your labels (%d)\n", s.Total)
	for _, mt := range s.Matches {
		fmt.Printf("  %7s %-16s ← Astra %7s %-24s off by %.1fs\n",
			fmtTime(mt.LabelS), mt.Label, fmtTime(mt.AstraS), mt.AstraWhat, mt.ErrorS)
	}
	fmt.Printf("  Median error %.2fs · within 1s: %d/%d · within 2s: %d/%d\n",
		s.MedianErrorS, s.Within1s, s.Total, s.Within2s, s.Total)
}
