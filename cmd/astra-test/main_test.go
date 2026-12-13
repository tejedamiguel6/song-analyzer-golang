package main

import (
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestAnalyzeRequestAndResponse(t *testing.T) {
	var got map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer test-key" {
			t.Errorf("auth header = %q", r.Header.Get("Authorization"))
		}
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Fatal(err)
		}
		w.Write([]byte(`{
			"status": "completed",
			"output": [
				{"type": "reasoning", "content": []},
				{"type": "message", "content": [{"type": "output_text", "text": "{\"bpm\": 120}"}]}
			],
			"usage": {"input_tokens": 2400, "output_tokens": 1000}
		}`))
	}))
	defer srv.Close()

	c := &Client{URL: srv.URL, APIKey: "test-key", Model: "gpt-6.3-astra", Effort: "low", HTTP: srv.Client()}
	text, usage, err := c.Analyze([]byte("ID3fake"), "Map this recording.")
	if err != nil {
		t.Fatal(err)
	}
	if text != `{"bpm": 120}` {
		t.Errorf("text = %q", text)
	}
	if usage.InputTokens != 2400 || usage.OutputTokens != 1000 {
		t.Errorf("usage = %+v", usage)
	}
	if want := 2400.0/1e6*8 + 1000.0/1e6*40; math.Abs(usage.CostUSD()-want) > 1e-9 {
		t.Errorf("cost = %v, want %v", usage.CostUSD(), want)
	}

	if got["model"] != "gpt-6.3-astra" {
		t.Errorf("model = %v", got["model"])
	}
	if r, _ := got["reasoning"].(map[string]any); r["effort"] != "low" {
		t.Errorf("reasoning = %v", got["reasoning"])
	}
	content := got["input"].([]any)[0].(map[string]any)["content"].([]any)
	audio := content[0].(map[string]any)
	if audio["type"] != "input_audio" || !strings.HasPrefix(audio["audio_url"].(string), "data:audio/mpeg;base64,") {
		t.Errorf("audio part = %v", audio)
	}
	if content[1].(map[string]any)["type"] != "input_text" {
		t.Errorf("text part = %v", content[1])
	}
}

func TestAnalyzeAPIError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		w.Write([]byte(`{"error": {"code": "audio_too_large", "message": "too much audio"}}`))
	}))
	defer srv.Close()

	c := &Client{URL: srv.URL, APIKey: "k", Model: "m", HTTP: srv.Client()}
	_, _, err := c.Analyze([]byte("x"), "p")
	if err == nil || !strings.Contains(err.Error(), "audio_too_large") {
		t.Fatalf("err = %v", err)
	}
}

func TestAnalyzeIncomplete(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []}`))
	}))
	defer srv.Close()

	c := &Client{URL: srv.URL, APIKey: "k", Model: "m", HTTP: srv.Client()}
	_, _, err := c.Analyze([]byte("x"), "p")
	if err == nil || !strings.Contains(err.Error(), "max_output_tokens") {
		t.Fatalf("err = %v", err)
	}
}

func TestParseSongMap(t *testing.T) {
	text := "```json\n" + `{
		"bpm": 124, "key": "A minor",
		"sections": [
			{"start_s": 30.5, "end_s": 60, "label": "drop", "energy": 0.9},
			{"start_s": 0, "end_s": 30.5, "label": "intro", "energy": 0.3},
			{"start_s": 5, "end_s": 6, "label": ""}
		],
		"events": [
			{"time_s": 30.5, "type": "drop"},
			{"time_s": 16, "type": "instrument_in", "instrument": "kick"},
			{"time_s": -1, "type": "riser"}
		]
	}` + "\n```"
	m, err := parseSongMap(text)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Sections) != 2 || m.Sections[0].Label != "intro" {
		t.Errorf("sections = %+v", m.Sections)
	}
	if len(m.Events) != 2 || m.Events[0].Instrument != "kick" {
		t.Errorf("events = %+v", m.Events)
	}
	if _, err := parseSongMap("no json here"); err == nil {
		t.Error("expected error for reply without JSON")
	}
}

func TestSnapBeat(t *testing.T) {
	// 120 BPM = 0.5 s per beat, first beat at 0.1 s.
	cases := []struct {
		t        float64
		wantBeat int
		wantS    float64
	}{
		{0.0, 1, 0.1},
		{0.1, 1, 0.1},
		{0.32, 1, 0.1},
		{0.38, 2, 0.6},
		{30.0, 61, 30.1},
		{29.8, 60, 29.6},
	}
	for _, c := range cases {
		beat, s := snapBeat(c.t, 120, 100)
		if beat != c.wantBeat || math.Abs(s-c.wantS) > 1e-9 {
			t.Errorf("snapBeat(%v) = %d, %v; want %d, %v", c.t, beat, s, c.wantBeat, c.wantS)
		}
	}
	if beat, s := snapBeat(12.3, 0, 0); beat != 0 || s != 12.3 {
		t.Errorf("no BPM should leave time alone, got %d, %v", beat, s)
	}
}

func TestReadLabelsAndScore(t *testing.T) {
	path := filepath.Join(t.TempDir(), "song.labels.txt")
	os.WriteFile(path, []byte("# my timings\n1:04.5 first drop\n16 kick in\n\n2:00 breakdown  # rough\n"), 0o644)

	labels, err := readLabels(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(labels) != 3 || labels[0].TimeS != 16 || labels[1].TimeS != 64.5 || labels[1].Name != "first drop" {
		t.Fatalf("labels = %+v", labels)
	}

	m := &SongMap{
		Sections: []Section{{StartS: 0, Label: "intro"}, {StartS: 65, Label: "drop"}, {StartS: 123, Label: "breakdown"}},
		Events:   []Event{{TimeS: 16.4, Type: "instrument_in", Instrument: "kick"}},
	}
	s := score(m, labels)
	if s.Total != 3 || s.Within1s != 2 || s.Within2s != 2 {
		t.Errorf("score = %+v", s)
	}
	if math.Abs(s.MedianErrorS-0.5) > 1e-9 {
		t.Errorf("median = %v, want 0.5", s.MedianErrorS)
	}
	if s.Matches[0].AstraWhat != "instrument_in (kick)" {
		t.Errorf("match = %+v", s.Matches[0])
	}
}

func TestParseTimeRejectsBadInput(t *testing.T) {
	for _, s := range []string{"abc", "1:75", "-3", "1:-2"} {
		if _, err := parseTime(s); err == nil {
			t.Errorf("parseTime(%q) should fail", s)
		}
	}
}

func TestEnvFileValue(t *testing.T) {
	path := filepath.Join(t.TempDir(), ".env")
	os.WriteFile(path, []byte("# keys\nOTHER=x\nexport OPENAI_API_KEY=\"sk-test\"\n"), 0o600)
	if got := envFileValue(path, "OPENAI_API_KEY"); got != "sk-test" {
		t.Errorf("got %q", got)
	}
	if got := envFileValue(path, "MISSING"); got != "" {
		t.Errorf("missing key got %q", got)
	}
	if got := envFileValue(filepath.Join(t.TempDir(), "nope"), "OPENAI_API_KEY"); got != "" {
		t.Errorf("missing file got %q", got)
	}
}
