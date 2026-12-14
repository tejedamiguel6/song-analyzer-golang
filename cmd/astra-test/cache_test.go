package main

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	analyzer "github.com/tejedamiguel6/song-analyzer-golang"
)

func TestFailedCallIsKeptThenRetriedThenSkipped(t *testing.T) {
	out := t.TempDir()
	fail := true
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if fail {
			w.WriteHeader(http.StatusTooManyRequests)
			w.Write([]byte(`{"error": {"code": "credit_balance_exhausted", "message": "You have no credits remaining."}}`))
			return
		}
		w.Write([]byte(`{"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text",
			"text": "{\"bpm\": 120, \"sections\": [{\"start_s\": 0, \"end_s\": 30, \"label\": \"intro\"}]}"}]}],
			"usage": {"input_tokens": 100, "output_tokens": 50}}`))
	}))
	defer srv.Close()
	c := &Client{URL: srv.URL, APIKey: "k", Model: "m", HTTP: srv.Client()}

	rec := &Recording{
		Name: "Shadow", Artist: "Chromatics",
		MP3:       []byte("fake mp3 bytes"),
		Profile:   &analyzer.TrackProfile{BPM: 120, BeatPhaseMS: 100},
		DurationS: 240, OffsetS: 16.9,
	}

	// 1. The call fails: the recording is kept, nothing counts as mapped.
	if _, err := analyzeRecording(c, rec, out, false, false); err == nil {
		t.Fatal("expected the API error")
	}
	pending, _ := listPending(out)
	if len(pending) != 1 || filepath.Base(pending[0]) != "Chromatics - Shadow.json" {
		t.Fatalf("pending = %v", pending)
	}
	if alreadyMapped(out, "Shadow", "Chromatics") {
		t.Fatal("a failed run must not count as mapped")
	}

	// 2. Retry loads it back intact; a second failure doesn't duplicate it.
	again, err := loadPending(pending[0])
	if err != nil {
		t.Fatal(err)
	}
	if string(again.MP3) != "fake mp3 bytes" || again.OffsetS != 16.9 || again.Profile.BPM != 120 || again.PendingPath == "" {
		t.Fatalf("loaded = %+v", again)
	}
	analyzeRecording(c, again, out, false, false)
	if p, _ := listPending(out); len(p) != 1 {
		t.Fatalf("pending after failed retry = %v", p)
	}

	// 3. A successful retry writes the result and deletes the kept copy.
	fail = false
	if _, err := analyzeRecording(c, again, out, false, false); err != nil {
		t.Fatal(err)
	}
	if p, _ := listPending(out); len(p) != 0 {
		t.Fatalf("pending after success = %v", p)
	}
	if _, err := os.Stat(filepath.Join(pendingDir(out), "Chromatics - Shadow.mp3")); !os.IsNotExist(err) {
		t.Fatal("kept MP3 should be deleted after a successful retry")
	}

	// 4. Now the song is mapped and would be skipped.
	if !alreadyMapped(out, "Shadow", "Chromatics") {
		t.Fatal("expected song to count as mapped")
	}
	if alreadyMapped(out, "Other Song", "Chromatics") {
		t.Fatal("a different song must not count as mapped")
	}
}

func TestUnparseableResultDoesNotCountAsMapped(t *testing.T) {
	out := t.TempDir()
	os.WriteFile(resultPath(out, "Song", "Artist"), []byte(`{"raw_output": "garbage"}`), 0o644)
	if alreadyMapped(out, "Song", "Artist") {
		t.Error("a results file without a song map must not count")
	}
}
