package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"strings"
	"testing"
	"time"

	analyzer "github.com/tejedamiguel6/song-analyzer-golang"
)

const sr = analyzer.SampleRate

// pcm builds float32 little-endian audio: silence for each "0" segment and
// a 440 Hz tone for each "1" segment, each segment segS seconds long.
func pcm(pattern string, segS float64) []byte {
	var b bytes.Buffer
	n := int(segS * sr)
	i := 0
	for _, c := range pattern {
		for k := 0; k < n; k++ {
			v := 0.0
			if c == '1' {
				v = 0.3 * math.Sin(2*math.Pi*440*float64(i)/sr)
			}
			binary.Write(&b, binary.LittleEndian, float32(v))
			i++
		}
	}
	return b.Bytes()
}

func testCfg() recorderConfig {
	c := defaultRecorder
	c.WaitS, c.SilenceS, c.MinS, c.MaxS = 3, 1, 2, 60
	return c
}

func secs(x []float64) float64 { return float64(len(x)) / sr }

func TestRecordStartsOnSoundAndStopsOnSilence(t *testing.T) {
	// 1 s silence, 3 s tone, 2 s silence, then tone that is never reached.
	audio := pcm("0111001111", 1)

	started := 0
	out, reason, err := recordSong(bytes.NewReader(audio), testCfg(), nil, nil, func(int) { started++ })
	if err != nil {
		t.Fatal(err)
	}
	if reason != "silence" || started != 1 {
		t.Errorf("reason=%q started=%d", reason, started)
	}
	// 3 s of tone plus up to 0.1 s of pre-roll; trailing silence trimmed.
	if d := secs(out); d < 3 || d > 3.15 {
		t.Errorf("recorded %.2fs, want ≈3s", d)
	}
}

func TestRecordStopChannelAndCancel(t *testing.T) {
	stop := make(chan string, 1)
	calls := 0
	onStart := func(int) { calls++; stop <- "track changed" }
	out, reason, err := recordSong(bytes.NewReader(pcm("1111", 1)), testCfg(), stop, nil, onStart)
	if err != nil || reason != "track changed" || len(out) == 0 {
		t.Fatalf("out=%.2fs reason=%q err=%v", secs(out), reason, err)
	}

	cancel := make(chan struct{})
	close(cancel)
	if _, _, err := recordSong(bytes.NewReader(pcm("1111", 1)), testCfg(), nil, cancel, nil); !errors.Is(err, errCanceled) {
		t.Fatalf("cancel err = %v", err)
	}
}

func TestRecordGivesUpWithoutSound(t *testing.T) {
	_, _, err := recordSong(bytes.NewReader(pcm("00000", 1)), testCfg(), nil, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "no sound") {
		t.Fatalf("err = %v", err)
	}
	_, _, err = recordSong(bytes.NewReader(pcm("0", 1)), testCfg(), nil, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "ended before any sound") {
		t.Fatalf("err = %v", err)
	}
}

func TestRecordEOFAndMax(t *testing.T) {
	out, reason, err := recordSong(bytes.NewReader(pcm("11", 1)), testCfg(), nil, nil, nil)
	if err != nil || reason != "input ended" || secs(out) < 1.9 {
		t.Fatalf("out=%.2fs reason=%q err=%v", secs(out), reason, err)
	}
	cfg := testCfg()
	cfg.MaxS = 2
	out, reason, err = recordSong(bytes.NewReader(pcm("11111", 1)), cfg, nil, nil, nil)
	if err != nil || reason != "20-minute limit" || math.Abs(secs(out)-2) > 0.11 {
		t.Fatalf("out=%.2fs reason=%q err=%v", secs(out), reason, err)
	}
}

func TestParseSpotify(t *testing.T) {
	s, err := parseSpotify("playing|spotify:track:abc|Kill For Love|Chromatics|12,5|237998")
	if err != nil {
		t.Fatal(err)
	}
	if s.State != "playing" || s.Name != "Kill For Love" || s.Artist != "Chromatics" ||
		s.PositionS != 12.5 || math.Abs(s.DurationS-237.998) > 1e-9 {
		t.Errorf("got %+v", s)
	}
	// A "|" inside the track name must not shift the other fields.
	s, _ = parseSpotify("paused|id|A | B|Artist|1.0|1000")
	if s.Name != "A | B" || s.Artist != "Artist" || s.DurationS != 1 {
		t.Errorf("got %+v", s)
	}
	if s, err := parseSpotify(""); s != nil || err != nil {
		t.Errorf("empty reply should mean not running, got %v %v", s, err)
	}
	if _, err := parseSpotify("playing|x"); err == nil {
		t.Error("expected error for short reply")
	}
}

func TestShiftTimesAndSafeFileName(t *testing.T) {
	m := &SongMap{
		Sections:    []Section{{StartS: 0, EndS: 10}},
		Events:      []Event{{TimeS: 5}},
		EnergyCurve: []Energy{{TimeS: 5}},
	}
	shiftTimes(m, 1.5)
	if m.Sections[0].StartS != 1.5 || m.Sections[0].EndS != 11.5 || m.Events[0].TimeS != 6.5 || m.EnergyCurve[0].TimeS != 6.5 {
		t.Errorf("shifted = %+v", m)
	}
	if got := safeFileName(`AC/DC - What? "Live"`); got != `AC_DC - What_ _Live_` {
		t.Errorf("safeFileName = %q", got)
	}
}

func TestRecordWarnsOnDigitalSilence(t *testing.T) {
	cfg := testCfg()
	cfg.WaitS = 12
	var calls []bool
	cfg.OnWait = func(_ float64, allZero bool) { calls = append(calls, allZero) }
	recordSong(bytes.NewReader(pcm("000000000000", 1)), cfg, nil, nil, nil)
	if len(calls) != 2 || !calls[0] || !calls[1] {
		t.Errorf("pure zeros: calls = %v, want two allZero=true", calls)
	}

	// Faint noise below the threshold is quiet but not digital silence.
	var b bytes.Buffer
	for i := 0; i < 6*sr; i++ {
		binary.Write(&b, binary.LittleEndian, float32(0.0001))
	}
	calls = nil
	recordSong(bytes.NewReader(b.Bytes()), cfg, nil, nil, nil)
	if len(calls) != 1 || calls[0] {
		t.Errorf("faint noise: calls = %v, want one allZero=false", calls)
	}
}

func TestRecordReportsLeadSamples(t *testing.T) {
	// Sound begins 1 s in. When onStart fires, the recording already holds
	// the pre-roll chunk and the chunk that tripped the threshold (0.1 s
	// each): the caller needs that count to time the first sample.
	lead := -1
	out, _, err := recordSong(bytes.NewReader(pcm("0111", 1)), testCfg(), nil, nil, func(n int) { lead = n })
	if err != nil {
		t.Fatal(err)
	}
	if want := 2 * defaultRecorder.ChunkFrames; lead != want {
		t.Errorf("lead = %d samples, want %d (pre-roll + first loud chunk)", lead, want)
	}
	if len(out) < lead {
		t.Errorf("recording has %d samples, fewer than the lead %d", len(out), lead)
	}
}

func TestSongOffset(t *testing.T) {
	recStart := time.Date(2026, 12, 13, 12, 0, 0, 0, time.UTC)
	at := func(s float64) time.Time { return recStart.Add(time.Duration(s * float64(time.Second))) }

	// The recording's first sample is 4.2 s into the song. Readings come
	// once a second; one arrives 0.6 s stale and one after a jump.
	var ps []posSample
	for i := 1; i <= 21; i++ {
		ps = append(ps, posSample{At: at(float64(i)), PositionS: 4.2 + float64(i)})
	}
	ps[5].PositionS -= 0.6
	ps[12].PositionS += 3
	off, spread := songOffset(ps, recStart)
	if math.Abs(off-4.2) > 1e-6 {
		t.Errorf("offset = %.3f, want 4.2 (outliers must not move it)", off)
	}
	if spread > 0.01 {
		t.Errorf("spread = %.3f, want ≈0: the middle 80%% of readings agree", spread)
	}

	// Jittery readings (±100 ms) are reported as such.
	ps = ps[:0]
	for i := 1; i <= 40; i++ {
		ps = append(ps, posSample{At: at(float64(i)), PositionS: 10 + float64(i) + 0.1*math.Sin(float64(i))})
	}
	off, spread = songOffset(ps, recStart)
	if math.Abs(off-10) > 0.05 || spread < 0.1 || spread > 0.2 {
		t.Errorf("jittery: offset %.3f spread %.3f", off, spread)
	}

	// The song started before the recording's first sample was heard: a
	// reading taken 0.3 s after the first sample, 2.0 s into the song.
	off, _ = songOffset([]posSample{{At: at(0.3), PositionS: 2.0}}, recStart)
	if math.Abs(off-1.7) > 1e-6 {
		t.Errorf("single reading: offset = %.3f, want 1.7", off)
	}
	if off, spread := songOffset(nil, recStart); off != 0 || spread != 0 {
		t.Errorf("no readings: %v %v", off, spread)
	}
}

func TestSpotifyTrackID(t *testing.T) {
	const id = "0VjIjW4GlUZAMYd2vXMi3b"
	for in, want := range map[string]string{
		"spotify:track:" + id: id,
		id:                    id,
		"https://open.spotify.com/track/" + id + "?si=xyz": id,
		"spotify:local:Artist:Album:Title:123":             "",
		"spotify:episode:" + id:                            "",
		"too-short":                                        "",
		"":                                                 "",
	} {
		if got := spotifyTrackID(in); got != want {
			t.Errorf("spotifyTrackID(%q) = %q, want %q", in, got, want)
		}
	}
}
