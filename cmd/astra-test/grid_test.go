package main

import (
	"encoding/json"
	"math"
	"strings"
	"testing"

	analyzer "github.com/tejedamiguel6/song-analyzer-golang"
)

// mapAt builds a song map at bpm whose section starts fall every 8 bars
// from firstBeat, plus confident events on beats.
func mapAt(bpm, firstBeat float64) *SongMap {
	period := 60 / bpm
	m := &SongMap{BPM: bpm}
	for i := 0; i < 6; i++ {
		m.Sections = append(m.Sections, Section{StartS: firstBeat + float64(i*32)*period, Label: "verse"})
	}
	for _, beat := range []int{4, 17, 50, 99} {
		m.Events = append(m.Events, Event{TimeS: firstBeat + float64(beat)*period, Type: "impact", Confidence: 0.9})
	}
	m.Events = append(m.Events, Event{TimeS: 1.234, Type: "other", Confidence: 0.99}) // ignored
	return m
}

func TestFitPhaseRecoversGrid(t *testing.T) {
	m := mapAt(110, 0.3)
	phase := fitPhase(anchorTimes(m), 110)
	if math.Abs(phase-0.3) > 0.005 {
		t.Errorf("phase = %.4f, want 0.3", phase)
	}
	if fit := gridFitMS(anchorTimes(m), 110, phase); fit > 5 {
		t.Errorf("fit = %v ms, want ≈0", fit)
	}
	// The wrong tempo fits badly.
	if fit := gridFitMS(anchorTimes(m), 105.5, fitPhase(anchorTimes(m), 105.5)); fit < 50 {
		t.Errorf("105.5 BPM fit = %v ms, expected a poor fit", fit)
	}
}

func TestChooseGrid(t *testing.T) {
	m := mapAt(110, 0.3)
	cases := []struct {
		name   string
		dsp    analyzer.TrackProfile
		mode   string
		source string
		reason string
	}{
		{"confident DSP wins", analyzer.TrackProfile{BPM: 109.8, TempoConfidence: 0.95}, "auto", "dsp", "≥"},
		{"low-confidence DSP that disagrees loses", analyzer.TrackProfile{BPM: 105.5, TempoConfidence: 0.49}, "auto", "astra", "disagrees"},
		{"low-confidence DSP that agrees stays", analyzer.TrackProfile{BPM: 110.9, TempoConfidence: 0.4}, "auto", "dsp", "agrees"},
		{"half-time counts as agreeing", analyzer.TrackProfile{BPM: 55.1, TempoConfidence: 0.4}, "auto", "dsp", "agrees"},
		{"forced dsp", analyzer.TrackProfile{BPM: 105.5, TempoConfidence: 0.1}, "dsp", "dsp", "-grid dsp"},
		{"forced astra", analyzer.TrackProfile{BPM: 110, TempoConfidence: 0.99}, "astra", "astra", "-grid astra"},
	}
	for _, c := range cases {
		g := chooseGrid(gridInputs{Profile: &c.dsp, Map: m}, c.mode)
		if g.Source != c.source || !strings.Contains(g.Reason, c.reason) {
			t.Errorf("%s: got %s (%s)", c.name, g.Source, g.Reason)
		}
		if g.Source == "astra" && (g.BPM != 110 || math.Abs(g.PhaseMS-300) > 5) {
			t.Errorf("%s: astra grid = %+v", c.name, g)
		}
	}

	// No usable Astra tempo: stay on the DSP even when it is weak.
	none := mapAt(110, 0.3)
	none.BPM = 0
	if g := chooseGrid(gridInputs{Profile: &analyzer.TrackProfile{BPM: 105.5, TempoConfidence: 0.3}, Map: none}, "astra"); g.Source != "dsp" {
		t.Errorf("no Astra tempo: got %s", g.Source)
	}
}

// clickOnsets is the onset envelope of secs of audio with a click on every
// beat at bpm, the first one firstS in.
func clickOnsets(bpm, firstS, secs float64) Onsets {
	x := make([]float64, int(secs*analyzer.SampleRate))
	for t := firstS; t < secs; t += 60 / bpm {
		start := int(t * analyzer.SampleRate)
		for k := 0; k < 600 && start+k < len(x); k++ {
			x[start+k] += 0.5 * math.Sin(2*math.Pi*1000*float64(k)/analyzer.SampleRate) * math.Exp(-float64(k)/120)
		}
	}
	return analyzer.OnsetEnvelope(x)
}

func TestChooseGridPrefersWholeRecordingFit(t *testing.T) {
	// The song is at 122.0 BPM. The recording starts 4.45 s into it, with
	// its first beat 0.20 s later, so beats fall at 4.65 + k·(60/122) on the
	// song's clock. The DSP locked onto 2/3 of the tempo with low confidence
	// (the Bragolin case) and the model says 122.
	const bpm, offset, first = 122.0, 4.45, 0.20
	onsets := clickOnsets(bpm, first, 150)
	dsp := &analyzer.TrackProfile{BPM: 81, TempoConfidence: 0.18, BeatPhaseMS: 318}
	m := mapAt(122, 0.3)
	period := 60 / bpm
	wantPhase := math.Mod(offset+first, period) * 1000

	check := func(name string, g Grid, prior string) {
		t.Helper()
		if g.Source != "fit" || g.Prior != prior || math.Abs(g.BPM-bpm) > 0.02 {
			t.Fatalf("%s: got %+v", name, g)
		}
		d := math.Abs(g.PhaseMS - wantPhase)
		if d = math.Min(d, period*1000-d); d > 10 {
			t.Errorf("%s: phase %v ms, want %.0f (song clock)", name, g.PhaseMS, wantPhase)
		}
		if g.Lift < analyzer.MinGridLift || len(g.Fits) == 0 {
			t.Errorf("%s: lift %v, fits %v", name, g.Lift, g.Fits)
		}
	}

	// Public tempo is trusted first.
	in := gridInputs{Profile: dsp, Map: m, Onsets: onsets, OnsetStartS: offset, Public: &PublicTempo{BPM: 121.998, Source: "reccobeats"}}
	check("public", chooseGrid(in, "auto"), "reccobeats")

	// Without it, the model's tempo is the starting point.
	in.Public = nil
	check("astra", chooseGrid(in, "auto"), "astra")

	// A dry run has no model: the DSP's 2/3 lock is corrected by the fit.
	in.Map = nil
	g := chooseGrid(in, "auto")
	check("dsp 2/3", g, "dsp")
	if !strings.Contains(g.Reason, "reading") {
		t.Errorf("reason should say the prior was a wrong multiple: %q", g.Reason)
	}

	// A public tempo for some other version doesn't lock; the next one does.
	in.Map, in.Public = m, &PublicTempo{BPM: 104, Source: "deezer"}
	g = chooseGrid(in, "auto")
	check("wrong public", g, "astra")
	if len(g.Fits) != 3 || g.Fits[0].Locked {
		t.Errorf("fits = %+v", g.Fits)
	}

	// Forced modes still win.
	if g := chooseGrid(in, "dsp"); g.Source != "dsp" || g.BPM != 81 {
		t.Errorf("-grid dsp: %+v", g)
	}
	if g := chooseGrid(in, "astra"); g.Source != "astra" {
		t.Errorf("-grid astra: %+v", g)
	}
}

func TestChooseGridFallsBackWhenNoBeatIsFound(t *testing.T) {
	// An envelope with no rhythm in it (a steady hiss).
	flat := make(Onsets, 10336) // two minutes of frames
	for i := range flat {
		flat[i] = 1 + 0.3*math.Sin(float64(i)*1.7) + 0.2*math.Sin(float64(i)*0.37)
	}
	in := gridInputs{
		Profile: &analyzer.TrackProfile{BPM: 105.5, TempoConfidence: 0.49},
		Map:     mapAt(110, 0.3), Onsets: flat, Public: &PublicTempo{BPM: 110, Source: "reccobeats"},
	}
	g := chooseGrid(in, "auto")
	if g.Source != "astra" || !strings.Contains(g.Reason, "no steady beat") {
		t.Errorf("got %s (%s)", g.Source, g.Reason)
	}
	// -grid fit takes the best fit even though it didn't lock.
	if g := chooseGrid(in, "fit"); g.Source != "fit" || !strings.Contains(g.Reason, "-grid fit") {
		t.Errorf("-grid fit: %s (%s)", g.Source, g.Reason)
	}
	// Old results have no envelope: the old rule, and the reason says why.
	in.Onsets = nil
	if g := chooseGrid(in, "auto"); g.Source != "astra" || !strings.Contains(g.Reason, "no onset envelope") {
		t.Errorf("no envelope: %s (%s)", g.Source, g.Reason)
	}
}

func TestOnsetsJSONRoundTrip(t *testing.T) {
	in := clickOnsets(122, 0.2, 60)
	b, err := json.Marshal(struct {
		O Onsets `json:"onsets,omitempty"`
	}{in})
	if err != nil {
		t.Fatal(err)
	}
	if len(b) > 4*len(in) {
		t.Errorf("packed size %d bytes for %d frames: not compact", len(b), len(in))
	}
	var out struct {
		O Onsets `json:"onsets"`
	}
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatal(err)
	}
	if len(out.O) != len(in) {
		t.Fatalf("len %d, want %d", len(out.O), len(in))
	}
	// The packed copy fits the same grid as the original.
	a, _ := analyzer.FitGrid(in, 122, 0)
	c, ok := analyzer.FitGrid(out.O, 122, 0)
	if !ok || math.Abs(a.BPM-c.BPM) > 0.005 || math.Abs(a.PhaseS-c.PhaseS) > 0.002 {
		t.Errorf("fit changed after packing: %+v vs %+v", a, c)
	}
	// An empty envelope is left out of the file entirely.
	if b, _ := json.Marshal(struct {
		O Onsets `json:"onsets,omitempty"`
	}{}); string(b) != "{}" {
		t.Errorf("empty = %s", b)
	}
	if err := json.Unmarshal([]byte(`{"onsets":{"n":5,"u16":"AAA="}}`), &out); err == nil {
		t.Error("a truncated envelope should not load")
	}
}
