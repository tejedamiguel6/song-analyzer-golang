package main

import (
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
		g := chooseGrid(&c.dsp, m, c.mode)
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
	if g := chooseGrid(&analyzer.TrackProfile{BPM: 105.5, TempoConfidence: 0.3}, none, "astra"); g.Source != "dsp" {
		t.Errorf("no Astra tempo: got %s", g.Source)
	}
}
