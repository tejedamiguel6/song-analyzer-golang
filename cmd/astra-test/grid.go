package main

// Beat-grid choice. The DSP tracker gives a precise grid from clean audio,
// but through a room mic its confidence can fall low and its tempo drift
// (In The City: DSP 105.5 BPM at 0.49 vs Astra 110, whose section starts sat
// on exact 8-bar boundaries at 110). When the DSP isn't confident, snap to
// Astra's tempo instead, with the phase fitted to Astra's own moments.

import (
	"fmt"
	"math"

	analyzer "github.com/tejedamiguel6/song-analyzer-golang"
)

// minDSPConfidence is the tempo confidence at or above which the DSP grid is
// trusted outright.
const minDSPConfidence = 0.6

// gridMode is set from -grid: "auto", "dsp" or "astra".
var gridMode = "auto"

// Grid is the beat grid timestamps are snapped to.
type Grid struct {
	BPM     float64 `json:"bpm"`
	PhaseMS float64 `json:"phase_ms"` // first beat's offset within a beat period, song time
	Source  string  `json:"source"`   // "dsp" or "astra"
	Reason  string  `json:"reason"`
	// FitMS is how far, on average, Astra's confident moments sit from the
	// nearest beat of this grid. Lower means the grid matches what Astra heard.
	FitMS float64 `json:"fit_ms"`
}

// sameTempo reports whether a and b agree within tol, allowing for the
// tracker locking onto half or double time.
func sameTempo(a, b, tol float64) bool {
	if a <= 0 || b <= 0 {
		return false
	}
	for _, f := range []float64{1, 2, 0.5} {
		if math.Abs(a-b*f)/a <= tol {
			return true
		}
	}
	return false
}

// anchorTimes are the moments used to fit and score a grid: section starts
// and confident events, skipping the recording's first and last instants
// (which mark the cutoff, not the music).
func anchorTimes(m *SongMap) []float64 {
	var ts []float64
	for i, s := range m.Sections {
		if i > 0 {
			ts = append(ts, s.StartS)
		}
	}
	for _, e := range m.Events {
		if e.Confidence >= 0.8 && e.Type != "other" {
			ts = append(ts, e.TimeS)
		}
	}
	return ts
}

// fitPhase returns the phase (seconds, within one period) that best lines a
// grid of the given BPM up with times, using the circular mean.
func fitPhase(times []float64, bpm float64) float64 {
	period := 60 / bpm
	var x, y float64
	for _, t := range times {
		a := 2 * math.Pi * t / period
		x += math.Cos(a)
		y += math.Sin(a)
	}
	if x == 0 && y == 0 {
		return 0
	}
	a := math.Atan2(y, x)
	if a < 0 {
		a += 2 * math.Pi
	}
	return a / (2 * math.Pi) * period
}

// gridFitMS is the mean distance (ms) from each time to its nearest beat.
func gridFitMS(times []float64, bpm, phaseS float64) float64 {
	if len(times) == 0 || bpm <= 0 {
		return 0
	}
	period := 60 / bpm
	var sum float64
	for _, t := range times {
		d := math.Mod(t-phaseS, period)
		if d < 0 {
			d += period
		}
		sum += math.Min(d, period-d)
	}
	return math.Round(sum / float64(len(times)) * 1000)
}

// chooseGrid picks the grid to snap to, per gridMode.
func chooseGrid(p *analyzer.TrackProfile, m *SongMap, mode string) Grid {
	anchors := anchorTimes(m)
	dsp := Grid{BPM: p.BPM, PhaseMS: p.BeatPhaseMS, Source: "dsp"}
	dsp.FitMS = gridFitMS(anchors, dsp.BPM, dsp.PhaseMS/1000)

	astraOK := m.BPM >= 40 && m.BPM <= 250 && len(anchors) >= 3
	astra := Grid{BPM: m.BPM, Source: "astra"}
	if astraOK {
		phase := fitPhase(anchors, m.BPM)
		astra.PhaseMS = math.Round(phase * 1000)
		astra.FitMS = gridFitMS(anchors, m.BPM, phase)
	}

	switch {
	case mode == "dsp" || (mode == "astra" && !astraOK):
		dsp.Reason = "chosen with -grid dsp"
		if mode == "astra" {
			dsp.Reason = "Astra gave no usable tempo"
		}
		return dsp
	case mode == "astra":
		astra.Reason = "chosen with -grid astra"
		return astra
	case p.TempoConfidence >= minDSPConfidence:
		dsp.Reason = fmt.Sprintf("DSP confidence %.2f ≥ %.2f", p.TempoConfidence, minDSPConfidence)
		return dsp
	case !astraOK:
		dsp.Reason = fmt.Sprintf("DSP confidence %.2f is low, but Astra gave no usable tempo", p.TempoConfidence)
		return dsp
	case sameTempo(p.BPM, m.BPM, 0.02):
		dsp.Reason = fmt.Sprintf("DSP confidence %.2f is low, but its %.1f BPM agrees with Astra", p.TempoConfidence, p.BPM)
		return dsp
	default:
		astra.Reason = fmt.Sprintf("DSP confidence %.2f < %.2f and its %.1f BPM disagrees with Astra",
			p.TempoConfidence, minDSPConfidence, p.BPM)
		return astra
	}
}
