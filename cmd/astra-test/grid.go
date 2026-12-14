package main

// Beat-grid choice.
//
// First choice is a grid fitted to the whole recording (analyzer.FitGrid),
// started from the best tempo we have: a public listing, then the model's
// tempo, then the DSP's blind estimate. The fit pins the tempo closely
// enough to count beats across the entire song, and its phase comes from the
// audio rather than from the model's timestamps.
//
// When no steady beat can be found that way (or a result was saved before
// onset envelopes were kept), the older rule applies: the DSP's 45-second
// grid if it is confident, otherwise the model's tempo with the phase fitted
// to the model's own moments. Through a room mic the DSP's confidence is
// rarely above its noise floor, which is why that rule is only the fallback.

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"

	analyzer "github.com/tejedamiguel6/song-analyzer-golang"
)

// minDSPConfidence is the tempo confidence at or above which the DSP grid is
// trusted outright.
const minDSPConfidence = 0.6

// gridMode is set from -grid: "auto", "fit", "dsp" or "astra".
var gridMode = "auto"

// Grid is the beat grid timestamps are snapped to.
type Grid struct {
	BPM     float64 `json:"bpm"`
	PhaseMS float64 `json:"phase_ms"` // first beat's offset within a beat period, song time
	Source  string  `json:"source"`   // "fit", "dsp" or "astra"
	Reason  string  `json:"reason"`
	// FitMS is how far, on average, Astra's confident moments sit from the
	// nearest beat of this grid. It measures agreement between the model and
	// the grid, not accuracy: a model that rounds its times to its own tempo
	// scores well against that tempo whatever the music does.
	FitMS float64 `json:"fit_ms"`
	// Prior and Lift describe a "fit" grid: where the starting tempo came
	// from, and how clearly the recording's onsets pile up on the beats
	// (about 1 = no beat found; analyzer.MinGridLift or more = locked).
	Prior string  `json:"prior,omitempty"`
	Lift  float64 `json:"lift,omitempty"`
	// Fits lists every starting tempo that was tried against the recording.
	Fits []FitTry `json:"fits,omitempty"`
}

// FitTry is one whole-recording fit from one starting tempo.
type FitTry struct {
	Prior string `json:"prior"` // "reccobeats", "deezer", "manual", "astra" or "dsp"
	analyzer.GridFit
	Locked bool `json:"locked"`
}

// gridInputs is everything chooseGrid can draw on. Map is nil in a dry run;
// Onsets is empty for results saved before envelopes were kept.
type gridInputs struct {
	Profile *analyzer.TrackProfile
	Map     *SongMap
	Onsets  Onsets
	// OnsetStartS is the song time of the envelope's first sample.
	OnsetStartS float64
	Public      *PublicTempo
}

// Onsets is a recording's onset envelope (analyzer.OnsetEnvelope). It is
// saved with results and kept recordings so the grid can be refitted later
// without the audio; it is a loudness-change curve at 86 frames a second and
// cannot be turned back into sound. In JSON it is packed as 16-bit values.
type Onsets []float64

type packedOnsets struct {
	FPS  float64 `json:"fps"`
	N    int     `json:"n"`
	Peak float64 `json:"peak"`
	U16  string  `json:"u16"` // base64 of little-endian uint16, scaled so 65535 = Peak
}

func (o Onsets) MarshalJSON() ([]byte, error) {
	p := packedOnsets{FPS: analyzer.OnsetFPS, N: len(o)}
	for _, v := range o {
		p.Peak = math.Max(p.Peak, v)
	}
	raw := make([]byte, 2*len(o))
	if p.Peak > 0 {
		for i, v := range o {
			binary.LittleEndian.PutUint16(raw[2*i:], uint16(math.Round(math.Max(v, 0)/p.Peak*65535)))
		}
	}
	p.U16 = base64.StdEncoding.EncodeToString(raw)
	return json.Marshal(p)
}

func (o *Onsets) UnmarshalJSON(b []byte) error {
	var p packedOnsets
	if err := json.Unmarshal(b, &p); err != nil {
		return err
	}
	raw, err := base64.StdEncoding.DecodeString(p.U16)
	if err != nil {
		return err
	}
	if len(raw) != 2*p.N {
		return fmt.Errorf("onsets: %d bytes for %d frames", len(raw), p.N)
	}
	out := make(Onsets, p.N)
	for i := range out {
		out[i] = float64(binary.LittleEndian.Uint16(raw[2*i:])) / 65535 * p.Peak
	}
	*o = out
	return nil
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
	if m == nil {
		return nil
	}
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

// fitTries fits a grid to the whole recording from each tempo we have, in
// order of trust: public listing, the model, the DSP's blind estimate (which
// gets a wider search because it is the roughest).
func fitTries(in gridInputs) []FitTry {
	if len(in.Onsets) == 0 {
		return nil
	}
	var tries []FitTry
	add := func(prior string, bpm, search float64) {
		if g, ok := analyzer.FitGrid(in.Onsets, bpm, search); ok {
			tries = append(tries, FitTry{Prior: prior, GridFit: g, Locked: g.Locked()})
		}
	}
	if in.Public != nil && in.Public.BPM > 0 {
		add(in.Public.Source, in.Public.BPM, 0)
	}
	if in.Map != nil && in.Map.BPM >= 40 && in.Map.BPM <= 250 {
		add("astra", in.Map.BPM, 0)
	}
	if in.Profile != nil && in.Profile.BPM > 0 {
		add("dsp", in.Profile.BPM, 0.06)
	}
	return tries
}

// fitGridFrom turns a whole-recording fit into a Grid on the song's clock.
func fitGridFrom(t FitTry, in gridInputs, anchors []float64) Grid {
	period := 60 / t.BPM
	phase := math.Mod(in.OnsetStartS+t.PhaseS, period)
	if phase < 0 {
		phase += period
	}
	g := Grid{BPM: t.BPM, PhaseMS: math.Round(phase * 1000), Source: "fit", Prior: t.Prior, Lift: t.Lift}
	g.FitMS = gridFitMS(anchors, g.BPM, phase)
	g.Reason = fmt.Sprintf("%s tempo %.1f refined against the whole recording (lift %.1f)", t.Prior, t.PriorBPM, t.Lift)
	if t.Multiple != 1 {
		g.Reason = fmt.Sprintf("%s tempo %.1f was a %.3g× reading; the recording fits %.1f (lift %.1f)",
			t.Prior, t.PriorBPM, 1/t.Multiple, t.BPM, t.Lift)
	}
	return g
}

// chooseGrid picks the grid to snap to, per gridMode.
func chooseGrid(in gridInputs, mode string) Grid {
	p, m := in.Profile, in.Map
	if p == nil {
		p = &analyzer.TrackProfile{}
	}
	anchors := anchorTimes(m)
	tries := fitTries(in)

	var noFit string
	if mode == "auto" || mode == "fit" {
		best := -1
		for i, t := range tries {
			if mode == "auto" && t.Locked {
				best = i // first locked fit, in order of trust
				break
			}
			if mode == "fit" && (best < 0 || t.Lift > tries[best].Lift) {
				best = i
			}
		}
		if best >= 0 {
			g := fitGridFrom(tries[best], in, anchors)
			if mode == "fit" {
				g.Reason += "; chosen with -grid fit"
			}
			g.Fits = tries
			return g
		}
		switch {
		case len(in.Onsets) == 0:
			noFit = "no onset envelope saved with this result"
		case len(tries) == 0:
			noFit = "no usable tempo to fit from"
		default:
			top := 0.0
			for _, t := range tries {
				top = math.Max(top, t.Lift)
			}
			noFit = fmt.Sprintf("no steady beat found in the recording (best lift %.1f, need %.1f)", top, analyzer.MinGridLift)
		}
		mode = "auto"
	}

	g := chooseLegacyGrid(p, m, anchors, mode)
	if noFit != "" {
		g.Reason += "; " + noFit
	}
	g.Fits = tries
	return g
}

// chooseLegacyGrid is the rule used when the recording can't be fitted: the
// DSP's short-window grid or the model's tempo.
func chooseLegacyGrid(p *analyzer.TrackProfile, m *SongMap, anchors []float64, mode string) Grid {
	dsp := Grid{BPM: p.BPM, PhaseMS: p.BeatPhaseMS, Source: "dsp"}
	dsp.FitMS = gridFitMS(anchors, dsp.BPM, dsp.PhaseMS/1000)

	astraOK := m != nil && m.BPM >= 40 && m.BPM <= 250 && len(anchors) >= 3
	astra := Grid{Source: "astra"}
	if astraOK {
		astra.BPM = m.BPM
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
