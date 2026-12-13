package analyzer

import (
	"math"
	"math/rand"
	"testing"
)

// beatTrack synthesizes secs of audio with a short decaying 1 kHz click on
// every beat at bpm (the first at firstS). offbeat, if > 0, adds a quieter
// click halfway between beats at that relative level.
func beatTrack(bpm, firstS, secs, offbeat float64) []float64 {
	out := make([]float64, int(secs*SampleRate))
	click := func(at, amp float64) {
		start := int(at * SampleRate)
		for k := 0; k < 600 && start+k < len(out); k++ {
			if start+k >= 0 {
				out[start+k] += amp * math.Sin(2*math.Pi*1000*float64(k)/SampleRate) * math.Exp(-float64(k)/120)
			}
		}
	}
	period := 60 / bpm
	for t := firstS; t < secs; t += period {
		click(t, 0.5)
		if offbeat > 0 {
			click(t+period/2, 0.5*offbeat)
		}
	}
	return out
}

// room makes a clean signal sound like a quiet mic in an echoing room: it
// adds two echoes and broadband noise at noiseAmp.
func room(x []float64, noiseAmp float64, seed int64) []float64 {
	r := rand.New(rand.NewSource(seed))
	out := make([]float64, len(x))
	d1, d2 := 2073, 4983 // 47 ms and 113 ms
	for i, v := range x {
		if i >= d1 {
			v += 0.5 * x[i-d1]
		}
		if i >= d2 {
			v += 0.35 * x[i-d2]
		}
		out[i] = 0.05*v + noiseAmp*r.NormFloat64()
	}
	return out
}

// phaseErrMS is the distance between two beat phases on a circle.
func phaseErrMS(got, want, bpm float64) float64 {
	period := 60 / bpm
	d := math.Mod(got-want, period)
	if d < 0 {
		d += period
	}
	return math.Min(d, period-d) * 1000
}

func TestOnsetEnvelopeMatchesSession(t *testing.T) {
	x := beatTrack(120, 0.2, 30, 0)
	s := NewSession("t", "a", 0)
	s.Feed(x)
	env := OnsetEnvelope(x)
	if len(env) != len(s.onsetEnv) || len(env) == 0 {
		t.Fatalf("lengths differ: %d vs session %d", len(env), len(s.onsetEnv))
	}
	for i := range env {
		if math.Abs(env[i]-s.onsetEnv[i]) > 1e-9*(1+math.Abs(env[i])) {
			t.Fatalf("frame %d: %g vs session %g", i, env[i], s.onsetEnv[i])
		}
	}
	if OnsetEnvelope(x[:100]) != nil {
		t.Error("too-short input should give no envelope")
	}
}

func TestFitGridPinsTempoAndPhase(t *testing.T) {
	// A blind 45 s estimate of this track reads 122.6; over three minutes
	// that would drift ~0.9 s. The fit must land within a few ms instead.
	const bpm, first, secs = 122.0, 0.300, 180.0
	env := OnsetEnvelope(beatTrack(bpm, first, secs, 0))
	g, ok := FitGrid(env, 122.6, 0)
	if !ok || !g.Locked() {
		t.Fatalf("fit = %+v ok=%v, want locked", g, ok)
	}
	if drift := math.Abs(g.BPM-bpm) / bpm * secs * 1000; drift > 10 {
		t.Errorf("BPM %.3f drifts %.0f ms over the track, want < 10", g.BPM, drift)
	}
	if e := phaseErrMS(g.PhaseS, first, bpm); e > 8 {
		t.Errorf("phase %.3f s is %.1f ms from the first beat at %.3f", g.PhaseS, e, first)
	}
	if g.Multiple != 1 || g.PriorBPM != 122.6 {
		t.Errorf("multiple/prior = %v/%v", g.Multiple, g.PriorBPM)
	}
}

func TestFitGridThroughNoisyRoom(t *testing.T) {
	const bpm, first, secs = 110.2, 0.410, 150.0
	clean := beatTrack(bpm, first, secs, 0.4)
	// Clicks peak at 0.025 after the room's attenuation; noise RMS is 0.01.
	env := OnsetEnvelope(room(clean, 0.01, 1))
	g, ok := FitGrid(env, 110, 0)
	if !ok || !g.Locked() {
		t.Fatalf("fit = %+v ok=%v, want locked", g, ok)
	}
	if drift := math.Abs(g.BPM-bpm) / bpm * secs * 1000; drift > 20 {
		t.Errorf("BPM %.3f drifts %.0f ms over the track", g.BPM, drift)
	}
	if e := phaseErrMS(g.PhaseS, first, bpm); e > 15 {
		t.Errorf("phase off by %.1f ms", e)
	}
}

func TestFitGridNoiseDoesNotLock(t *testing.T) {
	for seed := int64(1); seed <= 4; seed++ {
		r := rand.New(rand.NewSource(seed))
		x := make([]float64, 120*SampleRate)
		for i := range x {
			x[i] = 0.01 * r.NormFloat64()
		}
		env := OnsetEnvelope(x)
		for _, prior := range []float64{81, 110, 122, 140} {
			// Even with the wide search used for rough priors.
			if g, ok := FitGrid(env, prior, 0.06); ok && g.Locked() {
				t.Errorf("seed %d prior %v: noise locked: %+v", seed, prior, g)
			} else {
				t.Logf("seed %d prior %v: lift %.2f", seed, prior, g.Lift)
			}
		}
	}
}

func TestFitGridCorrectsWrongMultiples(t *testing.T) {
	const bpm = 122.0
	env := OnsetEnvelope(beatTrack(bpm, 0.25, 120, 0.4))
	cases := []struct {
		name     string
		prior    float64
		multiple float64
	}{
		{"right tempo stays", 122, 1},
		{"two-thirds lock (81 for 122)", 81.2, 1.5},
		{"three-halves lock (183 for 122)", 183.3, 0.667},
		{"half time below 70 is doubled", 61, 2},
	}
	for _, c := range cases {
		g, ok := FitGrid(env, c.prior, 0)
		if !ok || math.Abs(g.BPM-bpm) > 0.05 || g.Multiple != c.multiple || !g.Locked() {
			t.Errorf("%s: got %+v ok=%v, want %.0f BPM at multiple %v", c.name, g, ok, bpm, c.multiple)
		}
	}

	// A genuinely slow song with nothing between the beats is not doubled.
	slow := OnsetEnvelope(beatTrack(60, 0.25, 120, 0))
	if g, ok := FitGrid(slow, 60, 0); !ok || math.Abs(g.BPM-60) > 0.05 {
		t.Errorf("slow song: got %+v ok=%v, want 60 BPM", g, ok)
	}
}

func TestFitGridRejectsUnusableInput(t *testing.T) {
	env := OnsetEnvelope(beatTrack(120, 0, 10, 0))
	if _, ok := FitGrid(env, 120, 0); ok {
		t.Error("10 s of audio should be too short")
	}
	long := OnsetEnvelope(beatTrack(120, 0, 40, 0))
	for _, prior := range []float64{0, 20, 400} {
		if _, ok := FitGrid(long, prior, 0); ok {
			t.Errorf("prior %v should be rejected", prior)
		}
	}
	if _, ok := FitGrid(make([]float64, 5000), 120, 0); ok {
		t.Error("a silent envelope should be rejected")
	}
}
