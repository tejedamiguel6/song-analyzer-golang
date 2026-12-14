package analyzer

import "math"

// Whole-recording beat grid fit.
//
// Session measures tempo blind from ~45 s of audio. That is enough to name a
// tempo but not to extrapolate beats across a whole song: a 0.5% tempo error
// drifts more than a second over four minutes. FitGrid solves the easier
// problem instead. Given a tempo that is already roughly right (from a public
// database, a model, or Session itself), it folds the onset envelope of the
// WHOLE recording at candidate beat periods near that tempo and keeps the one
// where the onsets pile up most sharply on a single point of the beat cycle.
// Folding several minutes of audio averages out room noise that defeats a
// blind estimate, and pins the tempo to a few thousandths of a BPM.
//
// It assumes one steady tempo (drum machines, sequenced music). A song that
// drifts or changes tempo shows up as a low Lift.

const (
	// OnsetFPS is the frame rate of the envelope OnsetEnvelope returns.
	OnsetFPS = onsetFPS

	// MinGridLift is the Lift at or above which a fit counts as locked. Noise
	// fits at about 1.1-1.5 (see TestFitGridNoiseDoesNotLock); clear beats in
	// a noisy, echoing room fit above 3.
	MinGridLift = 2.0

	// DefaultGridSearch is how far around the prior tempo FitGrid looks.
	DefaultGridSearch = 0.015

	// focusWindowS is the half-width of the window around the beat within
	// which onset energy counts as "on the beat".
	focusWindowS = 0.035

	// onsetLagS is how far the envelope's peak trails the frame start: a
	// click reaches full strength in the Hann-windowed frame centred on it,
	// i.e. the frame that starts half a frame earlier.
	onsetLagS = float64(onsetFrame) / 2 / SampleRate

	// multipleMargin is how much better 3/2 or 2/3 of the prior must fit
	// before it replaces the prior. With a share s of the onset energy on the
	// beat and the rest on the off-beats, the true tempo beats a 2/3 lock by
	// a factor 2s and loses to it by 0.5/s, so 1.25 corrects a wrong prior
	// whenever s > 0.63 and never overrules a right one unless s < 0.4.
	multipleMargin = 1.25

	minFitBPM, maxFitBPM = 35.0, 260.0
)

// GridFit is a beat grid fitted to a whole recording.
type GridFit struct {
	BPM float64 `json:"bpm"`
	// PhaseS is the time of the first beat, in seconds from the recording's
	// first sample (0 <= PhaseS < one beat).
	PhaseS float64 `json:"phase_s"`
	// Focus is the share (0-1) of onset energy within ±35 ms of a beat.
	Focus float64 `json:"focus"`
	// Lift is Focus divided by the share that would fall there by chance:
	// about 1 means no beat was found at this tempo.
	Lift float64 `json:"lift"`
	// PriorBPM is the tempo the search started from, and Multiple the ratio
	// of the fitted tempo to it (1, 1.5, 0.667, 2 or 0.5).
	PriorBPM float64 `json:"prior_bpm"`
	Multiple float64 `json:"multiple"`
}

// Locked reports whether the fit found a clear beat.
func (g GridFit) Locked() bool { return g.Lift >= MinGridLift }

// OnsetEnvelope returns the spectral-flux onset envelope of mono 44.1 kHz
// samples of any length, at OnsetFPS frames per second. It is the same
// envelope Session builds, without Session's 90-second cap.
func OnsetEnvelope(samples []float64) []float64 {
	if len(samples) < onsetFrame {
		return nil
	}
	plan := newFFTPlan(onsetFrame)
	tmp := make([]complex128, onsetFrame)
	mag := make([]float64, onsetFrame/2)
	prev := make([]float64, onsetFrame/2)
	maxBin := min(8000*onsetFrame/SampleRate, len(mag))

	env := make([]float64, 0, (len(samples)-onsetFrame)/onsetHop+1)
	for pos := 0; pos+onsetFrame <= len(samples); pos += onsetHop {
		plan.magnitudes(samples[pos:pos+onsetFrame], tmp, mag)
		var flux float64
		for i := 1; i < maxBin; i++ {
			if d := mag[i] - prev[i]; d > 0 {
				flux += d
			}
		}
		mag, prev = prev, mag
		env = append(env, flux)
	}
	return env
}

// FitGrid fits a steady beat grid to env (from OnsetEnvelope) near priorBPM.
// search is the fraction either side of the prior to look in (0 means
// DefaultGridSearch; use ~0.06 when the prior is itself a rough measurement).
//
// Besides the prior it tries 3/2 and 2/3 of it, the confusions a beat
// tracker makes that put lights visibly off the beat, and switches only when
// one of them fits clearly better. Half and double time fit a steady pulse equally
// well, so the prior's choice is kept, except that tempos outside 70-180 BPM
// are folded into that range when the fit survives it.
//
// ok is false when env is too short or priorBPM is unusable.
func FitGrid(env []float64, priorBPM, search float64) (fit GridFit, ok bool) {
	return fitGrid(env, OnsetFPS, priorBPM, search)
}

func fitGrid(env []float64, fps, priorBPM, search float64) (GridFit, bool) {
	if search <= 0 {
		search = DefaultGridSearch
	}
	if len(env) < int(MinSeconds*fps) || priorBPM < minFitBPM || priorBPM > maxFitBPM {
		return GridFit{}, false
	}
	f := newFolder(env, fps)
	if f.total <= 0 {
		return GridFit{}, false
	}

	try := func(mult float64) (GridFit, bool) {
		g, ok := f.search(priorBPM*mult, search)
		g.PriorBPM, g.Multiple = priorBPM, math.Round(mult*1000)/1000
		return g, ok
	}
	best, ok := try(1)
	if !ok {
		return GridFit{}, false
	}
	mult, baseLift := 1.0, best.Lift
	for _, m := range []float64{1.5, 2.0 / 3} {
		if c, ok := try(m); ok && c.Lift >= multipleMargin*baseLift && c.Lift > best.Lift {
			best, mult = c, m
		}
	}
	// Fold into the 70-180 BPM range most music is counted in, unless the
	// beat disappears there (a genuinely slow song with nothing in between).
	for i := 0; i < 2; i++ {
		var m float64
		switch {
		case best.BPM < 70:
			m = mult * 2
		case best.BPM > 180:
			m = mult / 2
		default:
			return best, true
		}
		c, ok := try(m)
		if !ok || c.Lift < 0.7*best.Lift {
			break
		}
		best, mult = c, m
	}
	return best, true
}

// folder holds the conditioned envelope as a sparse list of onset spikes.
type folder struct {
	fps   float64
	durS  float64
	idx   []float64 // frame index of each non-zero spike
	val   []float64
	total float64
	bins  []float64
}

func newFolder(env []float64, fps float64) *folder {
	e := detrend(env, int(fps/2))
	f := &folder{fps: fps, durS: float64(len(env)) / fps}
	for i, v := range e {
		if v > 0 {
			f.idx = append(f.idx, float64(i))
			f.val = append(f.val, v)
			f.total += v
		}
	}
	return f
}

// fold accumulates the spikes by their position within the beat cycle and
// returns the triangular-window score (sharpest pile-up) and its centre, as
// a fraction of the cycle.
func (f *folder) fold(bpm float64) (score, centre float64, nb int) {
	periodS := 60 / bpm
	nb = int(math.Round(periodS / 0.006)) // ~6 ms bins
	nb = max(32, min(nb, 256))
	if cap(f.bins) < nb {
		f.bins = make([]float64, nb)
	}
	bins := f.bins[:nb]
	clear(bins)
	periodF := periodS * f.fps
	for k, i := range f.idx {
		pos := i / periodF
		x := (pos - math.Floor(pos)) * float64(nb)
		b := int(x)
		if b >= nb {
			b = nb - 1
		}
		w := x - float64(b)
		bins[b] += f.val[k] * (1 - w)
		bins[(b+1)%nb] += f.val[k] * w
	}

	binS := periodS / float64(nb)
	half := int(focusWindowS / binS)
	bestC := 0
	for c := 0; c < nb; c++ {
		var s float64
		for d := -half; d <= half; d++ {
			s += bins[((c+d)%nb+nb)%nb] * (1 - math.Abs(float64(d))*binS/focusWindowS)
		}
		if s > score {
			score, bestC = s, c
		}
	}
	// Refine the centre to the energy centroid around the best bin.
	var num, den float64
	for d := -half; d <= half; d++ {
		v := bins[((bestC+d)%nb+nb)%nb]
		num += v * float64(d)
		den += v
	}
	c := float64(bestC)
	if den > 0 {
		c += num / den
	}
	centre = math.Mod(c/float64(nb)+1, 1)
	return score / f.total, centre, nb
}

// focusAt is the share of energy within ±focusWindowS of the cycle point
// centre, for the fold currently in f.bins (call fold first).
func (f *folder) focusAt(bpm, centre float64, nb int) float64 {
	bins := f.bins[:nb]
	binS := 60 / bpm / float64(nb)
	half := int(math.Round(focusWindowS / binS))
	c := int(math.Round(centre * float64(nb)))
	var s float64
	for d := -half; d <= half; d++ {
		s += bins[((c+d)%nb+nb)%nb]
	}
	return s / f.total
}

// search finds the best tempo within ±frac of centreBPM: a coarse sweep in
// steps that move the last beat of the recording by 15 ms, then a fine sweep
// in 2 ms steps around the winner.
func (f *folder) search(centreBPM, frac float64) (GridFit, bool) {
	if centreBPM < minFitBPM || centreBPM > maxFitBPM {
		return GridFit{}, false
	}
	coarse := 0.015 / f.durS
	fine := 0.002 / f.durS
	bestBPM, bestScore := centreBPM, -1.0
	sweep := func(mid, span, step float64) {
		for r := -span; r <= span; r += step {
			bpm := mid * (1 + r)
			if s, _, _ := f.fold(bpm); s > bestScore {
				bestScore, bestBPM = s, bpm
			}
		}
	}
	sweep(centreBPM, frac, coarse)
	sweep(bestBPM, coarse, fine)

	_, centre, nb := f.fold(bestBPM)
	periodS := 60 / bestBPM
	focus := f.focusAt(bestBPM, centre, nb)
	phase := math.Mod(centre*periodS+onsetLagS, periodS)
	return GridFit{
		BPM:    math.Round(bestBPM*1000) / 1000,
		PhaseS: math.Round(phase*1000) / 1000,
		Focus:  math.Round(focus*1000) / 1000,
		Lift:   math.Round(focus/(2*focusWindowS/periodS)*100) / 100,
	}, true
}
