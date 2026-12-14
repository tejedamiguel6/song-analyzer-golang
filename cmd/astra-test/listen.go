package main

// Listen mode: record one song as it plays (Spotify → BlackHole) instead of
// reading a file. The audio stays in memory and is never written to disk.

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"os/signal"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/gordonklaus/portaudio"
	analyzer "github.com/tejedamiguel6/song-analyzer-golang"
)

var errCanceled = errors.New("canceled")

// SpotifyState is what the Spotify desktop app reports over AppleScript.
type SpotifyState struct {
	State     string // "playing", "paused", "stopped"
	ID        string
	Name      string
	Artist    string
	PositionS float64
	DurationS float64
	ReadAt    time.Time // when PositionS was read (estimate)
}

const spotifyScript = `if application "Spotify" is running then
	tell application "Spotify"
		set d to "|"
		return (player state as string) & d & (id of current track) & d & (name of current track) & d & (artist of current track) & d & (player position as string) & d & (duration of current track as string)
	end tell
end if
return ""`

// spotifyNow asks the Spotify desktop app what it is playing. It returns
// nil (no error) when Spotify isn't running. ReadAt on the result estimates
// when the position was read: most of the call is osascript starting up, so
// the read falls near the end of it.
func spotifyNow() (*SpotifyState, error) {
	t0 := time.Now()
	out, err := exec.Command("osascript", "-e", spotifyScript).Output()
	t1 := time.Now()
	if err != nil {
		return nil, err
	}
	s, err := parseSpotify(strings.TrimSpace(string(out)))
	if s != nil {
		s.ReadAt = t1.Add(-t1.Sub(t0) / 4)
	}
	return s, err
}

// posSample is one reading of Spotify's playback position.
type posSample struct {
	At        time.Time
	PositionS float64
}

// songOffset works out where in the song the recording's first sample falls,
// from position readings taken while it played and the wall-clock time of
// that first sample. Each reading gives its own answer; the median is used so
// one late or jumpy reading doesn't move the whole song map, and spreadS (the
// middle 80% of the answers) says how steady Spotify's position was.
func songOffset(samples []posSample, recStart time.Time) (offsetS, spreadS float64) {
	if len(samples) == 0 {
		return 0, 0
	}
	offs := make([]float64, len(samples))
	for i, p := range samples {
		offs[i] = p.PositionS - p.At.Sub(recStart).Seconds()
	}
	sort.Float64s(offs)
	n := len(offs)
	offsetS = offs[n/2]
	if n%2 == 0 {
		offsetS = (offs[n/2-1] + offs[n/2]) / 2
	}
	return offsetS, offs[n-1-n/10] - offs[n/10]
}

func parseSpotify(s string) (*SpotifyState, error) {
	if s == "" {
		return nil, nil
	}
	f := strings.Split(s, "|")
	if len(f) < 6 {
		return nil, fmt.Errorf("unexpected Spotify reply %q", s)
	}
	// Track names may contain "|": the first two and last two fields are fixed.
	n := len(f)
	num := func(v string) float64 {
		x, _ := strconv.ParseFloat(strings.ReplaceAll(strings.TrimSpace(v), ",", "."), 64)
		return x
	}
	return &SpotifyState{
		State:     f[0],
		ID:        f[1],
		Name:      strings.Join(f[2:n-3], "|"),
		Artist:    f[n-3],
		PositionS: num(f[n-2]),
		DurationS: num(f[n-1]) / 1000, // Spotify reports duration in ms
	}, nil
}

// openCapture opens the first input device whose name contains want
// (case-insensitive) with PortAudio, the same way casambi-go captures
// BlackHole, and returns mono float32 little-endian PCM at the analyzer's
// sample rate as a stream. (ffmpeg's avfoundation input drops ~10% of
// BlackHole's audio, which squeezes the recording and inflates BPM.)
//
// latency is how long a sound takes to get from the input to this program,
// as the device reports it: a sample handed over now was heard that long ago.
func openCapture(want string) (r io.Reader, name string, latency time.Duration, closeFn func(), err error) {
	if err := portaudio.Initialize(); err != nil {
		return nil, "", 0, nil, fmt.Errorf("PortAudio: %w", err)
	}
	devices, err := portaudio.Devices()
	if err != nil {
		portaudio.Terminate()
		return nil, "", 0, nil, err
	}
	var dev *portaudio.DeviceInfo
	var names []string
	for _, d := range devices {
		if d.MaxInputChannels == 0 {
			continue
		}
		names = append(names, d.Name)
		if dev == nil && strings.Contains(strings.ToLower(d.Name), strings.ToLower(want)) {
			dev = d
		}
	}
	if dev == nil {
		portaudio.Terminate()
		return nil, "", 0, nil, fmt.Errorf("no audio input matching %q (found: %s)", want, strings.Join(names, ", "))
	}

	channels := min(dev.MaxInputChannels, 2)
	frames := analyzer.SampleRate / 20 // 50 ms
	in := make([]float32, frames*channels)
	stream, err := portaudio.OpenStream(portaudio.StreamParameters{
		Input: portaudio.StreamDeviceParameters{
			Device:   dev,
			Channels: channels,
			Latency:  dev.DefaultHighInputLatency,
		},
		SampleRate:      analyzer.SampleRate,
		FramesPerBuffer: frames,
	}, in)
	if err != nil {
		portaudio.Terminate()
		return nil, "", 0, nil, fmt.Errorf("open %s: %w", dev.Name, err)
	}
	if err := stream.Start(); err != nil {
		stream.Close()
		portaudio.Terminate()
		return nil, "", 0, nil, fmt.Errorf("start %s: %w", dev.Name, err)
	}
	if info := stream.Info(); info != nil {
		latency = info.InputLatency
	}

	pr, pw := io.Pipe()
	done := make(chan struct{})
	go func() {
		defer close(done)
		out := make([]byte, frames*4)
		overflows := 0
		for {
			if err := stream.Read(); err != nil {
				if errors.Is(err, portaudio.InputOverflowed) {
					overflows++
				} else {
					pw.CloseWithError(err)
					return
				}
			}
			for i := 0; i < frames; i++ {
				var v float32
				for c := 0; c < channels; c++ {
					v += in[i*channels+c]
				}
				binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v/float32(channels)))
			}
			if _, err := pw.Write(out); err != nil {
				if overflows > 0 {
					fmt.Fprintf(os.Stderr, "(audio input overflowed %d times)\n", overflows)
				}
				return // reader closed: recording finished
			}
		}
	}()

	closeFn = func() {
		pr.Close() // unblocks the writer goroutine
		<-done
		stream.Stop()
		stream.Close()
		portaudio.Terminate()
	}
	return pr, dev.Name, latency, closeFn, nil
}

// recorderConfig sets when recording starts and stops. All durations are
// measured in audio time, so the logic is deterministic in tests.
type recorderConfig struct {
	Threshold   float64 // RMS level that counts as sound (≈ -50 dBFS)
	WaitS       float64 // give up if no sound arrives within this long
	SilenceS    float64 // stop after this much continuous silence…
	MinS        float64 // …but only once at least this much is recorded
	MaxS        float64 // hard cap (Astra's 20-minute limit)
	ChunkFrames int     // samples per read (0.1 s)
	// OnWait, if set, is called after every 5 s of waiting for sound.
	// allZero is true when every sample so far was exactly 0, which is what
	// macOS delivers when the app lacks Microphone permission.
	OnWait func(waitedS float64, allZero bool)
}

var defaultRecorder = recorderConfig{
	Threshold:   0.003,
	WaitS:       120,
	SilenceS:    5,
	MinS:        30,
	MaxS:        maxDurationSec,
	ChunkFrames: analyzer.SampleRate / 10,
}

// recordSong reads mono float32 PCM from r. It waits for sound, keeps a
// short pre-roll, calls onStart once when sound begins, and stops when a
// value arrives on stop (its text becomes the reason), on cancel, after
// sustained silence, at MaxS, or at EOF. Trailing silence is trimmed.
//
// onStart is told how many samples are already in the recording when it is
// called (the pre-roll plus the chunk that tripped the threshold), so the
// caller can work out when the recording's first sample was heard.
func recordSong(r io.Reader, cfg recorderConfig, stop <-chan string, cancel <-chan struct{}, onStart func(leadSamples int)) ([]float64, string, error) {
	sr := float64(analyzer.SampleRate)
	buf := make([]byte, cfg.ChunkFrames*4)
	chunk := make([]float64, cfg.ChunkFrames)

	var out, preroll []float64
	started := false
	waited, silent := 0, 0 // in samples
	allZero := true
	nextWait := 5 * analyzer.SampleRate
	for {
		select {
		case <-cancel:
			return nil, "", errCanceled
		case reason := <-stop:
			if !started {
				return nil, "", fmt.Errorf("stopped before any sound arrived")
			}
			return trimSilence(out, cfg.Threshold), reason, nil
		default:
		}

		n, err := io.ReadFull(r, buf)
		frames := n / 4
		for i := 0; i < frames; i++ {
			chunk[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4:])))
		}
		c := chunk[:frames]
		loud := rms(c) >= cfg.Threshold

		switch {
		case !started && loud:
			started = true
			out = append(append(out, preroll...), c...)
			if onStart != nil {
				onStart(len(out))
			}
		case !started:
			preroll = append(preroll[:0], c...)
			waited += frames
			for _, v := range c {
				if v != 0 {
					allZero = false
					break
				}
			}
			if cfg.OnWait != nil && waited >= nextWait {
				cfg.OnWait(float64(waited)/sr, allZero)
				nextWait += 5 * analyzer.SampleRate
			}
			if float64(waited)/sr >= cfg.WaitS {
				return nil, "", fmt.Errorf("no sound for %.0fs", cfg.WaitS)
			}
		default:
			out = append(out, c...)
			if loud {
				silent = 0
			} else {
				silent += frames
			}
		}

		if started {
			if float64(silent)/sr >= cfg.SilenceS && float64(len(out))/sr >= cfg.MinS {
				return trimSilence(out, cfg.Threshold), "silence", nil
			}
			if float64(len(out))/sr >= cfg.MaxS {
				return out, "20-minute limit", nil
			}
		}
		if err != nil { // EOF or short read: the input ended
			if !started {
				return nil, "", fmt.Errorf("audio input ended before any sound")
			}
			return trimSilence(out, cfg.Threshold), "input ended", nil
		}
	}
}

func rms(x []float64) float64 {
	if len(x) == 0 {
		return 0
	}
	var s float64
	for _, v := range x {
		s += v * v
	}
	return math.Sqrt(s / float64(len(x)))
}

// trimSilence drops trailing 0.1 s blocks that are below the threshold.
func trimSilence(x []float64, threshold float64) []float64 {
	block := analyzer.SampleRate / 10
	end := len(x)
	for end > 0 {
		start := max(0, end-block)
		if rms(x[start:end]) >= threshold {
			break
		}
		end = start
	}
	return x[:end]
}

// listenRecording records one song from the named input device and turns it
// into a Recording whose times are in the song's own clock when Spotify can
// tell us where playback was when recording began.
//
// With useSpotify false the Spotify app is ignored (for other players, or
// when Spotify is playing on a different device and only controlled here).
//
// skip, if set, is asked once Spotify names the song; returning true abandons
// the recording (the song is already mapped) and returns errAlreadyMapped.
func listenRecording(device string, useSpotify bool, skip func(name, artist string) bool) (*Recording, error) {
	pipe, devName, inputLatency, closeCapture, err := openCapture(device)
	if err != nil {
		return nil, err
	}
	defer closeCapture()

	stop := make(chan string, 4)
	cancel := make(chan struct{})
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt)
	defer signal.Stop(sig)
	go func() {
		if _, ok := <-sig; ok {
			close(cancel)
		}
	}()
	go func() {
		// Only a real Enter stops; no terminal (EOF) must not.
		if _, err := bufio.NewReader(os.Stdin).ReadString('\n'); err == nil {
			stop <- "you pressed Enter"
		}
	}()

	fmt.Printf("Listening on %s.\n", devName)
	if useSpotify {
		fmt.Println("Play a song in Spotify from the start (on this Mac, or on speakers the mic can hear).")
		fmt.Println("Recording stops when the track changes or pauses, or after 5 s of silence.")
	} else {
		fmt.Println("Play a song from the start; recording stops after 5 s of silence.")
	}
	fmt.Println("Press Enter to stop early and analyze, Ctrl+C to quit without sending.")

	// Spotify alignment: start is the Spotify state once it is playing, and
	// positions are its playback-position readings while the song records.
	// recStart is the wall-clock moment the recording's first sample was
	// heard: now, less the samples already recorded, less the input's own
	// latency. (Taking "now" instead put every time in the song map about a
	// quarter of a second late.)
	var (
		mu        sync.Mutex
		start     *SpotifyState
		positions []posSample
		startedAt time.Time
		recStart  time.Time
	)
	addPosition := func(s *SpotifyState) {
		mu.Lock()
		positions = append(positions, posSample{At: s.ReadAt, PositionS: s.PositionS})
		mu.Unlock()
	}
	recDone := make(chan struct{})
	defer close(recDone)
	onStart := func(leadSamples int) {
		startedAt = time.Now()
		recStart = startedAt.Add(-time.Duration(float64(leadSamples)/analyzer.SampleRate*float64(time.Second)) - inputLatency)
		if !useSpotify {
			fmt.Println("● Recording")
			return
		}
		fmt.Println("● Recording")
		go func() {
			tick := time.NewTicker(500 * time.Millisecond)
			defer tick.Stop()
			for {
				s, err := spotifyNow()
				if err != nil || s == nil {
					fmt.Println("  (Spotify app not detected; will stop on silence or Enter)")
					return
				}
				if s.State == "playing" {
					mu.Lock()
					start = s
					mu.Unlock()
					addPosition(s)
					fmt.Printf("  Song: “%s” by %s (%s into the track)\n", s.Name, s.Artist, fmtTime(s.PositionS))
					if skip != nil && skip(s.Name, s.Artist) {
						stop <- reasonAlreadyMapped
						return
					}
					watchSpotify(s.ID, stop, addPosition)
					return
				}
				select {
				case <-recDone:
					return
				case <-tick.C:
				}
			}
		}()
	}

	cfg := defaultRecorder
	warned := false
	cfg.OnWait = func(waitedS float64, allZero bool) {
		switch {
		case allZero && !warned:
			warned = true
			fmt.Printf("\n⚠ %s is giving pure digital silence. If music is playing, macOS is\n", devName)
			fmt.Println("  almost certainly blocking audio input for this terminal app: open System")
			fmt.Println("  Settings → Privacy & Security → Microphone, turn on the app you're running")
			fmt.Println("  this in (e.g. Visual Studio Code), quit and reopen it, then try again.")
			fmt.Println("  Press Ctrl+C to quit.")
		case !allZero && int(waitedS)%30 == 0:
			fmt.Printf("…still waiting for sound (%.0fs). Is music playing where %s can hear it?\n", waitedS, devName)
		}
	}
	samples, reason, err := recordSong(pipe, cfg, stop, cancel, onStart)
	if err != nil {
		if errors.Is(err, errCanceled) {
			return nil, err
		}
		return nil, fmt.Errorf("%w. Check that Spotify is playing on this Mac, its sound output goes to BlackHole (e.g. a Multi-Output Device), and this terminal app has Microphone permission", err)
	}
	if reason == reasonAlreadyMapped {
		mu.Lock()
		name, artist := start.Name, start.Artist
		mu.Unlock()
		return nil, fmt.Errorf("“%s” by %s is %w", name, artist, errAlreadyMapped)
	}
	dur := float64(len(samples)) / analyzer.SampleRate
	fmt.Printf("■ Stopped (%s) after %s\n", reason, fmtTime(dur))
	if dur < analyzer.MinSeconds {
		return nil, fmt.Errorf("only %.0fs recorded; need at least %.0fs", dur, analyzer.MinSeconds)
	}

	mu.Lock()
	st := start
	off, spread := songOffset(positions, recStart)
	nPos := len(positions)
	mu.Unlock()

	rec := &Recording{Name: "recording-" + startedAt.Format("2006-01-02-150405")}
	if st != nil {
		rec.Name = st.Name
		rec.Artist = st.Artist
		rec.SpotifyID = spotifyTrackID(st.ID)
		fmt.Printf("Song clock: set from %d Spotify position readings that agree within %.0f ms (input latency %.0f ms).\n",
			nPos, spread*1000, inputLatency.Seconds()*1000)
		if spread > 0.25 {
			fmt.Println("  That spread is wide: Spotify's position was jumpy (or the song was scrubbed), so times may be off by that much.")
		}
		// Drop audio recorded before the song began (room noise), keeping
		// a quarter second so the first beat isn't clipped.
		if lead := -off - 0.25; lead > 0 {
			cut := min(len(samples), int(lead*analyzer.SampleRate))
			samples = samples[cut:]
			off += float64(cut) / analyzer.SampleRate
		}
		// Track changes are noticed up to ~2 s late; drop the next song's
		// opening by cutting at the song's known length.
		if st.DurationS > 0 {
			keep := int((st.DurationS - off + 0.25) * analyzer.SampleRate)
			if keep > 0 && keep < len(samples) {
				samples = samples[:keep]
			}
		}
		rec.OffsetS = off
		if off > 2 {
			fmt.Printf("Note: recording began %s into the song, so Astra won't hear the start.\n", fmtTime(off))
		}
		if missed := st.DurationS - (off + float64(len(samples))/analyzer.SampleRate); missed > 5 {
			fmt.Printf("Note: recording ended %s before the song did.\n", fmtTime(missed))
		}
	}
	dur = float64(len(samples)) / analyzer.SampleRate
	rec.DurationS = dur
	if dur < analyzer.MinSeconds {
		return nil, fmt.Errorf("only %.0fs of the song recorded; need at least %.0fs", dur, analyzer.MinSeconds)
	}

	// DSP on 60 s from 30 s in (or from the start if the recording is short).
	from := 0
	if dur >= 30+analyzer.TargetSeconds {
		from = 30 * analyzer.SampleRate
	}
	to := min(len(samples), from+60*analyzer.SampleRate)
	rec.Profile, err = dspFromSamples(samples[from:to], rec.Name, rec.Artist,
		int((rec.OffsetS+float64(from)/analyzer.SampleRate)*1000))
	if err != nil {
		return nil, fmt.Errorf("DSP analysis: %w", err)
	}
	rec.Onsets = analyzer.OnsetEnvelope(samples)
	if rec.MP3, err = encodeSamplesMP3(samples); err != nil {
		return nil, err
	}
	return rec, nil
}

// watchSpotify polls once a second and sends a stop reason when the track
// changes or stays paused for two polls. Each reading taken while the song
// plays is passed to onPosition. It exits quietly if Spotify stops
// answering, leaving silence detection and Enter as the stop signals.
func watchSpotify(id string, stop chan<- string, onPosition func(*SpotifyState)) {
	paused := 0
	for range time.Tick(time.Second) {
		s, err := spotifyNow()
		if err != nil || s == nil {
			return
		}
		if s.ID != id {
			stop <- "track changed"
			return
		}
		if s.State != "playing" {
			if paused++; paused >= 2 {
				stop <- "Spotify paused"
				return
			}
		} else {
			paused = 0
			if onPosition != nil {
				onPosition(s)
			}
		}
	}
}

// encodeSamplesMP3 pipes in-memory PCM through ffmpeg to a mono MP3.
func encodeSamplesMP3(samples []float64) ([]byte, error) {
	raw := make([]byte, len(samples)*4)
	for i, v := range samples {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(float32(v)))
	}
	cmd := exec.Command("ffmpeg", "-v", "error", "-f", "f32le", "-ar", strconv.Itoa(analyzer.SampleRate),
		"-ac", "1", "-i", "-", "-b:a", "128k", "-f", "mp3", "-")
	cmd.Stdin = bytes.NewReader(raw)
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("ffmpeg encode: %w", err)
	}
	return out, nil
}
