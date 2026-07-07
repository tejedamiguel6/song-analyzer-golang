# song-analyzer

Per-track audio profiles for Go: tempo, beat grid, key, energy, and mood
measured from raw PCM — plus an optional AI enrichment layer (genre, moods,
refined scores, lighting direction) via the Claude API.

Built as a local replacement for Spotify's retired `audio-features` /
`audio-analysis` endpoints. Extracted from
[casambi-go](https://github.com/tejedamiguel6/casambi-go), where it drives a
music-reactive lighting rig.

## Layers

**DSP (`Session`)** — feed mono 44.1 kHz samples while a song plays; after
~45 s, `Finalize` returns a `TrackProfile`: BPM + beat phase (grid-locked to
track time), key/mode, energy, loudness, dynamics, brightness, and heuristic
danceability/valence. Cheap enough for real-time capture loops.

**AI (`Enricher`)** — sends track metadata (and DSP measurements when
available) to Claude and returns an `Enrichment`: genre tags, moods, refined
0-1 scores, a suggested color palette, pulse style, and song structure when
the model genuinely knows the track. Output is validated and clamped.

**Store** — a JSON-file cache of profiles so each track is analyzed once.

## Usage

```go
import analyzer "github.com/tejedamiguel6/song-analyzer-golang"

// DSP profiling from live audio
sess := analyzer.NewSession("Digital Love", "Daft Punk", progressMS)
sess.Feed(samples) // mono float64 @ 44.1 kHz, call from capture loop
if sess.Done() {
    profile, err := sess.Finalize()
    ...
}

// AI enrichment — with a DSP profile...
enr := analyzer.NewEnricher(apiKey, "") // "" = default model
ai, err := enr.Enrich(profile)

// ...or from metadata alone (no audio needed)
ai, err = enr.EnrichTrack("Digital Love", "Daft Punk", nil)

// Persistent cache
store := analyzer.LoadStore("profiles.json", "")
store.Put(profile)
```

## License

MIT
