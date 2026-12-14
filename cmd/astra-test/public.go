package main

// Public tempo lookup. A song's published tempo is a better starting point
// for the beat grid than a blind measurement through a room mic: the grid fit
// (analyzer.FitGrid) only has to refine it against the recording. Two free
// services are asked, neither needing a key:
//
//   - ReccoBeats, by Spotify track ID: tempo, key, ISRC, duration.
//   - Deezer, by the ISRC ReccoBeats returns: an independent tempo to
//     cross-check (often missing: Deezer reports 0 for many tracks).
//
// Nothing here is trusted on its own. Published tempos are sometimes half,
// double, 2/3 or 3/2 of the real one, or belong to another version of the
// song; the fit decides, and a tempo the recording doesn't support is dropped.

import (
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/url"
	"strings"
	"time"
)

var (
	reccoBeatsURL = "https://api.reccobeats.com/v1"
	deezerURL     = "https://api.deezer.com"

	// publicLookup is cleared by -no-public; manualBPM is set by -bpm.
	publicLookup = true
	manualBPM    float64

	publicHTTP = &http.Client{Timeout: 8 * time.Second}
)

// PublicTempo is what public sources say about a track.
type PublicTempo struct {
	BPM    float64 `json:"bpm"`    // the tempo to start the grid fit from
	Source string  `json:"source"` // "reccobeats", "deezer" or "manual"
	Key    string  `json:"key,omitempty"`
	ISRC   string  `json:"isrc,omitempty"`
	// DurationS is the published length, to spot a different version.
	DurationS     float64 `json:"duration_s,omitempty"`
	ReccoBeatsBPM float64 `json:"reccobeats_bpm,omitempty"`
	DeezerBPM     float64 `json:"deezer_bpm,omitempty"`
	Note          string  `json:"note,omitempty"`
}

var pitchClass = []string{"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"}

// plausibleBPM rejects the zeros and junk values public databases contain.
func plausibleBPM(b float64) bool { return b >= 40 && b <= 220 }

// relatedTempo reports whether a and b are the same tempo within tol, or one
// is a half, double, 2/3 or 3/2 reading of the other; ratio is b's multiple.
func relatedTempo(a, b, tol float64) (ratio float64, ok bool) {
	if a <= 0 || b <= 0 {
		return 0, false
	}
	for _, f := range []float64{1, 2, 0.5, 1.5, 2.0 / 3} {
		if math.Abs(a-b*f)/a <= tol {
			return f, true
		}
	}
	return 0, false
}

// spotifyTrackID strips "spotify:track:" or an open.spotify.com URL down to
// the bare ID; "" if s isn't a Spotify track (e.g. a local file).
func spotifyTrackID(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.Index(s, "/track/"); i >= 0 {
		s = s[i+len("/track/"):]
		if j := strings.IndexAny(s, "?/"); j >= 0 {
			s = s[:j]
		}
	} else if rest, ok := strings.CutPrefix(s, "spotify:track:"); ok {
		s = rest
	} else if strings.Contains(s, ":") {
		return ""
	}
	if len(s) != 22 {
		return ""
	}
	for _, r := range s {
		if !(r >= '0' && r <= '9' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z') {
			return ""
		}
	}
	return s
}

func getJSON(c *http.Client, rawURL string, v any) error {
	req, err := http.NewRequest("GET", rawURL, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "song-map-tool/0.1")
	resp, err := c.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		return fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	return json.NewDecoder(resp.Body).Decode(v)
}

// lookupPublic asks ReccoBeats, then Deezer, about a Spotify track. It
// returns nil (no error) when neither knows a usable tempo.
func lookupPublic(c *http.Client, spotifyID string) (*PublicTempo, error) {
	var feat struct {
		Content []struct {
			ISRC  string  `json:"isrc"`
			Tempo float64 `json:"tempo"`
			Key   *int    `json:"key"`
			Mode  *int    `json:"mode"`
		} `json:"content"`
	}
	q := "?ids=" + url.QueryEscape(spotifyID)
	rbErr := getJSON(c, reccoBeatsURL+"/audio-features"+q, &feat)

	p := &PublicTempo{}
	if rbErr == nil && len(feat.Content) > 0 {
		f := feat.Content[0]
		p.ISRC = f.ISRC
		if plausibleBPM(f.Tempo) {
			p.ReccoBeatsBPM = math.Round(f.Tempo*1000) / 1000
		}
		if f.Key != nil && f.Mode != nil && *f.Key >= 0 && *f.Key < 12 {
			p.Key = pitchClass[*f.Key] + map[bool]string{true: " major", false: " minor"}[*f.Mode == 1]
		}
	}

	// The track record carries the ISRC and length even when the features
	// are missing.
	var track struct {
		Content []struct {
			ISRC       string  `json:"isrc"`
			DurationMs float64 `json:"durationMs"`
		} `json:"content"`
	}
	if rbErr == nil && getJSON(c, reccoBeatsURL+"/track"+q, &track) == nil && len(track.Content) > 0 {
		p.DurationS = track.Content[0].DurationMs / 1000
		if p.ISRC == "" {
			p.ISRC = track.Content[0].ISRC
		}
	}

	if p.ISRC != "" {
		var dz struct {
			BPM      float64 `json:"bpm"`
			Duration float64 `json:"duration"`
			Error    *struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		if getJSON(c, deezerURL+"/track/isrc:"+url.PathEscape(p.ISRC), &dz) == nil && dz.Error == nil && plausibleBPM(dz.BPM) {
			// Same ISRC should mean the same recording; a different length
			// means Deezer filed another version under it.
			if p.DurationS == 0 || math.Abs(dz.Duration-p.DurationS) <= 3 {
				p.DeezerBPM = dz.BPM
			}
		}
	}

	switch {
	case p.ReccoBeatsBPM > 0 && p.DeezerBPM > 0:
		p.BPM, p.Source = p.ReccoBeatsBPM, "reccobeats"
		switch ratio, ok := relatedTempo(p.ReccoBeatsBPM, p.DeezerBPM, 0.02); {
		case !ok:
			p.Note = fmt.Sprintf("ReccoBeats (%.1f) and Deezer (%.1f) disagree", p.ReccoBeatsBPM, p.DeezerBPM)
		case ratio != 1:
			p.Note = fmt.Sprintf("ReccoBeats (%.1f) is %.3g× Deezer (%.1f)", p.ReccoBeatsBPM, ratio, p.DeezerBPM)
		default:
			p.Note = "ReccoBeats and Deezer agree"
		}
	case p.ReccoBeatsBPM > 0:
		p.BPM, p.Source = p.ReccoBeatsBPM, "reccobeats"
	case p.DeezerBPM > 0:
		p.BPM, p.Source = p.DeezerBPM, "deezer"
	default:
		return nil, rbErr
	}
	return p, nil
}

// attachPublic fills rec.Public from -bpm or the public services, once.
// Lookup failures are reported and otherwise ignored: the grid falls back to
// the model's and the DSP's tempo.
func attachPublic(rec *Recording) {
	if rec.Public != nil {
		return
	}
	if manualBPM > 0 {
		rec.Public = &PublicTempo{BPM: manualBPM, Source: "manual"}
		return
	}
	if !publicLookup || rec.SpotifyID == "" {
		return
	}
	p, err := lookupPublic(publicHTTP, rec.SpotifyID)
	switch {
	case err != nil:
		fmt.Printf("Public tempo lookup failed (%v); continuing without it.\n", err)
	case p == nil:
		fmt.Println("Public tempo: none listed for this track.")
	default:
		rec.Public = p
	}
}

func (p *PublicTempo) String() string {
	s := fmt.Sprintf("%.1f BPM", p.BPM)
	if p.Key != "" {
		s += ", " + p.Key
	}
	s += " (" + p.Source
	if p.Note != "" {
		s += "; " + p.Note
	}
	return s + ")"
}
