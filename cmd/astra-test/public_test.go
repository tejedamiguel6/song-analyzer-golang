package main

import (
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// publicServer fakes ReccoBeats and Deezer. features and track are the
// ReccoBeats bodies; deezer is the Deezer track body.
func publicServer(t *testing.T, features, track, deezer string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/audio-features":
			if r.URL.Query().Get("ids") != "0VjIjW4GlUZAMYd2vXMi3b" {
				t.Errorf("features ids = %q", r.URL.Query().Get("ids"))
			}
			w.Write([]byte(features))
		case r.URL.Path == "/track":
			w.Write([]byte(track))
		case strings.HasPrefix(r.URL.Path, "/track/isrc:"):
			if deezer == "" {
				t.Errorf("Deezer asked without an ISRC to go on: %s", r.URL.Path)
			}
			w.Write([]byte(deezer))
		default:
			t.Errorf("unexpected request %s", r.URL)
			w.WriteHeader(404)
		}
	}))
	oldRB, oldDZ := reccoBeatsURL, deezerURL
	reccoBeatsURL, deezerURL = srv.URL, srv.URL
	t.Cleanup(func() { reccoBeatsURL, deezerURL = oldRB, oldDZ; srv.Close() })
	return srv
}

const (
	rbFeatures = `{"content":[{"isrc":"NLX5D1800002","key":5,"mode":1,"tempo":121.998}]}`
	rbTrack    = `{"content":[{"durationMs":276000,"isrc":"NLX5D1800002"}]}`
)

func TestLookupPublic(t *testing.T) {
	const id = "0VjIjW4GlUZAMYd2vXMi3b"

	// Both sources know the song and agree.
	srv := publicServer(t, rbFeatures, rbTrack, `{"bpm":122,"duration":276}`)
	p, err := lookupPublic(srv.Client(), id)
	if err != nil || p == nil {
		t.Fatalf("p=%v err=%v", p, err)
	}
	if p.BPM != 121.998 || p.Source != "reccobeats" || p.Key != "F major" || p.ISRC != "NLX5D1800002" ||
		p.DurationS != 276 || p.DeezerBPM != 122 || !strings.Contains(p.Note, "agree") {
		t.Errorf("got %+v", p)
	}

	// Deezer lists the tempo at 2/3: kept, but flagged.
	srv = publicServer(t, rbFeatures, rbTrack, `{"bpm":81.3,"duration":276}`)
	p, _ = lookupPublic(srv.Client(), id)
	if p.BPM != 121.998 || !strings.Contains(p.Note, "is 1.5× Deezer") {
		t.Errorf("2/3 case: %+v", p)
	}

	// Deezer's 0 and its not-found error are both "no tempo".
	for _, dz := range []string{`{"bpm":0,"duration":276}`, `{"error":{"message":"no data"}}`} {
		srv = publicServer(t, rbFeatures, rbTrack, dz)
		p, _ = lookupPublic(srv.Client(), id)
		if p == nil || p.DeezerBPM != 0 || p.Source != "reccobeats" || p.Note != "" {
			t.Errorf("deezer %s: %+v", dz, p)
		}
	}

	// A Deezer entry of a different length is another version: ignored.
	srv = publicServer(t, rbFeatures, rbTrack, `{"bpm":128,"duration":439}`)
	if p, _ = lookupPublic(srv.Client(), id); p.DeezerBPM != 0 {
		t.Errorf("other version should be ignored: %+v", p)
	}

	// ReccoBeats has the track but no features: Deezer's tempo is used.
	srv = publicServer(t, `{"content":[]}`, rbTrack, `{"bpm":122,"duration":276}`)
	p, _ = lookupPublic(srv.Client(), id)
	if p == nil || p.BPM != 122 || p.Source != "deezer" || p.Key != "" {
		t.Errorf("deezer only: %+v", p)
	}

	// Junk tempo (a duration filed as BPM) and nothing from Deezer: no result.
	srv = publicServer(t, `{"content":[{"isrc":"X","key":-1,"mode":0,"tempo":276}]}`, `{"content":[]}`, `{"bpm":0}`)
	if p, err = lookupPublic(srv.Client(), id); p != nil || err != nil {
		t.Errorf("junk: p=%+v err=%v", p, err)
	}

	// Nobody knows the song.
	srv = publicServer(t, `{"content":[]}`, `{"content":[]}`, "")
	if p, err = lookupPublic(srv.Client(), id); p != nil || err != nil {
		t.Errorf("unknown: p=%+v err=%v", p, err)
	}
}

func TestLookupPublicServerDown(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(503) }))
	defer srv.Close()
	oldRB, oldDZ := reccoBeatsURL, deezerURL
	reccoBeatsURL, deezerURL = srv.URL, srv.URL
	defer func() { reccoBeatsURL, deezerURL = oldRB, oldDZ }()
	if p, err := lookupPublic(srv.Client(), "0VjIjW4GlUZAMYd2vXMi3b"); p != nil || err == nil {
		t.Errorf("p=%+v err=%v, want an error", p, err)
	}
}

func TestAttachPublic(t *testing.T) {
	publicServer(t, rbFeatures, rbTrack, `{"bpm":122,"duration":276}`)
	old := publicHTTP
	publicHTTP = http.DefaultClient
	defer func() { publicHTTP, manualBPM, publicLookup = old, 0, true }()

	// No Spotify ID (a local file): nothing is asked.
	rec := &Recording{}
	if attachPublic(rec); rec.Public != nil {
		t.Errorf("no ID: %+v", rec.Public)
	}
	// -no-public.
	publicLookup = false
	rec = &Recording{SpotifyID: "0VjIjW4GlUZAMYd2vXMi3b"}
	if attachPublic(rec); rec.Public != nil {
		t.Errorf("-no-public: %+v", rec.Public)
	}
	publicLookup = true
	if attachPublic(rec); rec.Public == nil || rec.Public.BPM != 121.998 {
		t.Errorf("lookup: %+v", rec.Public)
	}
	// -bpm wins and asks nobody.
	manualBPM = 110
	rec = &Recording{SpotifyID: "0VjIjW4GlUZAMYd2vXMi3b"}
	if attachPublic(rec); rec.Public == nil || rec.Public.BPM != 110 || rec.Public.Source != "manual" {
		t.Errorf("-bpm: %+v", rec.Public)
	}
}

func TestRelatedTempoAndPlausible(t *testing.T) {
	for _, c := range []struct {
		a, b  float64
		ratio float64
		ok    bool
	}{
		{122, 122.5, 1, true},
		{122, 61, 2, true},
		{122, 244.2, 0.5, true},
		{122, 81.3, 1.5, true},
		{122, 183, 2.0 / 3, true},
		{122, 110, 0, false},
		{122, 0, 0, false},
	} {
		r, ok := relatedTempo(c.a, c.b, 0.02)
		if ok != c.ok || math.Abs(r-c.ratio) > 1e-9 {
			t.Errorf("relatedTempo(%v, %v) = %v, %v", c.a, c.b, r, ok)
		}
	}
	for b, want := range map[float64]bool{0: false, 39: false, 40: true, 122: true, 220: true, 276: false} {
		if plausibleBPM(b) != want {
			t.Errorf("plausibleBPM(%v) != %v", b, want)
		}
	}
}
