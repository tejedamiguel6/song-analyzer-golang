package main

// Results cache and retry queue.
//
// A song whose results file already holds a song map is skipped, so nothing
// is recorded or paid for twice (pass -force to redo it). When the Astra call
// fails, the encoded recording is kept in <out>/pending/ so -retry can resend
// it without listening again; it is deleted once the retry succeeds.

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	analyzer "github.com/tejedamiguel6/song-analyzer-golang"
)

var errAlreadyMapped = errors.New("already mapped")

// reasonAlreadyMapped is the stop reason listen mode uses to abandon a
// recording of a song that is already in the results.
const reasonAlreadyMapped = "already mapped"

func resultBase(name, artist string) string {
	if artist != "" {
		return safeFileName(artist + " - " + name)
	}
	return safeFileName(name)
}

func resultPath(outDir, name, artist string) string {
	return filepath.Join(outDir, resultBase(name, artist)+".json")
}

// alreadyMapped reports whether a results file for the song exists and holds
// a parsed song map (a failed or unparseable run doesn't count).
func alreadyMapped(outDir, name, artist string) bool {
	b, err := os.ReadFile(resultPath(outDir, name, artist))
	if err != nil {
		return false
	}
	var r struct {
		SongMap *SongMap `json:"song_map"`
	}
	return json.Unmarshal(b, &r) == nil && r.SongMap != nil
}

// pendingMeta is everything besides the audio needed to resend a recording.
type pendingMeta struct {
	Name       string                 `json:"name"`
	Artist     string                 `json:"artist"`
	OffsetS    float64                `json:"offset_s"`
	DurationS  float64                `json:"duration_s"`
	LabelsPath string                 `json:"labels_path,omitempty"`
	Profile    *analyzer.TrackProfile `json:"dsp"`
	Error      string                 `json:"error,omitempty"`
	AudioFile  string                 `json:"audio_file,omitempty"` // ChatGPT exports: neutral MP3 name
	SpotifyID  string                 `json:"spotify_id,omitempty"`
	Public     *PublicTempo           `json:"public,omitempty"`
	Onsets     Onsets                 `json:"onsets,omitempty"`
	SavedAt    time.Time              `json:"saved_at"`
}

// metaFor gathers what must be saved beside a recording's audio.
func metaFor(rec *Recording) pendingMeta {
	return pendingMeta{
		Name:       rec.Name,
		Artist:     rec.Artist,
		OffsetS:    rec.OffsetS,
		DurationS:  rec.DurationS,
		LabelsPath: rec.LabelsPath,
		Profile:    rec.Profile,
		SpotifyID:  rec.SpotifyID,
		Public:     rec.Public,
		Onsets:     rec.Onsets,
		SavedAt:    time.Now(),
	}
}

// recording rebuilds a Recording (without audio) from saved details.
func (m *pendingMeta) recording() *Recording {
	return &Recording{
		Name:       m.Name,
		Artist:     m.Artist,
		Profile:    m.Profile,
		DurationS:  m.DurationS,
		OffsetS:    m.OffsetS,
		LabelsPath: m.LabelsPath,
		SpotifyID:  m.SpotifyID,
		Public:     m.Public,
		Onsets:     m.Onsets,
	}
}

func pendingDir(outDir string) string { return filepath.Join(outDir, "pending") }

// savePending keeps a recording whose Astra call failed; returns the MP3 path.
func savePending(outDir string, rec *Recording, cause error) (string, error) {
	dir := pendingDir(outDir)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	base := filepath.Join(dir, resultBase(rec.Name, rec.Artist))
	pm := metaFor(rec)
	pm.Error = cause.Error()
	meta, err := json.MarshalIndent(pm, "", "  ")
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(base+".mp3", rec.MP3, 0o600); err != nil {
		return "", err
	}
	if err := os.WriteFile(base+".json", meta, 0o600); err != nil {
		os.Remove(base + ".mp3")
		return "", err
	}
	return base + ".mp3", nil
}

// listPending returns the metadata files of recordings awaiting a retry.
func listPending(outDir string) ([]string, error) {
	paths, err := filepath.Glob(filepath.Join(pendingDir(outDir), "*.json"))
	sort.Strings(paths)
	return paths, err
}

// readMeta loads the details saved next to a kept or exported recording.
func readMeta(metaPath string) (*pendingMeta, error) {
	b, err := os.ReadFile(metaPath)
	if err != nil {
		return nil, err
	}
	var m pendingMeta
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, fmt.Errorf("%s: %w", filepath.Base(metaPath), err)
	}
	if m.Profile == nil {
		return nil, fmt.Errorf("%s: no DSP profile saved", filepath.Base(metaPath))
	}
	return &m, nil
}

// loadPending turns a saved recording back into a Recording.
func loadPending(metaPath string) (*Recording, error) {
	m, err := readMeta(metaPath)
	if err != nil {
		return nil, err
	}
	mp3, err := os.ReadFile(strings.TrimSuffix(metaPath, ".json") + ".mp3")
	if err != nil {
		return nil, err
	}
	rec := m.recording()
	rec.MP3, rec.PendingPath = mp3, metaPath
	return rec, nil
}

func removePending(metaPath string) {
	os.Remove(strings.TrimSuffix(metaPath, ".json") + ".mp3")
	os.Remove(metaPath)
}
