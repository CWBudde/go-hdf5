package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func readSegments(t *testing.T, path string) []seg {
	t.Helper()
	var out bytes.Buffer
	if err := writeMap(&out, path); err != nil {
		t.Fatal(err)
	}
	var result struct{ Segments []seg }
	if err := json.Unmarshal(out.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	return result.Segments
}

func TestLegacyRootHeader(t *testing.T) {
	segments := readSegments(t, "../../testdata/compound_test.h5")
	want := seg{Start: 96, End: 136, Kind: kindObjHdr, Name: "/"}
	for _, s := range segments {
		if s == want {
			return
		}
	}
	t.Fatalf("missing root header %+v in %+v", want, segments)
}

func TestHeapNameDoesNotBecomeBTree(t *testing.T) {
	data, err := os.ReadFile("../../testdata/compound_test.h5")
	if err != nil {
		t.Fatal(err)
	}
	// Give the existing dataset a same-length name beginning with a
	// metadata marker. The link still belongs to the local heap.
	path := filepath.Join(t.TempDir(), "renamed.h5")
	data = bytes.ReplaceAll(data, []byte("measurements\x00"), []byte("TREEurements\x00"))
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	segments := readSegments(t, path)
	var hasDataset, hasHeap bool
	for _, s := range segments {
		hasDataset = hasDataset || (s.Kind == kindObjHdr && s.Name == "/TREEurements")
		hasHeap = hasHeap || (s.Kind == kindLHeap && s.Start == 712 && s.End == 800)
		if s.Kind == kindBTree && s.Start >= 712 && s.Start < 800 {
			t.Errorf("local heap data was mislabeled as B-tree: %+v", s)
		}
	}
	if !hasDataset || !hasHeap {
		t.Fatalf("expected renamed dataset and local heap in %+v", segments)
	}
}

func TestLegacyGroupContinuation(t *testing.T) {
	segments := readSegments(t, "../../testdata/with_attributes.h5")
	want := seg{Start: 8856, End: 8960, Kind: kindObjHdr, Name: "/group1/"}
	for _, s := range segments {
		if s == want {
			return
		}
	}
	t.Fatalf("missing group continuation %+v", want)
}
