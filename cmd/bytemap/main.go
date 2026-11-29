// Command bytemap lists which HDF5 structure occupies which byte range of a
// file, as JSON on stdout. It was written to draw file-layout figures.
//
// Usage: bytemap FILE.h5
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"sort"

	hdf5 "github.com/cwbudde/go-hdf5"
	"github.com/cwbudde/go-hdf5/internal/core"
)

// Segment kinds.
const (
	kindObjHdr     = "objhdr"
	kindBTree      = "btree"
	kindFHeap      = "fheap"
	kindLHeap      = "lheap"
	kindGHeap      = "gheap"
	kindFree       = "free"
	kindRaw        = "raw"
	kindSuperblock = "superblock"
)

type seg struct {
	Start, End uint64
	Kind, Name string
}

func le(b []byte) uint64 {
	var v uint64
	for i := len(b) - 1; i >= 0; i-- {
		v = v<<8 | uint64(b[i])
	}
	return v
}

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: bytemap FILE.h5")
		os.Exit(2)
	}
	path := os.Args[1]
	data, err := os.ReadFile(path)
	if err != nil {
		panic(err)
	}
	f, err := hdf5.Open(path)
	if err != nil {
		panic(err)
	}
	sb := f.Superblock()
	O, L := int(sb.OffsetSize), int(sb.LengthSize)
	r := bytes.NewReader(data)
	var segs []seg   // exact extents
	var starts []seg // start only
	add := func(s, e uint64, k, n string) {
		if e > s && e <= uint64(len(data)) {
			segs = append(segs, seg{s, e, k, n})
		}
	}
	nDatasets := 0
	f.Walk(func(p string, obj hdf5.Object) {
		ds, ok := obj.(*hdf5.Dataset)
		if !ok {
			return
		}
		nDatasets++
		if sb.Version == 0 {
			starts = append(starts, seg{Start: ds.Address(), Kind: kindObjHdr, Name: p})
		}
		oh, err := core.ReadObjectHeader(r, ds.Address(), sb)
		if err != nil {
			fmt.Fprintln(os.Stderr, p, err)
			return
		}
		var layout *core.DataLayoutMessage
		for _, m := range oh.Messages {
			switch m.Type {
			case core.MsgDataLayout:
				layout, _ = core.ParseDataLayoutMessage(m.Data, sb)
			case core.MsgContinuation:
				if len(m.Data) >= O+L {
					a, n := le(m.Data[:O]), le(m.Data[O:O+L])
					if sb.Version == 0 {
						add(a, a+n, kindObjHdr, p)
					}
				}
			}
		}
		if layout == nil {
			return
		}
		switch {
		case layout.IsContiguous():
			add(layout.DataAddress, layout.DataAddress+layout.DataSize, kindRaw, p)
		case layout.IsChunked():
			node, err := core.ParseBTreeV1Node(r, layout.DataAddress, uint8(O), len(layout.ChunkSize), layout.ChunkSize)
			if err != nil {
				fmt.Fprintln(os.Stderr, p, "btree:", err)
				return
			}
			chunks, err := node.CollectAllChunks(r, uint8(O), layout.ChunkSize)
			if err != nil {
				fmt.Fprintln(os.Stderr, p, "chunks:", err)
				return
			}
			for _, c := range chunks {
				add(c.Address, c.Address+uint64(c.Key.Nbytes), kindRaw, p)
			}
		}
	})
	inRaw := func(off uint64) bool {
		for _, s := range segs {
			if s.Kind == kindRaw && off >= s.Start && off < s.End {
				return true
			}
		}
		return false
	}
	sigs := map[string]string{
		"OHDR": kindObjHdr, "OCHK": kindObjHdr, "TREE": kindBTree, "BTHD": kindBTree, "BTLF": kindBTree,
		"BTIN": kindBTree, "SNOD": kindBTree, "FRHP": kindFHeap, "FHDB": kindFHeap, "FHIB": kindFHeap,
		"HEAP": kindLHeap, "GCOL": kindGHeap, "FSHD": kindFree, "FSSE": kindFree,
	}
	for i := 0; i+4 <= len(data); i++ {
		k, ok := sigs[string(data[i:i+4])]
		if !ok || inRaw(uint64(i)) {
			continue
		}
		off := uint64(i)
		if (k == kindGHeap || k == kindLHeap) && i+8+2*L+O > len(data) {
			continue // truncated heap header
		}
		switch k {
		case kindGHeap:
			add(off, off+le(data[i+8:i+8+L]), k, "")
			continue
		case kindLHeap:
			b := data[i+8:]
			size, addr := le(b[:L]), le(b[2*L:2*L+O])
			add(addr, addr+size, kindLHeap, "data segment")
		}
		starts = append(starts, seg{Start: off, Kind: k})
	}
	end := uint64(len(data))
	if sb.Version == 0 {
		starts = append(starts, seg{Start: 0, Kind: kindSuperblock})
	} else {
		add(0, 48, kindSuperblock, "")
	}
	// starts run until the next known start or exact segment
	bounds := make([]uint64, 0, 1+len(segs)+len(starts))
	bounds = append(bounds, end)
	for _, s := range segs {
		bounds = append(bounds, s.Start)
	}
	for _, s := range starts {
		bounds = append(bounds, s.Start)
	}
	sort.Slice(bounds, func(i, j int) bool { return bounds[i] < bounds[j] })
	for _, s := range starts {
		j := sort.Search(len(bounds), func(i int) bool { return bounds[i] > s.Start })
		e := end
		if j < len(bounds) {
			e = bounds[j]
		}
		add(s.Start, e, s.Kind, s.Name)
	}
	sort.Slice(segs, func(i, j int) bool { return segs[i].Start < segs[j].Start })
	err = json.NewEncoder(os.Stdout).Encode(map[string]any{
		"file": path, "size": len(data), "superblock": sb.Version, "datasets": nDatasets, "segments": segs,
	})
	if err != nil {
		panic(err)
	}
}
