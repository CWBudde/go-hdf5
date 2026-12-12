// Command bytemap lists which HDF5 structure occupies which byte range of a
// file, as JSON on stdout. It was written to draw file-layout figures.
//
// Usage: bytemap FILE.h5
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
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
	if err := writeMap(os.Stdout, os.Args[1]); err != nil {
		panic(err)
	}
}

func writeMap(out io.Writer, path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	f, err := hdf5.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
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
	end := uint64(len(data))
	heaps := make(map[uint64]bool)
	addHeap := func(off uint64) {
		headerSize := uint64(8 + 2*L + O)
		if heaps[off] || off >= end || end-off < headerSize {
			return
		}
		b := data[off:]
		if string(b[:4]) != "HEAP" || !validSignature(b, O) {
			return
		}
		size, addr := le(b[8:8+L]), le(b[8+2*L:8+2*L+O])
		if size > 0 && (addr >= end || size > end-addr) {
			return
		}
		heaps[off] = true
		add(off, off+headerSize, kindLHeap, "")
		add(addr, addr+size, kindLHeap, "data segment")
	}
	addHeap(sb.RootHeapAddr)
	nDatasets := 0
	seenHeaders := make(map[uint64]bool)
	f.Walk(func(p string, obj hdf5.Object) {
		if _, ok := obj.(*hdf5.Dataset); ok {
			nDatasets++
		}
		located, ok := obj.(interface{ Address() uint64 })
		if !ok {
			return
		}
		address := located.Address()
		if address == 0 || address >= end || seenHeaders[address] {
			return
		}
		seenHeaders[address] = true
		oh, err := core.ReadObjectHeader(r, address, sb)
		if err != nil {
			fmt.Fprintln(os.Stderr, p, err)
			return
		}
		if size := objectHeaderSize(data[address:], oh.Version, sb); size <= end-address {
			add(address, address+size, kindObjHdr, p)
		}
		var layout *core.DataLayoutMessage
		for _, m := range oh.Messages {
			switch m.Type {
			case core.MsgDataLayout:
				layout, _ = core.ParseDataLayoutMessage(m.Data, sb)
			case core.MsgContinuation:
				if len(m.Data) >= O+L {
					a, n := le(m.Data[:O]), le(m.Data[O:O+L])
					if a < end && n <= end-a {
						add(a, a+n, kindObjHdr, p)
					}
				}
			case core.MsgSymbolTable:
				if len(m.Data) >= 2*O {
					addHeap(le(m.Data[O : 2*O]))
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
	// Mark structure extents before probing: payload bytes in a header or
	// local heap can contain strings that look like structure signatures.
	known := append([]seg(nil), segs...)
	sort.Slice(known, func(i, j int) bool { return known[i].Start < known[j].Start })
	var coveredUntil uint64
	next := 0
	sigs := map[string]string{
		"OHDR": kindObjHdr, "TREE": kindBTree, "BTHD": kindBTree, "BTLF": kindBTree,
		"BTIN": kindBTree, "SNOD": kindBTree, "FRHP": kindFHeap, "FHDB": kindFHeap, "FHIB": kindFHeap,
		"HEAP": kindLHeap, "GCOL": kindGHeap, "FSHD": kindFree, "FSSE": kindFree,
	}
	for i := 0; i+4 <= len(data); i++ {
		off := uint64(i)
		for next < len(known) && known[next].Start <= off {
			coveredUntil = max(coveredUntil, known[next].End)
			next++
		}
		if off < coveredUntil {
			i = int(coveredUntil) - 1
			continue
		}
		k, ok := sigs[string(data[i:i+4])]
		if !ok || !validSignature(data[i:], O) {
			continue
		}
		switch k {
		case kindGHeap:
			if i+8+L <= len(data) {
				size := le(data[i+8 : i+8+L])
				if size >= uint64(8+L) && size <= end-off {
					add(off, off+size, k, "")
					coveredUntil = off + size
				}
			}
			continue
		case kindLHeap:
			addHeap(off)
			continue
		}
		starts = append(starts, seg{Start: off, Kind: k})
	}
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
	return json.NewEncoder(out).Encode(map[string]any{
		"file": path, "size": len(data), "superblock": sb.Version, "datasets": nDatasets, "segments": segs,
	})
}

// objectHeaderSize returns the on-disk extent of the initial chunk, not any
// separately addressed continuation chunks.
func objectHeaderSize(b []byte, version uint8, sb *core.Superblock) uint64 {
	if version == 1 && len(b) >= 16 {
		return 16 + uint64(sb.Endianness.Uint32(b[8:12]))
	}
	if version != 2 || len(b) < 6 || string(b[:4]) != "OHDR" {
		return 0
	}
	flags, pos := b[5], 6
	if flags&0x20 != 0 {
		pos += 16 // timestamps
	}
	if flags&0x10 != 0 {
		pos += 4 // attribute phase-change thresholds
	}
	posAfterSize := pos + (1 << (flags & 3))
	if len(b) < posAfterSize+4 {
		return 0
	}
	// The final four bytes are the object-header checksum.
	remaining := len(b) - posAfterSize - 4
	chunkSize := le(b[pos:posAfterSize])
	if chunkSize > uint64(remaining) {
		return 0
	}
	return uint64(posAfterSize+4) + chunkSize
}

// validSignature checks fixed prefix fields before labeling fallback candidates.
// Unversioned OCHK chunks are mapped by their owning header's references.
func validSignature(b []byte, offsetSize int) bool {
	if len(b) < 6 {
		return false
	}
	switch string(b[:4]) {
	case "TREE":
		return len(b) >= 8+2*offsetSize && b[4] <= 1
	case "SNOD", "GCOL":
		return len(b) >= 8 && b[4] == 1 && b[5] == 0
	case "HEAP":
		return len(b) >= 8 && b[4] == 0 && b[5] == 0 && b[6] == 0 && b[7] == 0
	case "OHDR":
		return b[4] == 2 && b[5]&0xc0 == 0
	default:
		return b[4] == 0
	}
}
