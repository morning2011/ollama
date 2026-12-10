package parsers

import (
	"bytes"
	"unicode"
	"unicode/utf8"
)

// streamBuffer holds bytes that have not yet been emitted as parser events.
//
// A bare strings.Builder forces quadratic behavior on chunked input: every
// Add call that withholds even a single byte (a partial tag, trailing
// whitespace, an in-progress tool call) must Reset and re-Write the whole
// pending prefix. streamBuffer instead keeps an append-only backing array
// with cursors:
//
//   - head:    already-emitted bytes (space available for compaction)
//   - anchors: per delimiter, the first pending offset still to search
//   - unread:  bytes in [head, unread) are pending parser input
//   - wsStart: offset (relative to head) of the first byte of the trailing
//     whitespace run; equals len() when the pending bytes do not end in
//     whitespace
//
// Discarding a prefix only moves head, so bytes are copied at most twice
// total (once on append, once on compaction). No method copies the pending
// bytes: callers inspect zero-copy byte slices and only materialize a string
// when emitting an event. The trailing-whitespace span and delimiter searches
// are maintained incrementally, so every per-chunk operation is bounded by
// the chunk size plus the largest delimiter — parsing is linear in total
// input size regardless of how many chunks it arrives in.
type streamBuffer struct {
	data    []byte
	head    int
	unread  int
	wsStart int
	// leadWS is the length of the leading-whitespace run of the pending view
	// (0 when the first pending byte is not whitespace). Maintained
	// incrementally so leadingNonWhitespace is O(1).
	leadWS int
	// anchors record, per delimiter, the first pending offset that still needs
	// searching. A miss advances only that delimiter's anchor while keeping the
	// maxDelimLen-1 byte cross-chunk window, so searching one tag can never hide
	// a different tag and total search work stays linear.
	anchors map[string]int
}

// anchorFor returns the current search anchor for delim.
func (b *streamBuffer) anchorFor(delim string) int {
	if b.anchors == nil {
		return 0
	}
	return b.anchors[delim]
}

// setAnchorFor records an advanced search anchor for delim.
func (b *streamBuffer) setAnchorFor(delim string, anchor int) {
	if b.anchors == nil {
		b.anchors = make(map[string]int)
	}
	b.anchors[delim] = anchor
}

// shiftAnchors moves every per-delimiter anchor back by n discarded bytes.
func (b *streamBuffer) shiftAnchors(n int) {
	for delim, anchor := range b.anchors {
		if anchor <= n {
			delete(b.anchors, delim)
		} else {
			b.anchors[delim] = anchor - n
		}
	}
}

// maxDelimLen is the longest delimiter the parsers search for. A delimiter
// spanning a chunk boundary can start at most maxDelimLen-1 bytes before the
// newest chunk, so the anchor never needs to be further back than that.
const maxDelimLen = 12

func (b *streamBuffer) reset() {
	b.data = b.data[:0]
	b.head = 0
	b.unread = 0
	b.wsStart = 0
	b.leadWS = 0
	b.anchors = nil
}

func (b *streamBuffer) len() int {
	return b.unread - b.head
}

// pending returns the unread bytes as a zero-copy slice. The slice is only
// valid until the next mutating call (write/discard/reset/compact).
func (b *streamBuffer) pending() []byte {
	return b.data[b.head:b.unread]
}

// write appends a chunk. Delimiter search bounds are maintained by index:
// the anchor only advances past bytes a search has confirmed delimiter-free,
// so appending never causes a cross-chunk tag to be skipped.
func (b *streamBuffer) write(s string) {
	appendAt := len(b.data)
	// Recompute the leading span only when the pre-append view is empty or
	// already all whitespace: only then can new bytes change where the run ends.
	needLead := b.unread == b.head || b.wsStart == 0
	b.data = append(b.data, s...)
	b.unread = len(b.data)
	b.updateTrailingWhitespace(appendAt)
	if needLead {
		if b.wsStart == 0 {
			// Whole view (including the new chunk) is whitespace.
			b.leadWS = b.len()
		} else {
			b.leadWS = b.scanLeadingWhitespaceLen()
		}
	}
}

// scanLeadingWhitespaceLen measures the leading-whitespace run of the pending
// bytes. Only used when the view starts fresh (after a reset/flush), where
// the scanned bytes are the newly written chunk itself.
func (b *streamBuffer) scanLeadingWhitespaceLen() int {
	pending := b.data[b.head:b.unread]
	off := 0
	for off < len(pending) {
		r, size := utf8.DecodeRune(pending[off:])
		if r == utf8.RuneError || !unicode.IsSpace(r) {
			break
		}
		off += size
	}
	return off
}

// updateTrailingWhitespace recomputes wsStart by scanning only the newly
// appended bytes (backward from the end), extending into the previously
// pending run when the whole new chunk is whitespace and abuts it.
func (b *streamBuffer) updateTrailingWhitespace(appendAt int) {
	pendingLen := b.len()
	// Offset of the first new byte within the pending view.
	chunkStart := appendAt - b.head
	if chunkStart < 0 {
		chunkStart = 0
	}
	if chunkStart >= pendingLen && pendingLen > 0 {
		// Empty chunk: the existing span is still valid.
		return
	}

	// Walk backward over the new chunk while its suffix is whitespace.
	off := pendingLen
	for off > chunkStart {
		r, size := utf8.DecodeLastRune(b.data[b.head : b.head+off])
		if r == utf8.RuneError || !unicode.IsSpace(r) {
			break
		}
		off -= size
	}

	switch {
	case off == pendingLen:
		// New chunk ends in non-whitespace: no run reaches the buffer end.
		b.wsStart = pendingLen
	case off > chunkStart:
		// A non-whitespace rune inside the new chunk bounds the run.
		b.wsStart = off
	default:
		// The entire new chunk is whitespace. Keep the previous run start when
		// the old buffer already ended in whitespace (its run reached the chunk
		// boundary); otherwise a new run begins at the chunk start.
		if chunkStart > 0 && b.wsStart < chunkStart {
			return
		}
		b.wsStart = chunkStart
	}
}

// flush emits the first n pending bytes as a string and discards them.
func (b *streamBuffer) flush(n int) string {
	s := string(b.data[b.head : b.head+n])
	b.discard(n)
	return s
}

// flushAll emits every pending byte and empties the buffer.
func (b *streamBuffer) flushAll() string {
	s := string(b.data[b.head:b.unread])
	b.reset()
	return s
}

// discard drops the first n pending bytes. When most of the backing array is
// spent it is compacted, keeping both memory and total copy work linear.
func (b *streamBuffer) discard(n int) {
	b.head += n
	b.shiftAnchors(n)

	if b.head >= b.unread {
		b.reset()
		return
	}

	// Recompute the trailing span over the remaining view. A scan is only
	// needed when a non-whitespace rune remains (wsStart was beyond the
	// discarded prefix or the old view was not all whitespace); in the
	// all-whitespace case wsStart was already 0 and stays 0 with no scan, so
	// streams of single whitespace bytes remain O(1) per discard.
	if b.wsStart != 0 || b.leadWS != b.len()+n {
		b.wsStart = b.len() - b.scanTrailingWhitespaceLen()
	}
	if b.wsStart == 0 {
		// Entire remaining view is whitespace.
		b.leadWS = b.len()
	} else {
		b.leadWS = b.scanLeadingWhitespaceLen()
	}

	// Compact once the consumed prefix dominates: amortized O(n) copies.
	if b.head >= len(b.data)/2 {
		b.compact()
	}
}

// scanTrailingWhitespaceLen measures the trailing-whitespace run of the
// current pending bytes.
func (b *streamBuffer) scanTrailingWhitespaceLen() int {
	pending := b.data[b.head:b.unread]
	total := 0
	for len(pending) > 0 {
		r, size := utf8.DecodeLastRune(pending)
		if r == utf8.RuneError || !unicode.IsSpace(r) {
			break
		}
		total += size
		pending = pending[:len(pending)-size]
	}
	return total
}

// compact moves pending bytes to the front of the backing array in one copy.
func (b *streamBuffer) compact() {
	n := copy(b.data, b.data[b.head:b.unread])
	// Reslice first: without this the next append would write past the live
	// prefix, leaving stale bytes in the gap that would be re-emitted.
	b.data = b.data[:n]
	b.unread = n
	b.head = 0
	// Compaction invalidates every stored offset.
	b.anchors = nil
	// Recompute the spans over the compacted view.
	b.wsStart = n - b.scanTrailingWhitespaceLen()
	b.leadWS = b.scanLeadingWhitespaceLen()
}

// index reports the byte offset (relative to the pending view) of the first
// occurrence of substr, or -1. On a miss it advances only this delimiter's
// anchor past the bytes proven free of it, leaving the maxDelimLen-1 byte
// window in which a future appended chunk could complete a cross-boundary
// match. Other delimiters keep their own anchors, so this can never hide
// them, and repeated searches stay linear.
func (b *streamBuffer) index(substr string) int {
	anchor := b.anchorFor(substr)
	idx := bytes.Index(b.data[b.head+anchor:b.unread], []byte(substr))
	if idx >= 0 {
		return anchor + idx
	}
	// Miss: bytes up to the cross-boundary window are confirmed free of this
	// delimiter; advance its anchor while keeping the margin.
	if backoff := b.len() - (maxDelimLen - 1); backoff > anchor {
		b.setAnchorFor(substr, backoff)
	}
	return -1
}

// suffixOverlap returns the length of the longest prefix of delim that is a
// suffix of the pending bytes. Both arguments are short tags, so the work is
// bounded by len(delim).
func (b *streamBuffer) suffixOverlap(delim string) int {
	pending := b.data[b.head:b.unread]
	max := len(delim)
	if max > len(pending) {
		max = len(pending)
	}
	for i := max; i > 0; i-- {
		if bytes.HasSuffix(pending, []byte(delim[:i])) {
			return i
		}
	}
	return 0
}

// trailingWhitespace returns the byte length of trailing Unicode whitespace in
// the pending view, using the incrementally maintained span.
func (b *streamBuffer) trailingWhitespace() int {
	ws := b.len() - b.wsStart
	if ws < 0 {
		return 0
	}
	return ws
}

// trimLeftWhitespace discards leading Unicode whitespace and returns how many
// bytes were dropped.
func (b *streamBuffer) trimLeftWhitespace() int {
	pending := b.data[b.head:b.unread]
	dropped := 0
	for len(pending) > 0 {
		r, size := utf8.DecodeRune(pending)
		if r == utf8.RuneError || !unicode.IsSpace(r) {
			break
		}
		dropped += size
		pending = pending[size:]
	}
	if dropped > 0 {
		b.discard(dropped)
	}
	return dropped
}

// hasPrefix reports whether the pending view starts with s.
func (b *streamBuffer) hasPrefix(s string) bool {
	return bytes.HasPrefix(b.data[b.head:b.unread], []byte(s))
}

// isPrefixOf reports whether the pending view is a (possibly empty) prefix of s.
func (b *streamBuffer) isPrefixOf(s string) bool {
	pending := b.data[b.head:b.unread]
	return len(pending) <= len(s) && bytes.Equal(pending, []byte(s[:len(pending)]))
}

// leadingNonWhitespace returns the offset of the first non-whitespace rune
// without modifying the buffer. Returns len(pending) for whitespace-only
// input.
func (b *streamBuffer) leadingNonWhitespace() int {
	return b.leadWS
}

// withholdBeforeSuffix returns how many trailing bytes to keep when a suffix
// of overlapLen bytes might still grow into a delimiter: the partial match
// plus any whitespace directly preceding it.
//
// It scans backward over the bytes before the match, stopping at the first
// non-whitespace rune. Callers only reach this when a delimiter overlap
// exists, so the pure-whitespace streaming path (which never overlaps a tag)
// is unaffected and stays O(1) per chunk.
func (b *streamBuffer) withholdBeforeSuffix(overlapLen int) int {
	pending := b.data[b.head:b.unread]
	prefixEnd := len(pending) - overlapLen
	if prefixEnd <= 0 {
		return overlapLen
	}
	prefix := pending[:prefixEnd]
	wsBefore := 0
	for len(prefix) > 0 {
		r, size := utf8.DecodeLastRune(prefix)
		if r == utf8.RuneError || !unicode.IsSpace(r) {
			break
		}
		wsBefore += size
		prefix = prefix[:len(prefix)-size]
	}
	return overlapLen + wsBefore
}
