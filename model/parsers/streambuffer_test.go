package parsers

import (
	"math/rand"
	"testing"
	"unicode"
	"unicode/utf8"
)

func refTrailingWhitespace(s []byte) int {
	total := 0
	for len(s) > 0 {
		r, size := utf8.DecodeLastRune(s)
		if r == utf8.RuneError || !unicode.IsSpace(r) {
			break
		}
		total += size
		s = s[:len(s)-size]
	}
	return total
}

func refLeadingWhitespace(s []byte) int {
	total := 0
	for len(s) > 0 {
		r, size := utf8.DecodeRune(s)
		if r == utf8.RuneError || !unicode.IsSpace(r) {
			break
		}
		total += size
		s = s[size:]
	}
	return total
}

// TestStreamBufferWhitespaceInvariant drives a streamBuffer through a random
// mix of writes, discards and trims and checks the maintained trailing
// whitespace span against a direct scan of the pending bytes.
func TestStreamBufferWhitespaceInvariant(t *testing.T) {
	chunks := []string{"a", " ", "\n", "bc", "  ", "\t", "界", " d ", "</", "x", "", "  \n"}
	rng := rand.New(rand.NewSource(42))

	for iter := 0; iter < 2000; iter++ {
		var b streamBuffer
		var ref []byte
		var history []string
		for step := 0; step < 30; step++ {
			op := rng.Intn(4)
			switch op {
			case 0, 1:
				c := chunks[rng.Intn(len(chunks))]
				b.write(c)
				ref = append(ref, c...)
				history = append(history, "write("+c+")")
			case 2:
				if b.len() > 0 {
					n := rng.Intn(b.len()) + 1
					b.discard(n)
					ref = ref[n:]
					history = append(history, "discard("+itoa(n)+")")
				}
			case 3:
				dropped := b.trimLeftWhitespace()
				ref = ref[dropped:]
				history = append(history, "trimLeft("+itoa(dropped)+")")
			}

			got := b.pending()
			if string(got) != string(ref) {
				t.Fatalf("iter %d step %d history=%v: pending=%q want=%q (head=%d unread=%d)",
					iter, step, history, string(got), string(ref), b.head, b.unread)
			}
			wantWS := refTrailingWhitespace(ref)
			if gotWS := b.trailingWhitespace(); gotWS != wantWS {
				t.Fatalf("iter %d step %d history=%v: trailingWhitespace=%d want=%d pending=%q wsStart=%d len=%d",
					iter, step, history, gotWS, wantWS, string(ref), b.wsStart, b.len())
			}
			wantLead := refLeadingWhitespace(ref)
			if gotLead := b.leadingNonWhitespace(); gotLead != wantLead {
				t.Fatalf("iter %d step %d history=%v: leadingNonWhitespace=%d want=%d pending=%q leadWS=%d",
					iter, step, history, gotLead, wantLead, string(ref), b.leadWS)
			}
			if b.len() > 0 {
				overlap := 3
				if overlap > b.len() {
					overlap = b.len()
				}
				want := withholdRef(ref, overlap)
				if got := b.withholdBeforeSuffix(overlap); got != want {
					t.Fatalf("iter %d step %d history=%v: withhold=%d want=%d pending=%q",
						iter, step, history, got, want, string(ref))
				}
			}
		}
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}

func withholdRef(ref []byte, overlap int) int {
	end := len(ref) - overlap
	if end < 0 {
		end = 0
	}
	return overlap + refTrailingWhitespace(ref[:end])
}

// TestStreamBufferDelimiterSearch checks index and suffixOverlap against
// direct byte/string operations across random write/discard sequences.
func TestStreamBufferDelimiterSearch(t *testing.T) {
	chunks := []string{"a", "<", "/", "too", "tool", "_", "call", ">", "x", "</too"}
	rng := rand.New(rand.NewSource(7))
	for iter := 0; iter < 1000; iter++ {
		var b streamBuffer
		var ref []byte
		for step := 0; step < 25; step++ {
			if rng.Intn(3) == 0 && b.len() > 0 {
				n := rng.Intn(b.len()) + 1
				b.discard(n)
				ref = ref[n:]
			} else {
				c := chunks[rng.Intn(len(chunks))]
				b.write(c)
				ref = append(ref, c...)
			}
			if got := b.suffixOverlap("</tool_call>"); got != overlapRef(string(ref), "</tool_call>") {
				t.Fatalf("iter %d step %d: overlap=%d want=%d pending=%q", iter, step, got, overlapRef(string(ref), "</tool_call>"), string(ref))
			}
			for _, delim := range []string{"<tool_call>", "</tool_call>", "tool"} {
				got := b.index(delim)
				want := indexRef(string(ref), delim)
				switch {
				case got < 0:
					if want >= b.anchorFor(delim) {
						t.Fatalf("iter %d step %d: index(%q)=%d want=%d anchor=%d pending=%q", iter, step, delim, got, want, b.anchorFor(delim), string(ref))
					}
				case got < b.anchorFor(delim) || string(ref[got:got+len(delim)]) != delim:
					t.Fatalf("iter %d step %d: index(%q)=%d is not a valid match (anchor=%d pending=%q)", iter, step, delim, got, b.anchorFor(delim), string(ref))
				}
			}
		}
	}
}

func overlapRef(s, delim string) int {
	max := len(delim)
	if max > len(s) {
		max = len(s)
	}
	for i := max; i > 0; i-- {
		if len(s) >= i && s[len(s)-i:] == delim[:i] {
			return i
		}
	}
	return 0
}

func indexRef(s, sub string) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return i
		}
	}
	return -1
}

// TestStreamBufferAnchorFindsTagAtEveryOffset writes a delimiter one byte at a
// time into a long buffer and asserts index finds it no matter where the
// cross-chunk boundary falls.
func TestStreamBufferAnchorFindsTagAtEveryOffset(t *testing.T) {
	delim := "</tool_call>"
	for gap := 0; gap < 40; gap++ {
		var b streamBuffer
		// Seed non-tag bytes in writes of varying sizes.
		for i := 0; i < gap; i++ {
			b.write("z")
		}
		var built string
		for i := 0; i < gap; i++ {
			built += "z"
		}
		// Feed the delimiter and trailing content one byte at a time.
		stream := delim + "tail"
		for i := 0; i < len(stream); i++ {
			b.write(stream[i : i+1])
			built += stream[i : i+1]
			idx := b.index(delim)
			want := indexOf(built, delim)
			if want >= 0 && idx != want {
				t.Fatalf("gap=%d after %d bytes: index=%d want=%d anchor=%d pending=%q",
					gap, i+1, idx, want, b.anchorFor(delim), built)
			}
		}
	}
}

func indexOf(s, sub string) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return i
		}
	}
	return -1
}
