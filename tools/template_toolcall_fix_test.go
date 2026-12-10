package tools

import (
	"fmt"
	"math/rand"
	"strings"
	"testing"
	"text/template"
	"time"

	"github.com/ollama/ollama/api"
)

// ttfTools is the collision-prone tool set used by the template parser
// regression tests. Names are deliberately prefixes of one another.
func ttfTools() []api.Tool {
	return []api.Tool{
		{Function: api.ToolFunction{Name: "get_temperature"}},
		{Function: api.ToolFunction{Name: "get_conditions"}},
		{Function: api.ToolFunction{Name: "say_hello"}},
		{Function: api.ToolFunction{Name: "say_hello_world"}},
		{Function: api.ToolFunction{Name: "get_address"}},
		{Function: api.ToolFunction{Name: "add"}},
		{Function: api.ToolFunction{Name: "big_tool"}},
	}
}

// ttfFeed feeds out to a fresh parser in fixed-size chunks and returns the
// aggregated calls and content. A chunk size <= 0 feeds the whole string at
// once (the one-shot reference).
func ttfFeed(t *testing.T, tag string, out string, chunk int) ([]api.ToolCall, string) {
	t.Helper()
	p := NewParserWithTag(ttfTools(), tag)

	var calls []api.ToolCall
	var content string
	if chunk <= 0 {
		cs, c := p.Add(out)
		return cs, c
	}

	for i := 0; i < len(out); i += chunk {
		end := min(i+chunk, len(out))
		cs, c := p.Add(out[i:end])
		calls = append(calls, cs...)
		content += c
	}
	return calls, content
}

func ttfKeyOrder(call api.ToolCall) []string {
	keys := make([]string, 0, call.Function.Arguments.Len())
	for k := range call.Function.Arguments.All() {
		keys = append(keys, k)
	}
	return keys
}

// TestTemplateParserArgumentOrder verifies that argument keys are emitted in
// the model's output order, deterministically across repeated parses and
// independent of chunk boundaries. The previous map-based implementation
// iterated a Go map and produced a random key order on every run.
func TestTemplateParserArgumentOrder(t *testing.T) {
	const argsJSON = `{"zebra":"z","apple":"a","mango":42,"city":"Tokyo","nested":{"b":2,"a":1}}`
	const wantKeys = `[zebra apple mango city nested]`
	const wantString = `{"zebra":"z","apple":"a","mango":42,"city":"Tokyo","nested":{"b":2,"a":1}}`

	outputs := []struct {
		name string
		tag  string
		out  string
	}{
		{"tagged", "<tool_call>", `<tool_call>{"name":"add","arguments":` + argsJSON + `}</tool_call>`},
		{"bare object", "{", `{"name":"add","arguments":` + argsJSON + `}`},
		{"list", "[", `[{"name":"add","arguments":` + argsJSON + `}]`},
	}

	for _, tc := range outputs {
		t.Run(tc.name, func(t *testing.T) {
			for _, chunk := range []int{0, 1, 2, 3, 4, 7} {
				calls, _ := ttfFeed(t, tc.tag, tc.out, chunk)
				if len(calls) != 1 {
					t.Fatalf("chunk=%d: expected 1 call, got %d", chunk, len(calls))
				}
				if got := fmt.Sprint(ttfKeyOrder(calls[0])); got != wantKeys {
					t.Errorf("chunk=%d: key order = %s, want %s", chunk, got, wantKeys)
				}
				if got := calls[0].Function.Arguments.String(); got != wantString {
					t.Errorf("chunk=%d: arguments JSON = %s, want %s", chunk, got, wantString)
				}
			}

			// Repeated one-shot parses must be stable (the original bug was
			// randomized map iteration per run).
			seen := map[string]int{}
			for range 30 {
				calls, _ := ttfFeed(t, tc.tag, tc.out, 0)
				seen[calls[0].Function.Arguments.String()]++
			}
			if len(seen) != 1 {
				t.Fatalf("order not stable across runs: %v", seen)
			}
			if _, ok := seen[wantString]; !ok {
				t.Fatalf("stable output was not the model order: %v", seen)
			}
		})
	}
}

// TestTemplateParserChunkedMatchesOneShot covers multiple tool calls whose
// names contain one another. Feeding the stream in tiny chunks (including
// byte-at-a-time and random boundaries) must yield exactly the same calls,
// order and content as parsing the complete output in one Add.
func TestTemplateParserChunkedMatchesOneShot(t *testing.T) {
	cases := []struct {
		name string
		tag  string
		out  string
	}{
		{
			name: "colliding pair tagged long-then-short",
			tag:  "<tool_call>",
			out:  `<tool_call>{"name": "say_hello_world", "arguments": {"x": 1}}</tool_call><tool_call>{"name": "say_hello", "arguments": {"y": 2}}</tool_call>`,
		},
		{
			name: "colliding pair tagged short-then-long",
			tag:  "<tool_call>",
			out:  `<tool_call>{"name": "say_hello", "arguments": {}}</tool_call><tool_call>{"name": "say_hello_world", "arguments": {"x": 1}}</tool_call>`,
		},
		{
			name: "colliding pair bare objects",
			tag:  "{",
			out:  `{"name": "say_hello_world", "arguments": {"a": 1}}{"name": "say_hello", "arguments": {"b": 2}}`,
		},
		{
			name: "colliding pair list",
			tag:  "[",
			out:  `[{"name": "say_hello", "arguments": {}}, {"name": "say_hello_world", "arguments": {"k": "v"}}]`,
		},
		{
			name: "substring name get_address",
			tag:  "{",
			out:  `{"name": "get_address", "arguments": {"location": "London"}}`,
		},
		{
			name: "multiple distinct calls list",
			tag:  "[",
			out:  `[{"name": "get_temperature", "arguments": {"city": "London", "format": "fahrenheit"}}, {"name": "get_conditions", "arguments": {"location": "Tokyo"}}, {"name": "add", "arguments": {"a": "1", "b": "10"}}]`,
		},
		{
			name: "deepseek plain-text name",
			tag:  "<|tool▁calls▁begin|>",
			out:  "<|tool▁calls▁begin|><|tool▁call▁begin|>function<|tool▁sep|>get_temperature\n```json\n{\"city\": \"Tokyo\"}\n```<|tool▁call▁end|><|tool▁calls▁end|>",
		},
		{
			name: "stringified arguments preserve order",
			tag:  "<tool_call>",
			out:  `<tool_call>{"name": "add", "arguments": "{\"z\": 1, \"a\": 2, \"m\": 3}"}</tool_call>`,
		},
		{
			name: "arguments with arrays and nested objects",
			tag:  "{",
			out:  `{"name": "get_temperature", "arguments": {"city": "Tokyo", "units": ["c", "f"], "meta": {"z": 1, "a": 2}}}`,
		},
		{
			name: "text before and after",
			tag:  "<tool_call>",
			out:  `Let me help. <tool_call>{"name": "get_conditions", "arguments": {"location": "SF"}}</tool_call>Done.`,
		},
	}

	rng := rand.New(rand.NewSource(359))
	chunkSizes := []int{1, 2, 3, 4, 5, 7, 8, 13, 16, 64}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			wantCalls, wantContent := ttfFeed(t, tc.tag, tc.out, 0)
			if len(wantCalls) == 0 {
				t.Fatalf("one-shot reference produced no calls")
			}

			for _, chunk := range chunkSizes {
				gotCalls, gotContent := ttfFeed(t, tc.tag, tc.out, chunk)
				if !ttfCallsEqual(wantCalls, gotCalls) {
					t.Errorf("chunk=%d calls mismatch:\nwant %s\n got %s", chunk, ttfDumpCalls(wantCalls), ttfDumpCalls(gotCalls))
				}
				if gotContent != wantContent {
					t.Errorf("chunk=%d content mismatch:\nwant %q\n got %q", chunk, wantContent, gotContent)
				}
			}

			// Random boundaries, including splits inside multibyte UTF-8 and
			// inside the colliding tool names.
			for r := 0; r < 50; r++ {
				p := NewParserWithTag(ttfTools(), tc.tag)
				var gotCalls []api.ToolCall
				var gotContent string
				for pos := 0; pos < len(tc.out); {
					n := 1 + rng.Intn(9)
					end := min(pos+n, len(tc.out))
					cs, c := p.Add(tc.out[pos:end])
					gotCalls = append(gotCalls, cs...)
					gotContent += c
					pos = end
				}
				if !ttfCallsEqual(wantCalls, gotCalls) {
					t.Errorf("random split #%d calls mismatch:\nwant %s\n got %s", r, ttfDumpCalls(wantCalls), ttfDumpCalls(gotCalls))
				}
				if gotContent != wantContent {
					t.Errorf("random split #%d content mismatch: want %q got %q", r, wantContent, gotContent)
				}
			}
		})
	}
}

func ttfCallsEqual(a, b []api.ToolCall) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].Function.Index != b[i].Function.Index ||
			a[i].Function.Name != b[i].Function.Name ||
			a[i].Function.Arguments.String() != b[i].Function.Arguments.String() {
			return false
		}
	}
	return true
}

func ttfDumpCalls(cs []api.ToolCall) string {
	var b strings.Builder
	for _, c := range cs {
		fmt.Fprintf(&b, "[%d %s %s] ", c.Function.Index, c.Function.Name, c.Function.Arguments.String())
	}
	return b.String()
}

// TestTemplateParserStreamingDelivery ensures a completed call is returned
// as soon as its JSON frame closes rather than being held until the whole
// response is consumed, and that later calls are delivered in output order.
func TestTemplateParserStreamingDelivery(t *testing.T) {
	p := NewParserWithTag(ttfTools(), "<tool_call>")

	first := `<tool_call>{"name": "say_hello", "arguments": {}}</tool_call>`
	cs, content := p.Add(first)
	if len(cs) != 1 || cs[0].Function.Name != "say_hello" {
		t.Fatalf("first complete call not delivered immediately: calls=%+v", cs)
	}
	if content != "" {
		t.Fatalf("unexpected content for tagged call: %q", content)
	}

	// Feed the second call byte-by-byte; it must only appear once its frame
	// is complete, and must keep index 1.
	second := `<tool_call>{"name": "say_hello_world", "arguments": {"k": "v"}}</tool_call>`
	var delivered []api.ToolCall
	for i := 0; i < len(second); i++ {
		cs, _ := p.Add(second[i : i+1])
		delivered = append(delivered, cs...)
	}
	if len(delivered) != 1 || delivered[0].Function.Name != "say_hello_world" || delivered[0].Function.Index != 1 {
		t.Fatalf("second call delivery wrong: %+v", delivered)
	}
}

// TestTemplateParserLargeChunkedPerformance reproduces the regression where
// a ~256KB arguments payload fed in 4-byte chunks made both template paths
// quadratic (the bare-JSON path alone took seconds). Each path must complete
// within 150ms while still returning the complete ordered call.
func TestTemplateParserLargeChunkedPerformance(t *testing.T) {
	// ~256KB of arguments, dominated by one large string value (the shape that
	// made the old full-buffer rescan path quadratic).
	bigArgs := fmt.Sprintf(`{"data": "%s", "zebra": 1, "apple": 2, "mid": [1, 2, 3]}`, strings.Repeat("a", 256*1024-128))
	envelope := `{"name": "big_tool", "arguments": ` + bigArgs + `}`

	qwenTmpl := template.Must(template.New("ttf-qwen").Parse(`{{if .ToolCalls}}<tool_call>{{range .ToolCalls}}{"name": "{{.Function.Name}}", "arguments": {{.Function.Arguments}}}{{end}}</tool_call>{{end}}`))
	jsonTmpl := template.Must(template.New("ttf-json").Parse(`{{if .ToolCalls}}{{range .ToolCalls}}{"name": "{{.Function.Name}}", "arguments": {{.Function.Arguments}}}{{end}}{{end}}`))

	paths := []struct {
		name string
		tmpl *template.Template
		tag  string
		out  string
	}{
		{
			name: "named-tag template path",
			tmpl: qwenTmpl,
			tag:  "<tool_call>",
			out:  "<tool_call>" + envelope + "</tool_call>",
		},
		{
			name: "bare-json template path",
			tmpl: jsonTmpl,
			tag:  "{",
			out:  envelope,
		},
	}

	for _, path := range paths {
		t.Run(path.name, func(t *testing.T) {
			start := time.Now()
			var p *Parser
			if path.tmpl != nil {
				p = NewParser(path.tmpl, ttfTools())
			} else {
				p = NewParserWithTag(ttfTools(), path.tag)
			}

			var calls []api.ToolCall
			for i := 0; i < len(path.out); i += 4 {
				end := min(i+4, len(path.out))
				cs, _ := p.Add(path.out[i:end])
				calls = append(calls, cs...)
			}
			elapsed := time.Since(start)

			if len(calls) != 1 {
				t.Fatalf("expected exactly 1 call, got %d", len(calls))
			}
			if calls[0].Function.Name != "big_tool" {
				t.Fatalf("unexpected tool name %q", calls[0].Function.Name)
			}
			keys := ttfKeyOrder(calls[0])
			if got := strings.Join(keys, ","); got != "data,zebra,apple,mid" {
				t.Fatalf("key order = %q, want data,zebra,apple,mid", got)
			}
			if calls[0].Function.Arguments.Len() != 4 {
				t.Fatalf("expected 4 argument keys, got %d", calls[0].Function.Arguments.Len())
			}

			t.Logf("%s: %d bytes in 4-byte chunks took %v", path.name, len(path.out), elapsed)
			if elapsed > 150*time.Millisecond {
				t.Fatalf("%s took %v, exceeds 150ms budget", path.name, elapsed)
			}
		})
	}
}
