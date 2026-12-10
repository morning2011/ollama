package parsers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

type parserResult struct {
	content  strings.Builder
	thinking strings.Builder
	calls    []api.ToolCall
}

func feedParser(t *testing.T, p Parser, chunks []string) parserResult {
	t.Helper()
	var res parserResult
	for i, chunk := range chunks {
		c, th, calls, err := p.Add(chunk, i == len(chunks)-1)
		if err != nil {
			t.Fatalf("chunk %d: %v", i, err)
		}
		res.content.WriteString(c)
		res.thinking.WriteString(th)
		res.calls = append(res.calls, calls...)
	}
	return res
}

func chunkEvery(s string, n int) []string {
	var out []string
	for i := 0; i < len(s); i += n {
		end := i + n
		if end > len(s) {
			end = len(s)
		}
		out = append(out, s[i:end])
	}
	return out
}

func sameResult(a, b parserResult) bool {
	if a.content.String() != b.content.String() || a.thinking.String() != b.thinking.String() {
		return false
	}
	if len(a.calls) != len(b.calls) {
		return false
	}
	for i := range a.calls {
		if !toolCallEqual(a.calls[i], b.calls[i]) {
			return false
		}
	}
	return true
}

func runEquiv(t *testing.T, mk func() Parser, input string) {
	t.Helper()
	want := func() parserResult {
		p := mk()
		p.Init(nil, nil, &api.ThinkValue{Value: true})
		return feedParser(t, p, []string{input})
	}()
	for _, size := range []int{1, 2, 3, 4, 7, 16, 64, 257} {
		p := mk()
		p.Init(nil, nil, &api.ThinkValue{Value: true})
		got := feedParser(t, p, chunkEvery(input, size))
		if !sameResult(got, want) {
			t.Fatalf("chunk size %d:\n got  c=%q th=%q calls=%#v\n want c=%q th=%q calls=%#v",
				size, got.content.String(), got.thinking.String(), got.calls,
				want.content.String(), want.thinking.String(), want.calls)
		}
	}
}

func TestQwen3StreamedMatchesOneShot(t *testing.T) {
	mk := func() Parser {
		return &Qwen3Parser{hasThinkingSupport: true, defaultThinking: true}
	}
	inputs := []string{
		"plain answer with no tags",
		"Let me think</think>Then answer.",
		"reasoning<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":1}}</tool_call>tail",
		"two<tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call>mid<tool_call>{\"name\":\"b\",\"arguments\":{}}</tool_call>end",
		"  spaced  \n\t thinking </think>  answer  ",
		strings.Repeat("x", 2048) + "<tool_call>{\"name\":\"f\",\"arguments\":{\"d\":\"" + strings.Repeat("y", 2048) + "\"}}</tool_call>",
	}
	for _, in := range inputs {
		runEquiv(t, mk, in)
	}
}

func TestQwenCoderStreamedMatchesOneShot(t *testing.T) {
	mk := func() Parser {
		return &Qwen3CoderParser{}
	}
	closeParam := "<" + "/parameter>"
	closeFunc := "<" + "/function>"
	xmlCall := toolOpenTag + "<function=w><parameter=x>1" + closeParam + closeFunc + toolCloseTag
	inputs := []string{
		"just text",
		"before" + xmlCall + "after",
		"  leading ws" + xmlCall + "trailing  ",
		"partial tag <tool_ca fakeout text",
	}
	for _, in := range inputs {
		runEquiv(t, mk, in)
	}
}

func TestQwen35StreamedMatchesOneShot(t *testing.T) {
	mk := func() Parser {
		return ParserForName("qwen3.5")
	}
	closeParam := "<" + "/parameter>"
	closeFunc := "<" + "/function>"
	xmlCall := toolOpenTag + "<function=w><parameter=x>1" + closeParam + closeFunc + toolCloseTag
	inputs := []string{
		"<think>reasoning here</think>answer text",
		"think</think>" + xmlCall,
		"reason then </think>before" + xmlCall + "after",
		strings.Repeat("r", 1024) + "</think>" + strings.Repeat("a", 1024),
	}
	for _, in := range inputs {
		runEquiv(t, mk, in)
	}
}

func TestQwen3VLStreamedMatchesOneShot(t *testing.T) {
	mk := func() Parser {
		return &Qwen3VLParser{hasThinkingSupport: true}
	}
	inputs := []string{
		"plain content",
		"think</think>content",
		"reason<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>done",
		strings.Repeat("z", 1500),
	}
	for _, in := range inputs {
		runEquiv(t, mk, in)
	}
}
