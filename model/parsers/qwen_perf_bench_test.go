package parsers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func makeJSONToolStream(size int) string {
	sb := strings.Builder{}
	sb.WriteString(`<tool_call>{"name":"f","arguments":{"data":"`)
	for sb.Len() < size {
		sb.WriteString("abcd")
	}
	sb.WriteString(`"}}</tool_call>`)
	return sb.String()
}

func feedChunks(b *testing.B, p Parser, stream string, chunkSize int) (calls []api.ToolCall) {
	b.Helper()
	for i := 0; i < len(stream); i += chunkSize {
		end := i + chunkSize
		if end > len(stream) {
			end = len(stream)
		}
		_, _, c, err := p.Add(stream[i:end], end == len(stream))
		if err != nil {
			b.Fatal(err)
		}
		calls = append(calls, c...)
	}
	return calls
}

func newQwen3BenchParser() *Qwen3Parser {
	p := &Qwen3Parser{hasThinkingSupport: false, defaultThinking: false}
	p.Init(nil, nil, &api.ThinkValue{Value: false})
	return p
}

func BenchmarkQwen3ToolArgs256KB4Byte(b *testing.B) {
	stream := makeJSONToolStream(256 * 1024)
	b.ResetTimer()
	for n := 0; n < b.N; n++ {
		calls := feedChunks(b, newQwen3BenchParser(), stream, 4)
		if len(calls) != 1 {
			b.Fatalf("expected 1 call, got %d", len(calls))
		}
	}
}

func BenchmarkQwen3ToolArgs128KB4Byte(b *testing.B) {
	stream := makeJSONToolStream(128 * 1024)
	b.ResetTimer()
	for n := 0; n < b.N; n++ {
		calls := feedChunks(b, newQwen3BenchParser(), stream, 4)
		if len(calls) != 1 {
			b.Fatalf("expected 1 call, got %d", len(calls))
		}
	}
}

func BenchmarkQwen3WhitespaceContent(b *testing.B) {
	for n := 0; n < b.N; n++ {
		p := newQwen3BenchParser()
		for i := 0; i < 16384; i++ {
			if _, _, _, err := p.Add(" ", false); err != nil {
				b.Fatal(err)
			}
		}
	}
}

func BenchmarkQwen3WhitespaceThinking(b *testing.B) {
	for n := 0; n < b.N; n++ {
		p := &Qwen3Parser{hasThinkingSupport: true, defaultThinking: true}
		p.Init(nil, nil, &api.ThinkValue{Value: true})
		for i := 0; i < 16384; i++ {
			if _, _, _, err := p.Add(" ", false); err != nil {
				b.Fatal(err)
			}
		}
	}
}

func BenchmarkQwen35ToolArgs256KB4Byte(b *testing.B) {
	stream := makeXMLToolStream(256 * 1024)
	b.ResetTimer()
	for n := 0; n < b.N; n++ {
		p := ParserForName("qwen3.5")
		p.Init(nil, nil, &api.ThinkValue{Value: false})
		calls := feedChunks(b, p, stream, 4)
		if len(calls) != 1 {
			b.Fatalf("expected 1 call, got %d", len(calls))
		}
	}
}

func BenchmarkQwenCoderToolArgs256KB4Byte(b *testing.B) {
	stream := makeXMLToolStream(256 * 1024)
	b.ResetTimer()
	for n := 0; n < b.N; n++ {
		p := &Qwen3CoderParser{}
		p.Init(nil, nil, nil)
		calls := feedChunks(b, p, stream, 4)
		if len(calls) != 1 {
			b.Fatalf("expected 1 call, got %d", len(calls))
		}
	}
}

func makeXMLToolStream(size int) string {
	sb := strings.Builder{}
	sb.WriteString(toolOpenTag)
	sb.WriteString("<function=write>")
	sb.WriteString("<parameter=content>")
	for sb.Len() < size {
		sb.WriteString("abcd")
	}
	sb.WriteString("<" + "/parameter>")
	sb.WriteString("<" + "/function>")
	sb.WriteString(toolCloseTag)
	return sb.String()
}

func BenchmarkQwen35ToolArgs128KB4Byte(b *testing.B) {
	stream := makeXMLToolStream(128 * 1024)
	b.ResetTimer()
	for n := 0; n < b.N; n++ {
		p := ParserForName("qwen3.5")
		p.Init(nil, nil, &api.ThinkValue{Value: false})
		calls := feedChunks(b, p, stream, 4)
		if len(calls) != 1 {
			b.Fatalf("expected 1 call, got %d", len(calls))
		}
	}
}
