package parsers

import (
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

// chunkCase is a representative model stream for chunk-invariance testing.
type chunkCase struct {
	name  string
	think *api.ThinkValue
	tools []api.Tool
	last  *api.Message
	input string
}

func thinkBool(b bool) *api.ThinkValue { return &api.ThinkValue{Value: b} }

var chunkInvarianceTools = []api.Tool{
	{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "get_weather",
			Description: "Get the weather for a location",
			Parameters: api.ToolFunctionParameters{
				Type:     "object",
				Required: []string{"location"},
				Properties: func() *api.ToolPropertiesMap {
					m := api.NewToolPropertiesMap()
					m.Set("location", api.ToolProperty{Type: api.PropertyType{"string"}})
					m.Set("city", api.ToolProperty{Type: api.PropertyType{"string"}})
					m.Set("days", api.ToolProperty{Type: api.PropertyType{"integer"}})
					return m
				}(),
			},
		},
	},
	{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "get_time",
			Description: "Get the current time",
			Parameters: api.ToolFunctionParameters{
				Type:       "object",
				Properties: api.NewToolPropertiesMap(),
			},
		},
	},
}

// chunkInvarianceCases lists one representative stream per parser and
// thinking mode. Every stream contains a tool call; most also mix thinking
// and regular content.
var chunkInvarianceCases = map[string][]chunkCase{
	"qwen3": {
		{input: `Hello there <tool_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</tool_call>` + "\n\n" + `All done`},
		{name: "two calls", input: `<tool_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</tool_call>` + "\n" + `<tool_call>{"name": "get_time", "arguments": {}}</tool_call>`},
	},
	"qwen3-thinking": {
		{input: `Let me think.</think>

The answer. <tool_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</tool_call>` + "\n" + `Done`},
		{think: thinkBool(false), input: `Hi <tool_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</tool_call> bye`},
	},
	"qwen3.5": {
		{input: "thinking about it</think>\n\nHere you go. <tool_call><function=get_weather><parameter=location>\nParis\n</parameter></function></tool_call>\n\nDone"},
	},
	"qwen3-coder": {
		{input: `Let me help. <tool_call><function=get_weather><parameter=location>Paris</parameter></function></tool_call>` + "\n" + `Done`},
	},
	"qwen3-vl-instruct": {
		{input: `I'll check. <tool_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</tool_call>` + "\n" + `Done`},
	},
	"qwen3-vl-thinking": {
		{input: `I'm thinking</think>

ok <tool_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</tool_call>` + "\n" + `Done`},
	},
	"ministral": {
		{input: `I'll check. [TOOL_CALLS]get_weather[ARGS]{"location": "Paris"} after`},
	},
	"lfm2": {
		{input: `I'll check the weather. <|tool_call_start|>[get_weather(location="Paris")]<|tool_call_end|>` + "\n" + `Done`},
	},
	"lfm2-thinking": {
		{think: thinkBool(true), input: `<think>thinking</think>

content <|tool_call_start|>[get_weather(location="Paris")]<|tool_call_end|> done`},
	},
	"deepseek3": {
		{think: thinkBool(true), input: `thinking</think>

I'll check. <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"location":"Paris"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>` + "\n" + `Done`},
	},
	"cogito": {
		{name: "thinking", think: thinkBool(true), tools: []api.Tool{}, input: `thinking</think>

Here you go.`},
		{input: `Prefix. <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather` + "\n```json\n" + `{"location":"Paris"}` + "\n```" + `<｜tool▁call▁end｜><｜tool▁calls▁end｜>` + "\n" + `Done`},
	},
	"olmo3": {
		{input: `Let me check. <function_calls>get_weather(location="NYC")</function_calls> after`},
	},
	"olmo3-think": {
		{input: `thinking</think>

Here is my response.`},
	},
	"nemotron-3-nano": {
		{input: "thinking</think>\n\nok <tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>\nDone"},
	},
	"glm-4.7": {
		{input: "plan</think>\n\nok <tool_call>get_weather<arg_key>location</arg_key><arg_value>Paris</arg_value></tool_call>\nDone"},
	},
	"flint": {
		{think: thinkBool(false), input: "ok <tool_call>get_weather<arg_key>location</arg_key><arg_value>Paris</arg_value></tool_call> done"},
	},
	"gemma4": {
		{think: thinkBool(true), input: `<|channel>thought<channel|>

The answer. <|tool_call>call:get_weather{location:<|"|>Paris<|"|>}<tool_call|>` + "\n" + `Done`},
	},
	"gemma4-no-thinking": {
		{input: `Answer. <|tool_call>call:get_weather{location:<|"|>Paris<|"|>}<tool_call|> done`},
	},
	"laguna": {
		{think: thinkBool(true), input: "thinking</think>\n\ncontent <tool_call>get_weather\n<arg_key>location</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>\nDone"},
	},
	"ripple": {
		{input: `Prefix. <tool_call>` + "\n" + `{"name": "get_weather", "arguments": {"location": "Paris"}}` + "\n</tool_call>" + "\n" + `Done`},
	},
	"cohere": {
		{input: `plan<|END_THINKING|><|START_ACTION|>[` + "\n" + `{"tool_call_id": "0", "tool_name": "get_weather", "parameters": {"location": "Paris"}}` + "\n]<|END_ACTION|>"},
	},
	"glimmer": {
		{input: ` to=get_weather<|message|><atem:function_calls>` + "\n" + `<atem:invoke name="get_weather">` + "\n" + `<atem:parameter name="location">Paris</atem:parameter>` + "\n" + `</atem:invoke>` + "\n" + `</atem:function_calls><|eot|>`},
	},
	"functiongemma": {
		{input: `Prefix. <start_function_call>call:get_weather{location:"Paris"}<end_function_call> done`},
	},
	"lfm3": {
		{think: thinkBool(true), input: "<think>Check.</think>\n\nAnswer. <tool_call><function=get_weather><parameter=location>\nParis\n</parameter></function></tool_call>\nDone"},
	},
}

func runChunked(t *testing.T, parserName string, cc chunkCase, chunks []string) (string, string, []api.ToolCall) {
	t.Helper()
	p := ParserForName(parserName)
	if p == nil {
		t.Fatalf("no parser named %q", parserName)
	}
	tools := cc.tools
	if tools == nil {
		tools = chunkInvarianceTools
	}
	p.Init(tools, cc.last, cc.think)

	var content, thinking strings.Builder
	var calls []api.ToolCall
	for i, c := range chunks {
		done := i == len(chunks)-1
		co, th, ca, err := p.Add(c, done)
		if err != nil {
			t.Fatalf("Add(%q, done=%v): %v", c, done, err)
		}
		content.WriteString(co)
		thinking.WriteString(th)
		calls = append(calls, ca...)
	}
	return content.String(), thinking.String(), calls
}

func callsEqual(a, b []api.ToolCall) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !toolCallEqual(a[i], b[i]) {
			return false
		}
	}
	return true
}

// TestChunkInvariance verifies that every parser delivers the same content,
// thinking, and tool calls no matter how the input stream is chunked.
func TestChunkInvariance(t *testing.T) {
	for parserName, cases := range chunkInvarianceCases {
		for _, cc := range cases {
			label := parserName + "/" + cc.input[:min(20, len(cc.input))]
			t.Run(label, func(t *testing.T) {
				wantContent, wantThinking, wantCalls := runChunked(t, parserName, cc, []string{cc.input})

				check := func(chunks []string, desc string) {
					t.Helper()
					gotContent, gotThinking, gotCalls := runChunked(t, parserName, cc, chunks)
					if gotContent != wantContent {
						t.Errorf("%s: content = %q, want %q", desc, gotContent, wantContent)
					}
					if gotThinking != wantThinking {
						t.Errorf("%s: thinking = %q, want %q", desc, gotThinking, wantThinking)
					}
					if !callsEqual(gotCalls, wantCalls) {
						t.Errorf("%s: calls = %+v, want %+v", desc, gotCalls, wantCalls)
					}
				}

				// every two-way split
				for i := 1; i < len(cc.input); i++ {
					check([]string{cc.input[:i], cc.input[i:]}, "split at "+strconv.Itoa(i))
				}

				// byte at a time
				chunks := make([]string, 0, len(cc.input))
				for i := 0; i < len(cc.input); i++ {
					chunks = append(chunks, cc.input[i:i+1])
				}
				check(chunks, "byte-wise")
			})
		}
	}
}

// TestToolCallsEmittedBeforeDone verifies that a completed tool call is
// delivered as soon as its closing tag arrives, without waiting for done.
func TestToolCallsEmittedBeforeDone(t *testing.T) {
	for parserName, cases := range chunkInvarianceCases {
		for _, cc := range cases {
			t.Run(parserName, func(t *testing.T) {
				_, _, wantCalls := runChunked(t, parserName, cc, []string{cc.input})
				if len(wantCalls) == 0 {
					t.Skip("case has no tool calls")
				}

				p := ParserForName(parserName)
				tools := cc.tools
				if tools == nil {
					tools = chunkInvarianceTools
				}
				p.Init(tools, cc.last, cc.think)

				// Feed the whole stream without done: the call must appear.
				_, _, gotCalls, err := p.Add(cc.input, false)
				if err != nil {
					t.Fatalf("Add: %v", err)
				}
				if !callsEqual(gotCalls, wantCalls) {
					t.Errorf("calls before done = %+v, want %+v", gotCalls, wantCalls)
				}
			})
		}
	}
}

// TestHeldBackContentIsBounded verifies that content and thinking stream
// promptly: after feeding a whole stream without done, whatever a parser
// still holds back must be ambiguous trailing input — whitespace, or a
// possible partial special token no longer than the parser's longest
// preserved token. It must not wait for done to deliver its output.
func TestHeldBackContentIsBounded(t *testing.T) {
	isWhitespace := func(s string) bool {
		return strings.TrimSpace(s) == ""
	}

	for parserName, cases := range chunkInvarianceCases {
		for _, cc := range cases {
			t.Run(parserName, func(t *testing.T) {
				p := ParserForName(parserName)
				tools := cc.tools
				if tools == nil {
					tools = chunkInvarianceTools
				}
				p.Init(tools, cc.last, cc.think)

				maxToken := 0
				for _, tok := range p.PreservedTokens() {
					maxToken = max(maxToken, len(tok))
				}

				wantContent, wantThinking, _ := runChunked(t, parserName, cc, []string{cc.input})

				var contentSb, thinkingSb strings.Builder
				content, thinking, _, err := p.Add(cc.input, false)
				if err != nil {
					t.Fatalf("Add: %v", err)
				}
				contentSb.WriteString(content)
				thinkingSb.WriteString(thinking)
				content, thinking, _, err = p.Add("", true)
				if err != nil {
					t.Fatalf("Add(done): %v", err)
				}
				contentSb.WriteString(content)
				thinkingSb.WriteString(thinking)

				if contentSb.String() != wantContent {
					t.Fatalf("content = %q, want %q", contentSb.String(), wantContent)
				}
				if thinkingSb.String() != wantThinking {
					t.Fatalf("thinking = %q, want %q", thinkingSb.String(), wantThinking)
				}

				// Whatever only appeared at done must be short and ambiguous.
				if held := content; !isWhitespace(held) && len(held) > maxToken {
					t.Errorf("content held back until done: %q (longest special token is %d bytes)", held, maxToken)
				}
				if held := thinking; !isWhitespace(held) && len(held) > maxToken {
					t.Errorf("thinking held back until done: %q (longest special token is %d bytes)", held, maxToken)
				}
			})
		}
	}
}
