package parsers

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

type endMatrixCase struct {
	parser  string
	think   *api.ThinkValue
	tools   []api.Tool
	payload string
	// wantRaw lists protocol markers that must not leak into answer content.
	wantRaw map[string]bool
}

func endMatrixCases() []endMatrixCase {
	thinkOn := &api.ThinkValue{Value: true}
	thinkOff := &api.ThinkValue{Value: false}
	weather := api.Tool{Type: "function", Function: api.ToolFunction{Name: "get_weather"}}
	tools := []api.Tool{weather}
	xmlCall := "<tool_call>\n<function=get_weather>\n<parameter=location>\nSF\n</parameter>\n</function>\n</tool_call>"
	jsonCall := `<tool_call>{"name":"get_weather","arguments":{"location":"SF"}}</tool_call>`
	noMarkers := map[string]bool{"</think>": true, "<tool_call>": true, "</tool_call>": true, "<|tool_call>": true, "<tool_call|>": true}
	return []endMatrixCase{
		{parser: "passthrough", payload: "Answer!"},
		{parser: "qwen3", think: thinkOff, payload: "Answer!" + jsonCall, wantRaw: noMarkers},
		{parser: "qwen3", think: thinkOff, tools: tools, payload: "Answer!" + jsonCall, wantRaw: noMarkers},
		{parser: "qwen3-thinking", think: thinkOn, payload: "Reason</think>Answer!" + jsonCall, wantRaw: noMarkers},
		{parser: "qwen3.5", think: thinkOn, tools: tools, payload: "Reason</think>\nAnswer!\n" + xmlCall, wantRaw: noMarkers},
		{parser: "qwen4", think: thinkOn, tools: tools, payload: "Reason</think>\nAnswer!\n" + xmlCall, wantRaw: noMarkers},
		{parser: "ornith", think: thinkOn, tools: tools, payload: "Reason</think>\nAnswer!\n" + xmlCall, wantRaw: noMarkers},
		{parser: "qwen3-coder", tools: tools, payload: "Answer!\n" + xmlCall, wantRaw: noMarkers},
		{parser: "qwen3-vl-instruct", tools: tools, payload: "Answer!" + jsonCall, wantRaw: noMarkers},
		{parser: "qwen3-vl-thinking", think: thinkOn, tools: tools, payload: "Reason</think>Answer!" + jsonCall, wantRaw: noMarkers},
		{parser: "ministral", tools: tools, payload: "[THINK]Reason[/THINK]Answer![TOOL_CALLS]get_weather[ARGS]{\"location\":\"SF\"}"},
		{parser: "harmony", tools: tools, payload: "<|start|>assistant<|channel|>analysis<|message|>Reason<|end|><|start|>assistant<|channel|>final<|message|>Answer!<|end|><|start|>assistant to=get_weather<|channel|>commentary<|message|>{\"location\":\"SF\"}<|end|>"},
		{parser: "cogito", think: thinkOn, payload: "Reason</think>Answer!"},
		{parser: "cogito", think: thinkOn, tools: tools, payload: "Answer!<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"location\":\"SF\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"},
		{parser: "deepseek3", think: thinkOn, payload: "Reason</think>Answer!"},
		{parser: "deepseek3", think: thinkOn, tools: tools, payload: "Answer!<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"location\":\"SF\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>"},
		{parser: "olmo3", tools: tools, payload: "Answer!<function_calls>get_weather(location=\"SF\")</function_calls>"},
		{parser: "olmo3-think", think: thinkOn, payload: "Reason</think>Answer!"},
		{parser: "nemotron-3-nano", think: thinkOn, tools: tools, payload: "Reason</think>Answer!\n" + xmlCall},
		{parser: "functiongemma", tools: tools, payload: "Answer!<start_function_call>call:get_weather{location:\"SF\"}<end_function_call>"},
		{parser: "glm-4.7", think: thinkOn, tools: tools, payload: "Reason</think>Answer!<tool_call>get_weather\n<arg_key>location</arg_key>\n<arg_value>SF</arg_value>\n</tool_call>"},
		{parser: "flint", think: thinkOn, tools: tools, payload: "Reason</think>Answer!<tool_call>get_weather\n<arg_key>location</arg_key>\n<arg_value>SF</arg_value>\n</tool_call>"},
		{parser: "gemma4", think: thinkOn, tools: tools, payload: "<|channel>thought\nReason<channel|>Answer!<|tool_call>call:get_weather{location:<|\"|>SF<|\"|>}<tool_call|>"},
		{parser: "gemma4-no-thinking", think: thinkOff, tools: tools, payload: "Answer!<|tool_call>call:get_weather{location:<|\"|>SF<|\"|>}<tool_call|>"},
		{parser: "glm-ocr", tools: tools, payload: "Answer!"},
		{parser: "lfm2", think: thinkOff, tools: tools, payload: "Answer!<|tool_call_start|>[get_weather(location='SF')]<|tool_call_end|>"},
		{parser: "lfm2-thinking", think: thinkOn, tools: tools, payload: "<think>Reason</think>Answer!<|tool_call_start|>[get_weather(location='SF')]<|tool_call_end|>"},
		{parser: "lfm3", think: thinkOn, tools: tools, payload: "Reason</think>\nAnswer!\n" + xmlCall},
		{parser: "lfm3-omni", tools: tools, payload: "Answer!\n" + xmlCall},
		{parser: "lfm3-audio", think: thinkOn, tools: tools, payload: "Reason</think>Answer!\n" + xmlCall},
		{parser: "laguna", think: thinkOn, tools: tools, payload: "Reason</think>\nAnswer!\n<tool_call>get_weather\n<arg_key>location</arg_key>\n<arg_value>SF</arg_value>\n</tool_call>"},
		{parser: "poolside-v1", think: thinkOn, tools: tools, payload: "Answer!\n<tool_call>get_weather\n<arg_key>location</arg_key>\n<arg_value>SF</arg_value>\n</tool_call>"},
		{parser: "cohere", tools: tools, payload: "Reason<|END_THINKING|><|START_TEXT|>Answer!<|END_TEXT|><|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \"parameters\": {\"location\": \"SF\"}}]<|END_ACTION|>"},
		{parser: "glimmer", tools: []api.Tool{glimmerTestTool("get_weather", map[string]api.ToolProperty{"location": {Type: api.PropertyType{"string"}}})}, payload: " to=user<|message|>Answer!<|eot|> to=get_weather<|message|>" + glimmerTestATEM("get_weather", "<atem:parameter name=\"location\">SF</atem:parameter>\n") + "<|eot|>"},
		{parser: "ripple", tools: tools, payload: "<think>\nReason\n</think>\nAnswer!" + jsonCall},
		{parser: "inkling2", tools: tools, payload: inklingModel + inklingThought + "Reason" + inklingEnd + inklingModel + "get_weather" + inklingTool + `{"name":"get_weather","args":{"location":"SF"}}` + inklingEnd + inklingModel + inklingText + "Answer!" + inklingEnd + inklingEndSample},

		// Tail of the answer, including trailing whitespace, must survive
		// regardless of where the end-of-stream marker lands.
		{parser: "qwen3", think: thinkOff, payload: "Answer! \n"},
		{parser: "lfm2", think: thinkOff, payload: "Answer! \n"},
		{parser: "ministral", payload: "Answer! \n"},
		{parser: "glm-4.7", think: thinkOff, payload: "Answer! \n"},
		{parser: "cohere", think: thinkOff, payload: "<|START_TEXT|>Answer! \n"},
		{parser: "gemma4", think: thinkOff, payload: "Answer! \n"},
		{parser: "olmo3", payload: "Answer! \n"},
		{parser: "nemotron-3-nano", think: thinkOff, payload: "Answer! \n"},
		{parser: "qwen3-vl-instruct", payload: "Answer! \n"},
		{parser: "deepseek3", think: thinkOff, payload: "Answer! \n"},
		{parser: "cogito", think: thinkOff, payload: "Answer! \n"},
		{parser: "qwen3-coder", payload: "Answer! \n"},
		{parser: "laguna", think: thinkOff, payload: "Answer! \n"},
		{parser: "glimmer", payload: " to=user<|message|>Answer! \n"},
		{parser: "harmony", payload: "<|start|>assistant<|channel|>final<|message|>Answer! \n"},
		{parser: "inkling2", think: thinkOff, payload: "Answer! \n"},

		// A thinking trace cut off by the end of the stream keeps its tail too.
		{parser: "qwen3-thinking", think: thinkOn, payload: "Reasoning! \n"},
		{parser: "qwen3.5", think: thinkOn, payload: "Reasoning! \n"},
		{parser: "lfm2-thinking", think: thinkOn, payload: "<think>Reasoning! \n"},
		{parser: "glm-4.7", think: thinkOn, payload: "Reasoning! \n"},
		{parser: "cohere", payload: "Reasoning! \n"},
		{parser: "gemma4", think: thinkOn, payload: "<|channel>thought\nReasoning! \n"},
		{parser: "nemotron-3-nano", think: thinkOn, payload: "Reasoning! \n"},
		{parser: "deepseek3", think: thinkOn, payload: "Reasoning! \n"},
		{parser: "cogito", think: thinkOn, payload: "Reasoning! \n"},

		// Parser-specific streams that decide thinking per turn.
		{parser: "lfm3-audio", tools: tools, payload: "Answer!\n" + xmlCall},
		{parser: "glimmer", payload: " to=self<|message|>Reason<|eom|> to=user<|message|>Answer!<|eot|>"},
		{parser: "harmony", tools: tools, payload: "<|start|>assistant<|channel|>analysis<|message|>Reason<|end|><|start|>assistant<|channel|>commentary to=get_weather<|message|>{\"location\":\"SF\"}<|end|>"},
	}
}

type endMatrixOutput struct {
	content  string
	thinking string
	calls    string
}

func runEndMatrix(t *testing.T, tc endMatrixCase, chunks []string, doneLast bool) endMatrixOutput {
	t.Helper()
	p := ParserForName(tc.parser)
	if tc.parser == "passthrough" {
		// Other tests in this package register a mock under this name.
		p = &PassthroughParser{}
	}
	if p == nil {
		t.Fatalf("no parser %q", tc.parser)
	}
	p.Init(tc.tools, nil, tc.think)
	var out endMatrixOutput
	var calls []api.ToolCall
	for i, chunk := range chunks {
		done := doneLast && i == len(chunks)-1
		c, th, cl, err := p.Add(chunk, done)
		if err != nil {
			t.Fatalf("%s: Add chunk %d: %v", tc.parser, i, err)
		}
		out.content += c
		out.thinking += th
		calls = append(calls, cl...)
	}
	out.calls = canonicalCalls(t, calls)
	return out
}

func canonicalCalls(t *testing.T, calls []api.ToolCall) string {
	t.Helper()
	var b strings.Builder
	for _, call := range calls {
		args, err := json.Marshal(call.Function.Arguments)
		if err != nil {
			t.Fatalf("marshal args: %v", err)
		}
		fmt.Fprintf(&b, "%d:%s:%s;", call.Function.Index, call.Function.Name, args)
	}
	return b.String()
}

// markerSpans returns byte ranges of protocol markers in payload so the test
// can avoid splitting inside a token that a tokenizer emits atomically.
// markerSpans returns the byte ranges of protocol markers in payload. Splits
// landing inside one are skipped because a tokenizer emits such a marker
// atomically.
func markerSpans(payload string) [][2]int {
	markers := []string{
		// Shared XML tool call and think tags.
		"<think>", "</think>", "<tool_call>", "</tool_call>",
		"<function=", "</function>", "<parameter=", "</parameter>",
		"<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>",
		"<function_calls>", "</function_calls>",
		// Gemma.
		"<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", `<|"|>`,
		"<start_function_call>", "<end_function_call>",
		// Harmony.
		"<|start|>", "<|end|>", "<|channel|>", "<|message|>", "<|eot|>", "<|eom|>",
		// LFM.
		"<|tool_call_start|>", "<|tool_call_end|>",
		// Cogito / DeepSeek.
		"<\uff5ctool\u2581calls\u2581begin\uff5c>", "<\uff5ctool\u2581calls\u2581end\uff5c>",
		"<\uff5ctool\u2581call\u2581begin\uff5c>", "<\uff5ctool\u2581call\u2581end\uff5c>",
		"<\uff5ctool\u2581sep\uff5c>",
		// Cohere and Ministral.
		"<|END_THINKING|>", "<|START_TEXT|>", "<|END_TEXT|>", "<|START_ACTION|>", "<|END_ACTION|>",
		"[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]",
		// Glimmer.
		" to=user", " to=self", " to=get_weather", "<atem:function_calls>", "<atem:invoke>",
		"<atem:parameter name=\"location\">", "</atem:parameter>", "</atem:function_calls>", "</atem:invoke>",
		// Inkling.
		inklingModel, inklingText, inklingThought, inklingTool, inklingEnd, inklingEndSample,
	}
	var spans [][2]int
	for _, marker := range markers {
		for i := 0; i+len(marker) <= len(payload); i++ {
			if payload[i:i+len(marker)] == marker {
				spans = append(spans, [2]int{i, i + len(marker)})
			}
		}
	}
	return spans
}

func TestParserEndStreamMatrix(t *testing.T) {
	for _, tc := range endMatrixCases() {
		tc := tc
		t.Run(tc.parser, func(t *testing.T) {
			ref := runEndMatrix(t, tc, []string{tc.payload}, true)
			if tc.wantRaw != nil {
				for marker := range tc.wantRaw {
					if strings.Contains(ref.content, marker) {
						t.Errorf("content leaked marker %q: %q", marker, ref.content)
					}
				}
			}

			sep := runEndMatrix(t, tc, []string{tc.payload, ""}, true)
			if !reflect.DeepEqual(ref, sep) {
				t.Errorf("separate done differs:\n ref=%+v\n sep=%+v", ref, sep)
			}

			// The tail of the answer must survive the end of the stream, not
			// just be equal between the two done placements.
			tail := ""
			for _, candidate := range []string{"Answer!", "Reasoning!"} {
				if strings.Contains(tc.payload, candidate) {
					tail = candidate
				}
			}

			// Token-aligned chunking must match the single-chunk result.
			spans := markerSpans(tc.payload)
			for split := 0; split <= len(tc.payload); split++ {
				insideMarker := false
				for _, span := range spans {
					if split > span[0] && split < span[1] {
						insideMarker = true
						break
					}
				}
				if insideMarker {
					continue
				}
				chunks := []string{tc.payload[:split], tc.payload[split:]}
				got := runEndMatrix(t, tc, chunks, true)
				if !reflect.DeepEqual(ref, got) {
					t.Fatalf("split %d: token-aligned chunking differs:\n ref=%+v\n got=%+v", split, ref, got)
				}
			}

			// Any content chunking must give the same result whether the final
			// chunk carries done or an extra empty chunk does.
			for split := 0; split <= len(tc.payload); split++ {
				chunks := []string{tc.payload[:split], tc.payload[split:]}
				same := runEndMatrix(t, tc, chunks, true)
				after := runEndMatrix(t, tc, append(chunks, ""), true)
				if !reflect.DeepEqual(same, after) {
					t.Fatalf("split %d: done placement differs:\n same=%+v\n after=%+v", split, same, after)
				}
				if tail != "" && !strings.Contains(same.content+same.thinking, tail) {
					t.Fatalf("split %d: answer tail %q lost: %+v", split, tail, same)
				}
			}
		})
	}
}

// TestParserEndStreamMatrixThinkingModes checks every model/parser
// configuration in all three thinking modes. The end-of-stream marker must
// land identically whether it shares the final content chunk or arrives in a
// chunk of its own.
func TestParserEndStreamMatrixThinkingModes(t *testing.T) {
	thinkModes := []struct {
		name  string
		value *api.ThinkValue
	}{
		{"default", nil},
		{"on", &api.ThinkValue{Value: true}},
		{"off", &api.ThinkValue{Value: false}},
	}
	for _, tc := range endMatrixCases() {
		for _, mode := range thinkModes {
			modeCase := tc
			modeCase.think = mode.value
			modeCase.wantRaw = nil
			name := tc.parser + "/" + mode.name
			t.Run(name, func(t *testing.T) {
				spans := markerSpans(modeCase.payload)
				for split := 0; split <= len(modeCase.payload); split++ {
					inside := false
					for _, span := range spans {
						if split > span[0] && split < span[1] {
							inside = true
							break
						}
					}
					if inside {
						continue
					}
					chunks := []string{modeCase.payload[:split], modeCase.payload[split:]}
					same := runEndMatrix(t, modeCase, chunks, true)
					after := runEndMatrix(t, modeCase, append(chunks, ""), true)
					if !reflect.DeepEqual(same, after) {
						t.Fatalf("split %d: done placement differs:\n same=%+v\n after=%+v", split, same, after)
					}
				}
			})
		}
	}
}
