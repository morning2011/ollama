package parsers

import (
	"context"
	"encoding/json"
	"log/slog"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/logutil"
)

// TODO: call the init function
const (
	CollectingThinkingContent qwenParserState = iota
	CollectingContent
	CollectingToolContent
	ThinkingDoneEatingWhitespace
	ToolCallDoneEatingWhitespace
)

const (
	thinkingCloseTag = "</think>"
)

type Qwen3VLParser struct {
	state              qwenParserState
	buffer             streamBuffer
	tools              []api.Tool
	callIndex          int
	hasThinkingSupport bool
	// scratch is reused across Add calls to avoid per-chunk event allocations.
	scratch []qwenEvent
}

func (p *Qwen3VLParser) HasToolSupport() bool {
	return true
}

func (p *Qwen3VLParser) HasThinkingSupport() bool {
	return p.hasThinkingSupport
}

func (p *Qwen3VLParser) ThinkingClose() []string {
	if p.state == CollectingThinkingContent {
		return []string{thinkingCloseTag}
	}
	return nil
}

func (p *Qwen3VLParser) PreservedTokens() []string {
	return []string{
		thinkingCloseTag,
		toolOpenTag,
		toolCloseTag,
	}
}

func (p *Qwen3VLParser) setInitialState(lastMessage *api.Message) {
	prefill := lastMessage != nil && lastMessage.Role == "assistant"
	if !p.HasThinkingSupport() {
		p.state = CollectingContent
		return
	}

	if prefill && lastMessage.Content != "" {
		p.state = CollectingContent
		return
	}

	p.state = CollectingThinkingContent
}

func (p *Qwen3VLParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.tools = tools
	p.callIndex = 0
	p.buffer.reset()
	p.scratch = p.scratch[:0]
	p.setInitialState(lastMessage)
	return tools
}

type qwenEventThinkingContent struct {
	content string
}

func (qwenEventThinkingContent) isQwenEvent() {}

func (p *Qwen3VLParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	p.buffer.write(s)
	events := p.parseEvents()

	var contentSb strings.Builder
	var thinkingSb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case qwenEventRawToolCall:
			toolCall, err := parseJSONToolCall(event, p.tools)
			if err != nil {
				slog.Warn("qwen tool call parsing failed", "error", err)
				return "", "", nil, err
			}
			calls = append(calls, toolCall)
		case qwenEventThinkingContent:
			thinkingSb.WriteString(event.content)
		case qwenEventContent:
			// TODO(drifkin): if the same turn contains interleaved content
			// events, we naively append them together here.
			contentSb.WriteString(event.content)
		}
	}

	for i := range calls {
		calls[i].Function.Index = p.callIndex
		p.callIndex++
	}

	return contentSb.String(), thinkingSb.String(), calls, nil
}

func (p *Qwen3VLParser) parseEvents() []qwenEvent {
	all := p.scratch[:0]

	keepLooping := true
	for keepLooping {
		var events []qwenEvent
		events, keepLooping = p.eat()
		if len(events) > 0 {
			all = append(all, events...)
		}
	}

	p.scratch = all

	if len(all) > 0 {
		slog.Log(context.TODO(), logutil.LevelTrace, "qwen events parsed", "events", all, "state", p.state, "buffer", string(p.buffer.pending()))
	}

	return all
}

func (p *Qwen3VLParser) eatLeadingWhitespaceAndTransitionTo(nextState qwenParserState) ([]qwenEvent, bool) {
	if p.buffer.len() == 0 {
		return nil, false
	}
	if p.buffer.trimLeftWhitespace(); p.buffer.len() == 0 {
		return nil, false
	}
	p.state = nextState
	return nil, true
}

// splitAtTag assumes tag is present and emits the bytes before it (trimmed
// per trimAfter), discarding the tag itself.
func (p *Qwen3VLParser) splitAtTag(tag string, trimAfter bool) (string, string) {
	idx := p.buffer.index(tag)
	before := p.buffer.flush(idx)
	p.buffer.discard(len(tag))
	if trimAfter {
		p.buffer.trimLeftWhitespace()
	}
	return strings.TrimRightFunc(before, unicode.IsSpace), string(p.buffer.pending())
}

func (p *Qwen3VLParser) eat() ([]qwenEvent, bool) {
	var events []qwenEvent

	switch p.state {
	case CollectingContent:
		if idx := p.buffer.index(toolOpenTag); idx != -1 {
			before, _ := p.splitAtTag(toolOpenTag, false)
			if len(before) > 0 {
				events = append(events, qwenEventContent{content: before})
			}
			p.state = CollectingToolContent
			return events, true
		}

		overlapLen := p.buffer.suffixOverlap(toolOpenTag)
		withhold := overlapLen
		if overlapLen == 0 {
			withhold = p.buffer.trailingWhitespace()
		} else {
			withhold = p.buffer.withholdBeforeSuffix(overlapLen)
		}
		if unambiguous := p.buffer.len() - withhold; unambiguous > 0 {
			events = append(events, qwenEventContent{content: p.buffer.flush(unambiguous)})
		}
		return events, false

	case CollectingToolContent:
		if idx := p.buffer.index(toolCloseTag); idx != -1 {
			before := p.buffer.flush(idx)
			if len(before) == 0 {
				slog.Warn("qwen tool call closing tag found but no content before it")
			}
			p.buffer.discard(len(toolCloseTag))
			events = append(events, qwenEventRawToolCall{raw: before})
			p.state = ToolCallDoneEatingWhitespace
			return events, true
		}
		return events, false

	case CollectingThinkingContent:
		closeIdx := p.buffer.index(thinkingCloseTag)
		toolIdx := p.buffer.index(toolOpenTag)

		// If a tool call starts before </think>, treat that as the end of thinking
		// for parsing purposes and continue in tool-call mode.
		if toolIdx != -1 && (closeIdx == -1 || toolIdx < closeIdx) {
			before, _ := p.splitAtTag(toolOpenTag, false)
			if len(before) > 0 {
				events = append(events, qwenEventThinkingContent{content: before})
			}
			p.state = CollectingToolContent
			return events, true
		}

		if closeIdx != -1 {
			thinking, _ := p.splitAtTag(thinkingCloseTag, true)
			if len(thinking) > 0 {
				events = append(events, qwenEventThinkingContent{content: thinking})
			}
			if p.buffer.len() == 0 {
				p.state = ThinkingDoneEatingWhitespace
			} else {
				p.state = CollectingContent
			}
			return events, true
		}

		overlapLen := max(p.buffer.suffixOverlap(thinkingCloseTag), p.buffer.suffixOverlap(toolOpenTag))
		withhold := overlapLen
		if overlapLen == 0 {
			withhold = p.buffer.trailingWhitespace()
		} else {
			withhold = p.buffer.withholdBeforeSuffix(overlapLen)
		}
		if unambiguous := p.buffer.len() - withhold; unambiguous > 0 {
			events = append(events, qwenEventThinkingContent{content: p.buffer.flush(unambiguous)})
		}
		return events, false

	case ThinkingDoneEatingWhitespace:
		return p.eatLeadingWhitespaceAndTransitionTo(CollectingContent)
	case ToolCallDoneEatingWhitespace:
		return p.eatLeadingWhitespaceAndTransitionTo(CollectingContent)
	default:
		panic("unreachable")
	}
}

func parseJSONToolCall(raw qwenEventRawToolCall, tools []api.Tool) (api.ToolCall, error) {
	var toolCallFunction api.ToolCallFunction
	if err := json.Unmarshal([]byte(raw.raw), &toolCallFunction); err != nil {
		return api.ToolCall{}, err
	}

	toolCall := api.ToolCall{}
	toolCall.Function = toolCallFunction

	return toolCall, nil
}
