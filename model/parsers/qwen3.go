package parsers

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/logutil"
)

type qwen3ParserState int

const (
	qwen3ParserStateLookingForThinkingOpen qwen3ParserState = iota
	qwen3ParserStateThinkingStartedEatingWhitespace
	qwen3ParserStateCollectingThinking
	qwen3ParserStateThinkingDoneEatingWhitespace
	qwen3ParserStateCollectingContent
	qwen3ParserStateToolStartedEatingWhitespace
	qwen3ParserStateCollectingToolContent
)

const (
	qwen3ThinkingOpenTag  = "<think>"
	qwen3ThinkingCloseTag = "</think>"
	qwen3ToolOpenTag      = "<tool_call>"
	qwen3ToolCloseTag     = "</tool_call>"
)

// Qwen3Parser parses Qwen3 output to extract thinking and tool calls.
// Qwen3 prompts end with <think> when thinking is enabled, so output begins
// with thinking content directly (without an opening tag).
type Qwen3Parser struct {
	state                  qwen3ParserState
	buffer                 streamBuffer
	tools                  []api.Tool
	callIndex              int
	hasThinkingSupport     bool
	defaultThinking        bool
	maybeThinkingOpenAtBOL bool
	// scratch is reused across Add calls to avoid per-chunk event allocations.
	scratch []qwen3Event
}

func (p *Qwen3Parser) HasToolSupport() bool {
	return true
}

func (p *Qwen3Parser) HasThinkingSupport() bool {
	return p.hasThinkingSupport
}

func (p *Qwen3Parser) ThinkingClose() []string {
	if p.state == qwen3ParserStateCollectingThinking {
		return []string{qwen3ThinkingCloseTag}
	}
	return nil
}

func (p *Qwen3Parser) PreservedTokens() []string {
	return []string{
		qwen3ThinkingOpenTag,
		qwen3ThinkingCloseTag,
		qwen3ToolOpenTag,
		qwen3ToolCloseTag,
	}
}

func (p *Qwen3Parser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.tools = tools
	p.buffer.reset()
	p.scratch = p.scratch[:0]
	p.callIndex = 0

	thinkingEnabled := thinkValue != nil && thinkValue.Bool()
	if thinkValue == nil {
		thinkingEnabled = p.defaultThinking
	}

	if p.hasThinkingSupport && thinkingEnabled {
		p.state = qwen3ParserStateCollectingThinking
		p.maybeThinkingOpenAtBOL = true
	} else {
		p.state = qwen3ParserStateCollectingContent
		p.maybeThinkingOpenAtBOL = false
	}
	return tools
}

type qwen3Event interface {
	isQwen3Event()
}

type qwen3EventContent struct {
	content string
}

func (qwen3EventContent) isQwen3Event() {}

type qwen3EventRawToolCall struct {
	raw string
}

func (qwen3EventRawToolCall) isQwen3Event() {}

type qwen3EventThinkingContent struct {
	content string
}

func (qwen3EventThinkingContent) isQwen3Event() {}

func (p *Qwen3Parser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	p.buffer.write(s)
	events := p.parseEvents()

	var contentSb strings.Builder
	var thinkingSb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case qwen3EventRawToolCall:
			toolCall, err := parseQwen3ToolCall(event, p.tools)
			if err != nil {
				slog.Warn("qwen3 tool call parsing failed", "error", err)
				return "", "", nil, err
			}
			toolCall.Function.Index = p.callIndex
			p.callIndex++
			calls = append(calls, toolCall)
		case qwen3EventThinkingContent:
			thinkingSb.WriteString(event.content)
		case qwen3EventContent:
			contentSb.WriteString(event.content)
		}
	}

	return contentSb.String(), thinkingSb.String(), calls, nil
}

func (p *Qwen3Parser) parseEvents() []qwen3Event {
	all := p.scratch[:0]

	keepLooping := true
	for keepLooping {
		var events []qwen3Event
		events, keepLooping = p.eat()
		if len(events) > 0 {
			all = append(all, events...)
		}
	}

	p.scratch = all

	if len(all) > 0 {
		slog.Log(context.TODO(), logutil.LevelTrace, "qwen3 events parsed", "events", all, "state", p.state, "buffer", string(p.buffer.pending()))
	}

	return all
}

// eatLeadingWhitespaceAndTransitionTo drops leading whitespace from the
// buffer and moves to nextState once non-whitespace is visible.
func (p *Qwen3Parser) eatLeadingWhitespaceAndTransitionTo(nextState qwen3ParserState) ([]qwen3Event, bool) {
	if p.buffer.len() == 0 {
		return nil, false
	}
	if p.buffer.trimLeftWhitespace(); p.buffer.len() == 0 {
		return nil, false
	}
	p.state = nextState
	return nil, true
}

// splitAtTag assumes tag is present in the buffer. It emits the (right-trimmed)
// bytes before the tag, discards the tag itself, and optionally trims leading
// whitespace of the remainder.
func (p *Qwen3Parser) splitAtTag(tag string, trimAfter bool) (string, string) {
	idx := p.buffer.index(tag)
	if idx < 0 {
		// unreachable in well-formed call sites; keep the old helper's shape.
		return strings.TrimRightFunc(p.buffer.flushAll(), unicode.IsSpace), ""
	}
	before := p.buffer.flush(idx)
	p.buffer.discard(len(tag))
	if trimAfter {
		p.buffer.trimLeftWhitespace()
	}
	return strings.TrimRightFunc(before, unicode.IsSpace), string(p.buffer.pending())
}

func (p *Qwen3Parser) eat() ([]qwen3Event, bool) {
	var events []qwen3Event

	switch p.state {
	case qwen3ParserStateLookingForThinkingOpen:
		p.buffer.trimLeftWhitespace()
		if p.buffer.len() == 0 {
			return events, false
		}
		if p.buffer.hasPrefix(qwen3ThinkingOpenTag) {
			p.buffer.discard(len(qwen3ThinkingOpenTag))
			p.buffer.trimLeftWhitespace()
			if p.buffer.len() == 0 {
				p.state = qwen3ParserStateThinkingStartedEatingWhitespace
			} else {
				p.state = qwen3ParserStateCollectingThinking
			}
			return events, true
		} else if p.buffer.isPrefixOf(qwen3ThinkingOpenTag) {
			return events, false
		}
		p.state = qwen3ParserStateCollectingContent
		return events, true

	case qwen3ParserStateThinkingStartedEatingWhitespace:
		return p.eatLeadingWhitespaceAndTransitionTo(qwen3ParserStateCollectingThinking)

	case qwen3ParserStateCollectingThinking:
		// Some qwen3 checkpoints emit an explicit opening <think> tag even
		// though the prompt already ended with <think>. Strip exactly one
		// leading opening tag if present.
		if p.maybeThinkingOpenAtBOL {
			leading := p.buffer.leadingNonWhitespace()
			trimmed := p.buffer.pending()[leading:]
			if bytes.HasPrefix(trimmed, []byte(qwen3ThinkingOpenTag)) {
				p.buffer.trimLeftWhitespace()
				p.buffer.discard(len(qwen3ThinkingOpenTag))
				p.buffer.trimLeftWhitespace()
				if p.buffer.len() == 0 {
					return events, false
				}
				p.maybeThinkingOpenAtBOL = false
				return events, true
			}
			if len(trimmed) <= len(qwen3ThinkingOpenTag) && bytes.Equal(trimmed, []byte(qwen3ThinkingOpenTag[:len(trimmed)])) {
				return events, false
			}
			p.maybeThinkingOpenAtBOL = false
		}

		closeIdx := p.buffer.index(qwen3ThinkingCloseTag)
		toolIdx := p.buffer.index(qwen3ToolOpenTag)

		// If a tool call starts before </think>, treat that as the end of thinking
		// for parsing purposes and continue in tool-call mode.
		if toolIdx != -1 && (closeIdx == -1 || toolIdx < closeIdx) {
			before, _ := p.splitAtTag(qwen3ToolOpenTag, true)
			if len(before) > 0 {
				events = append(events, qwen3EventThinkingContent{content: before})
			}
			if p.buffer.len() == 0 {
				p.state = qwen3ParserStateToolStartedEatingWhitespace
			} else {
				p.state = qwen3ParserStateCollectingToolContent
			}
			return events, true
		}

		if closeIdx != -1 {
			thinking, _ := p.splitAtTag(qwen3ThinkingCloseTag, true)
			if len(thinking) > 0 {
				events = append(events, qwen3EventThinkingContent{content: thinking})
			}
			if p.buffer.len() == 0 {
				p.state = qwen3ParserStateThinkingDoneEatingWhitespace
			} else {
				p.state = qwen3ParserStateCollectingContent
			}
			return events, true
		}

		// No complete tag: withhold a suffix that could still become one
		// (partial tag plus any whitespace separating it from the content).
		overlapLen := max(p.buffer.suffixOverlap(qwen3ThinkingCloseTag), p.buffer.suffixOverlap(qwen3ToolOpenTag))
		withhold := overlapLen
		if overlapLen == 0 {
			withhold = p.buffer.trailingWhitespace()
		} else {
			withhold = p.buffer.withholdBeforeSuffix(overlapLen)
		}
		if unambiguous := p.buffer.len() - withhold; unambiguous > 0 {
			events = append(events, qwen3EventThinkingContent{content: p.buffer.flush(unambiguous)})
		}
		return events, false

	case qwen3ParserStateThinkingDoneEatingWhitespace:
		return p.eatLeadingWhitespaceAndTransitionTo(qwen3ParserStateCollectingContent)

	case qwen3ParserStateCollectingContent:
		if idx := p.buffer.index(qwen3ToolOpenTag); idx != -1 {
			before, _ := p.splitAtTag(qwen3ToolOpenTag, true)
			if len(before) > 0 {
				events = append(events, qwen3EventContent{content: before})
			}
			if p.buffer.len() == 0 {
				p.state = qwen3ParserStateToolStartedEatingWhitespace
			} else {
				p.state = qwen3ParserStateCollectingToolContent
			}
			return events, true
		}

		overlapLen := p.buffer.suffixOverlap(qwen3ToolOpenTag)
		withhold := overlapLen
		if overlapLen == 0 {
			withhold = p.buffer.trailingWhitespace()
		} else {
			withhold = p.buffer.withholdBeforeSuffix(overlapLen)
		}
		if unambiguous := p.buffer.len() - withhold; unambiguous > 0 {
			events = append(events, qwen3EventContent{content: p.buffer.flush(unambiguous)})
		}
		return events, false

	case qwen3ParserStateToolStartedEatingWhitespace:
		return p.eatLeadingWhitespaceAndTransitionTo(qwen3ParserStateCollectingToolContent)

	case qwen3ParserStateCollectingToolContent:
		if idx := p.buffer.index(qwen3ToolCloseTag); idx != -1 {
			toolContent := p.buffer.flush(idx)
			p.buffer.discard(len(qwen3ToolCloseTag))
			if len(toolContent) == 0 {
				slog.Warn("qwen3 tool call closing tag found but no content before it")
			}
			events = append(events, qwen3EventRawToolCall{raw: toolContent})
			p.state = qwen3ParserStateCollectingContent
			return events, true
		}
		return events, false

	default:
		panic("unreachable")
	}
}

func parseQwen3ToolCall(raw qwen3EventRawToolCall, tools []api.Tool) (api.ToolCall, error) {
	var parsed struct {
		Name      string                        `json:"name"`
		Arguments api.ToolCallFunctionArguments `json:"arguments"`
	}

	if err := json.Unmarshal([]byte(raw.raw), &parsed); err != nil {
		return api.ToolCall{}, fmt.Errorf("failed to parse JSON: %w", err)
	}

	if parsed.Name == "" {
		return api.ToolCall{}, fmt.Errorf("empty function name")
	}

	_ = tools // qwen3 uses direct JSON args and does not require schema coercion here.

	toolCall := api.ToolCall{
		Function: api.ToolCallFunction{
			Name:      parsed.Name,
			Arguments: parsed.Arguments,
		},
	}

	return toolCall, nil
}
