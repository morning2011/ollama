package parsers

import (
	"bytes"
	"context"
	"log/slog"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/logutil"
)

type qwen35ParserState int

const (
	qwen35ParserStateCollectingThinking qwen35ParserState = iota
	qwen35ParserStateThinkingDoneEatingWhitespace
	qwen35ParserStateCollectingContent
)

const (
	qwen35ThinkingOpenTag  = "<think>"
	qwen35ThinkingCloseTag = "</think>"
	qwen35ToolCallOpenTag  = "<tool_call>"
)

// Qwen35Parser handles qwen3.5 reasoning extraction and delegates post-thinking
// content (including XML tool calls) to Qwen3CoderParser.
type Qwen35Parser struct {
	toolParser Qwen3CoderParser

	state  qwen35ParserState
	buffer streamBuffer
	// Some checkpoints may emit an explicit leading <think> even when the
	// prompt already opened thinking. Strip at most one such tag.
	allowLeadingThinkOpenTag bool
	trimLeadingThinkingSpace bool
	// closedThinkPrefill continues every final assistant turn as content: its
	// renderer closes the think block even when the turn has no content.
	closedThinkPrefill bool
	// scratch is reused across Add calls to avoid per-chunk event allocations.
	scratch []qwen35Event
}

func (p *Qwen35Parser) HasToolSupport() bool {
	return true
}

func (p *Qwen35Parser) HasThinkingSupport() bool {
	return true
}

func (p *Qwen35Parser) ThinkingClose() []string {
	if p.state == qwen35ParserStateCollectingThinking {
		return []string{qwen35ThinkingCloseTag}
	}
	return nil
}

func (p *Qwen35Parser) PreservedTokens() []string {
	return []string{
		qwen35ThinkingOpenTag,
		qwen35ThinkingCloseTag,
		toolOpenTag,
		toolCloseTag,
	}
}

func (p *Qwen35Parser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.buffer.reset()
	p.scratch = p.scratch[:0]
	p.toolParser = Qwen3CoderParser{}
	p.toolParser.Init(tools, nil, nil)

	thinkingEnabled := thinkValue != nil && thinkValue.Bool()
	if thinkValue == nil {
		thinkingEnabled = true
	}

	assistantPrefill := lastMessage != nil && lastMessage.Role == "assistant" && (lastMessage.Content != "" || p.closedThinkPrefill)
	if thinkingEnabled && !assistantPrefill {
		p.state = qwen35ParserStateCollectingThinking
		p.allowLeadingThinkOpenTag = true
		p.trimLeadingThinkingSpace = false
	} else {
		p.state = qwen35ParserStateCollectingContent
		p.allowLeadingThinkOpenTag = false
		p.trimLeadingThinkingSpace = false
	}

	return tools
}

type qwen35Event interface {
	isQwen35Event()
}

type qwen35EventContent struct {
	content string
}

func (qwen35EventContent) isQwen35Event() {}

type qwen35EventThinkingContent struct {
	content string
}

func (qwen35EventThinkingContent) isQwen35Event() {}

func (p *Qwen35Parser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	p.buffer.write(s)
	events := p.parseEvents()

	var contentSb strings.Builder
	var thinkingSb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case qwen35EventContent:
			parsedContent, _, parsedCalls, err := p.toolParser.Add(event.content, done)
			if err != nil {
				slog.Warn("qwen3.5 tool call parsing failed", "error", err)
				return "", "", nil, err
			}
			contentSb.WriteString(parsedContent)
			calls = append(calls, parsedCalls...)
		case qwen35EventThinkingContent:
			thinkingSb.WriteString(event.content)
		}
	}

	return contentSb.String(), thinkingSb.String(), calls, nil
}

func (p *Qwen35Parser) parseEvents() []qwen35Event {
	all := p.scratch[:0]

	keepLooping := true
	for keepLooping {
		var events []qwen35Event
		events, keepLooping = p.eat()
		if len(events) > 0 {
			all = append(all, events...)
		}
	}

	p.scratch = all

	if len(all) > 0 {
		slog.Log(context.TODO(), logutil.LevelTrace, "qwen3.5 events parsed", "events", all, "state", p.state, "buffer", string(p.buffer.pending()))
	}

	return all
}

func (p *Qwen35Parser) splitAtTag(tag string, trimAfter bool) (string, string) {
	idx := p.buffer.index(tag)
	if idx < 0 {
		return strings.TrimRightFunc(p.buffer.flushAll(), unicode.IsSpace), ""
	}
	before := p.buffer.flush(idx)
	p.buffer.discard(len(tag))
	if trimAfter {
		p.buffer.trimLeftWhitespace()
	}
	return strings.TrimRightFunc(before, unicode.IsSpace), string(p.buffer.pending())
}

func (p *Qwen35Parser) eatLeadingWhitespaceAndTransitionTo(nextState qwen35ParserState) ([]qwen35Event, bool) {
	if p.buffer.len() == 0 {
		return nil, false
	}
	if p.buffer.trimLeftWhitespace(); p.buffer.len() == 0 {
		return nil, false
	}
	p.state = nextState
	return nil, true
}

// maybeConsumeLeadingThinkOpenTag handles a single optional leading <think> tag.
// Returns (handled, shouldContinueParsingNow).
func (p *Qwen35Parser) maybeConsumeLeadingThinkOpenTag() (bool, bool) {
	if !p.allowLeadingThinkOpenTag {
		return false, false
	}

	leading := p.buffer.leadingNonWhitespace()
	trimmed := p.buffer.pending()[leading:]
	if bytes.HasPrefix(trimmed, []byte(qwen35ThinkingOpenTag)) {
		p.buffer.trimLeftWhitespace()
		p.buffer.discard(len(qwen35ThinkingOpenTag))
		p.buffer.trimLeftWhitespace()
		p.allowLeadingThinkOpenTag = false
		p.trimLeadingThinkingSpace = p.buffer.len() == 0
		if p.buffer.len() == 0 {
			return true, false
		}
		return true, true
	}

	if len(trimmed) <= len(qwen35ThinkingOpenTag) && bytes.Equal(trimmed, []byte(qwen35ThinkingOpenTag[:len(trimmed)])) {
		return true, false
	}

	p.allowLeadingThinkOpenTag = false
	return false, false
}

func (p *Qwen35Parser) eat() ([]qwen35Event, bool) {
	var events []qwen35Event

	switch p.state {
	case qwen35ParserStateCollectingThinking:
		if handled, continueNow := p.maybeConsumeLeadingThinkOpenTag(); handled {
			return events, continueNow
		}
		if p.trimLeadingThinkingSpace {
			p.buffer.trimLeftWhitespace()
			if p.buffer.len() == 0 {
				return events, false
			}
			p.trimLeadingThinkingSpace = false
		}

		closeIdx := p.buffer.index(qwen35ThinkingCloseTag)

		if closeIdx != -1 {
			thinking, _ := p.splitAtTag(qwen35ThinkingCloseTag, true)
			if len(thinking) > 0 {
				events = append(events, qwen35EventThinkingContent{content: thinking})
			}
			if p.buffer.len() == 0 {
				p.state = qwen35ParserStateThinkingDoneEatingWhitespace
			} else {
				p.state = qwen35ParserStateCollectingContent
			}
			return events, true
		}

		overlapLen := max(p.buffer.suffixOverlap(qwen35ThinkingCloseTag), p.buffer.suffixOverlap(qwen35ToolCallOpenTag))
		if overlapLen > 0 {
			withhold := p.buffer.withholdBeforeSuffix(overlapLen)
			if unambiguous := p.buffer.len() - withhold; unambiguous > 0 {
				events = append(events, qwen35EventThinkingContent{content: p.buffer.flush(unambiguous)})
			}
			return events, false
		}

		// qwen3.5:9b model forgets sometimes to use </think> tag before the <tool_call> block starts
		// this condition ends the Think block and continues with the <tool_call> when the tag
		// is found. Only reachable when the tag is fully present (a partial suffix
		// was handled above), matching the original branch order.
		if toolIdx := p.buffer.index(qwen35ToolCallOpenTag); toolIdx != -1 {
			thinking, tooling := p.splitAtTag(qwen35ToolCallOpenTag, true)
			// Rebuild as: thinking + </think><tool_call> + remainder, so a later
			// pass closes thinking and routes the tool block to the content parser.
			p.buffer.reset()
			p.buffer.write(thinking + qwen35ThinkingCloseTag + qwen35ToolCallOpenTag + tooling)
			return events, true
		}

		withhold := p.buffer.trailingWhitespace()
		if unambiguous := p.buffer.len() - withhold; unambiguous > 0 {
			events = append(events, qwen35EventThinkingContent{content: p.buffer.flush(unambiguous)})
		}
		return events, false

	case qwen35ParserStateThinkingDoneEatingWhitespace:
		return p.eatLeadingWhitespaceAndTransitionTo(qwen35ParserStateCollectingContent)

	case qwen35ParserStateCollectingContent:
		if p.buffer.len() == 0 {
			return events, false
		}

		content := p.buffer.flushAll()
		if len(content) > 0 {
			events = append(events, qwen35EventContent{content: content})
		}
		return events, false

	default:
		slog.Warn("qwen3.5 parser entered unknown state; resetting to content mode", "state", p.state)
		p.state = qwen35ParserStateCollectingContent
		return events, false
	}
}
