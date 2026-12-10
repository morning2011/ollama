package tools

import (
	"bytes"
	"encoding/json"
	"fmt"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/orderedmap"
)

// frameScan is the persistent, byte-at-a-time framing state for the
// ToolCalling phase. It is a deterministic state machine: feeding the same
// byte sequence in one Add or in many small Adds drives it through the same
// transitions, so chunk boundaries can never change the parsed result. Each
// input byte is scanned at most once, which keeps large arguments that
// arrive in tiny chunks linear in the output size.
type frameScan struct {
	// pos is the next unread index in Parser.buffer.
	pos int

	// Brace framing for the current outermost { ... } object.
	depth      int
	inString   bool
	escaped    bool
	frameStart int // index of the opening brace of the current frame; -1 when outside a frame

	// Balance of the tag's own square brackets for the tag "[" path.
	// Braces are tracked by depth above (the tag "{" opener is the first
	// brace frame).
	tagDepth int
}

// Frame classification modes returned by findOrderedArgs.
const (
	argsNotFound = iota
	argsFound
	argsNameOnly
)

// drain scans all bytes currently in p.buffer and extracts every tool call
// whose JSON frame is complete. It returns the calls emitted so far and any
// content that must be streamed to the user immediately.
//
// Unlike the previous implementation, drain never rescans the growing
// pending region from the start on every chunk: the frameScan cursor only
// advances, and a completed JSON frame is decoded exactly once.
func (p *Parser) drain() ([]api.ToolCall, string) {
	var calls []api.ToolCall
	var content string

	sc := &p.scan
	if sc.pos == 0 {
		// Zero-value frameScan uses 0 as the initial frame start, which is
		// also a valid index; mark "no open frame" explicitly.
		sc.frameStart = -1
	}

	for sc.pos < len(p.buffer) {
		i := sc.pos
		c := p.buffer[i]
		sc.pos++

		// JSON string/escape tracking. An escaped byte (including an escaped
		// quote) never toggles the string state.
		if sc.escaped {
			sc.escaped = false
			continue
		}
		if c == '\\' {
			sc.escaped = true
			continue
		}
		if c == '"' {
			sc.inString = !sc.inString
			continue
		}
		if sc.inString {
			continue
		}

		// Track the enclosing [ ... ] list for the bare "[" tag. Brackets
		// inside JSON strings were skipped above; balanced JSON arrays inside
		// a call frame cancel out, so the outer list close is the transition
		// from tagDepth 1 to 0.
		if p.tag == "[" {
			switch c {
			case '[':
				sc.tagDepth++
			case ']':
				sc.tagDepth--
				if sc.tagDepth == 0 && p.n == 0 {
					// A complete list that never produced a tool call is
					// ordinary content. Flush the whole accumulated region
					// and stop parsing, matching the one-shot behavior.
					content = string(p.buffer)
					p.buffer = nil
					p.state = toolsState_Done
					return calls, content
				}
			}
		}

		switch c {
		case '{':
			if sc.depth == 0 {
				sc.frameStart = i
			}
			sc.depth++
		case '}':
			sc.depth--
			if sc.depth < 0 {
				// Stray closing brace outside any frame; resynchronize.
				sc.depth = 0
				sc.frameStart = -1
				continue
			}
			if sc.depth != 0 || sc.frameStart < 0 {
				continue
			}

			frameEnd := i + 1
			frame := p.buffer[sc.frameStart:frameEnd]
			context := p.buffer[p.lastFrameEnd:sc.frameStart]
			sc.frameStart = -1

			call, giveUp := p.classifyFrame(frame, context)
			if giveUp {
				// For the bare "{" tag, the first complete JSON object that
				// is not a tool call decides the stream: relay the remaining
				// region as content and stop. Using lastFrameEnd (rather than
				// the start of this frame) preserves any separator text and
				// avoids re-emitting an already consumed call.
				content = string(p.buffer[p.lastFrameEnd:])
				p.buffer = nil
				p.state = toolsState_Done
				return calls, content
			}
			if call != nil {
				calls = append(calls, *call)
			}
			p.lastFrameEnd = frameEnd
		}
	}

	return calls, content
}

// classifyFrame interprets one complete, balanced JSON object frame and
// returns the tool call it represents. The second return value is true when
// the bare "{" path should give up parsing and relay the remainder as
// content (the frame is a complete JSON object that is not a tool call).
//
// context is the text between the previous frame and this one; it carries the
// tool name for formats such as DeepSeek where the name is plain text before
// a bare arguments JSON object.
func (p *Parser) classifyFrame(frame, context []byte) (*api.ToolCall, bool) {
	tree, err := decodeOrderedJSON(frame)
	if err != nil {
		// Balanced but not valid JSON (e.g. unquoted keys). The one-shot
		// parser skipped such objects and its bracket check flushed the
		// stream as content for the bare "{" tag.
		return nil, p.tag == "{"
	}

	obj, ok := tree.(*orderedmap.Map[string, any])
	if !ok {
		return nil, p.tag == "{"
	}

	// Tool name resolution: prefer names embedded in the frame itself
	// (envelope "name" field, tool-name key, or nested envelope), then names
	// in the preceding text region (DeepSeek-style prefix). selectTool uses
	// the same earliest-position / longest-name tie break as the one-shot
	// parser but without the streaming partial-name tail guard, which must
	// not suppress an already complete frame.
	tool, _ := selectTool(p.tools, frame)
	if tool == nil && len(context) > 0 {
		tool, _ = selectTool(p.tools, context)
	}
	if tool == nil {
		return nil, p.tag == "{"
	}

	argsMap, mode := findOrderedArgs(obj, tool.Function.Name)

	var args api.ToolCallFunctionArguments
	switch mode {
	case argsFound:
		args = buildArguments(argsMap)
	case argsNameOnly:
		// {"name": "tool"} without arguments/parameters is a decisive
		// non-call envelope in the one-shot parser.
		return nil, p.tag == "{"
	case argsNotFound:
		// The frame itself is the arguments object (e.g. DeepSeek's
		// {"city": "Tokyo"} or name(args) style).
		args = buildArguments(obj)
	}

	tc := &api.ToolCall{
		Function: api.ToolCallFunction{
			Name:      tool.Function.Name,
			Arguments: args,
			Index:     p.n,
		},
	}
	p.n++
	return tc, false
}

// buildArguments converts an ordered JSON object tree into the API arguments
// value, preserving the model's key order at every nesting level.
func buildArguments(m *orderedmap.Map[string, any]) api.ToolCallFunctionArguments {
	args := api.NewToolCallFunctionArguments()
	if m == nil {
		return args
	}
	for k, v := range m.All() {
		args.Set(k, v)
	}
	return args
}

// selectTool finds the first tool name occurrence in buf using the
// deterministic tie-break: earliest position wins; at the same position the
// longest name wins (so say_hello_world is preferred over say_hello).
func selectTool(tools []api.Tool, buf []byte) (*api.Tool, int) {
	var found *api.Tool
	start := -1
	end := -1

	for i := range tools {
		name := []byte(tools[i].Function.Name)
		pos := bytes.Index(buf, name)
		if pos == -1 {
			continue
		}

		if start != -1 {
			if pos > start {
				continue
			}
			if pos == start && len(name) <= len(found.Function.Name) {
				continue
			}
		}

		found = &tools[i]
		start = pos
		end = pos + len(name)
	}

	return found, end
}

// findOrderedArgs locates the arguments object inside a decoded tool-call
// envelope, preserving insertion order. It is the ordered counterpart of
// the map-based findObject heuristic in findArguments.
func findOrderedArgs(obj any, toolName string) (*orderedmap.Map[string, any], int) {
	root, ok := obj.(*orderedmap.Map[string, any])
	if !ok {
		return nil, argsNotFound
	}

	findMap := func(name string, o *orderedmap.Map[string, any]) (*orderedmap.Map[string, any], bool) {
		v, ok := o.Get(name)
		if !ok {
			return nil, false
		}
		switch child := v.(type) {
		case *orderedmap.Map[string, any]:
			return child, true
		case string:
			// Arguments may be a JSON-encoded string.
			if decoded, err := decodeOrderedJSON([]byte(child)); err == nil {
				if dm, ok := decoded.(*orderedmap.Map[string, any]); ok {
					return dm, true
				}
			}
		}
		return nil, false
	}

	var walk func(o *orderedmap.Map[string, any]) (*orderedmap.Map[string, any], int)
	walk = func(o *orderedmap.Map[string, any]) (*orderedmap.Map[string, any], int) {
		if _, hasName := o.Get("name"); hasName {
			if args, ok := findMap("arguments", o); ok {
				return args, argsFound
			}
			if args, ok := findMap("parameters", o); ok {
				return args, argsFound
			}
			return nil, argsNameOnly
		}

		if args, ok := findMap(toolName, o); ok {
			return args, argsFound
		}

		// Recurse in document order so ambiguous nested structures resolve
		// deterministically and independently of Go map iteration.
		for _, v := range o.All() {
			switch child := v.(type) {
			case *orderedmap.Map[string, any]:
				if args, mode := walk(child); mode != argsNotFound {
					return args, mode
				}
			case []any:
				for _, item := range child {
					if childObj, ok := item.(*orderedmap.Map[string, any]); ok {
						if args, mode := walk(childObj); mode != argsNotFound {
							return args, mode
						}
					}
				}
			}
		}

		return nil, argsNotFound
	}

	return walk(root)
}

// decodeOrderedJSON decodes a JSON value into an ordered tree: objects become
// *orderedmap.Map (preserving key order), arrays become []any and numbers
// float64, matching encoding/json's default into any.
func decodeOrderedJSON(data []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	return decodeOrderedValue(dec)
}

func decodeOrderedValue(dec *json.Decoder) (any, error) {
	token, err := dec.Token()
	if err != nil {
		return nil, err
	}

	switch delim, isDelim := token.(json.Delim); {
	case isDelim && delim == '{':
		m := orderedmap.New[string, any]()
		for dec.More() {
			keyToken, err := dec.Token()
			if err != nil {
				return nil, err
			}
			key, ok := keyToken.(string)
			if !ok {
				return nil, fmt.Errorf("non-string JSON object key: %v", keyToken)
			}
			value, err := decodeOrderedValue(dec)
			if err != nil {
				return nil, err
			}
			m.Set(key, value)
		}
		if _, err := dec.Token(); err != nil { // closing '}'
			return nil, err
		}
		return m, nil
	case isDelim && delim == '[':
		var items []any
		for dec.More() {
			value, err := decodeOrderedValue(dec)
			if err != nil {
				return nil, err
			}
			items = append(items, value)
		}
		if _, err := dec.Token(); err != nil { // closing ']'
			return nil, err
		}
		return items, nil
	default:
		return token, nil
	}
}
