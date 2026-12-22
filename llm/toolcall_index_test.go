package llm

import "testing"

// A gateway that indexes parallel tool calls may announce every call before it
// streams any arguments. Before ToolIndex was carried on SEToolInputJSON, every
// argument frame was folded into toolInputs[n-1] — the call that started last —
// so call 0 ended up with no arguments and call 1 received both calls' JSON
// glued together (`{"a":1}{"b":2}`), which the tool schema gate then rejected
// with `invalid character '{' after top-level value`.
func TestAccumulatorRoutesArgumentsByToolIndex(t *testing.T) {
	a := NewAccumulator()
	// Frame 1: both calls announced at once (ids + names, no arguments).
	a.Add(StreamEvent{Type: SEToolUseStart, ToolID: "call_0", ToolName: "Bash", ToolIndex: 0})
	a.Add(StreamEvent{Type: SEToolUseStart, ToolID: "call_1", ToolName: "SearchExtraTools", ToolIndex: 1})
	// Frames 2..n: arguments arrive afterwards, tagged by index.
	a.Add(StreamEvent{Type: SEToolInputJSON, Text: `{"command":`, ToolIndex: 0})
	a.Add(StreamEvent{Type: SEToolInputJSON, Text: `"ls -la"}`, ToolIndex: 0})
	a.Add(StreamEvent{Type: SEToolInputJSON, Text: `{"query":"select:x"}`, ToolIndex: 1})
	a.Add(StreamEvent{Type: SEMessageStop})

	msg := a.Message()
	var got []ContentBlock
	for _, b := range msg.Content {
		if b.Type == BlockToolUse {
			got = append(got, b)
		}
	}
	if len(got) != 2 {
		t.Fatalf("want 2 tool_use blocks, got %d", len(got))
	}
	if name, in := got[0].Name, string(got[0].Input); name != "Bash" || in != `{"command":"ls -la"}` {
		t.Errorf("call 0: got name=%q input=%s; want Bash {\"command\":\"ls -la\"}", name, in)
	}
	if name, in := got[1].Name, string(got[1].Input); name != "SearchExtraTools" || in != `{"query":"select:x"}` {
		t.Errorf("call 1: got name=%q input=%s; want SearchExtraTools {\"query\":\"select:x\"}", name, in)
	}
}

// Adapters that do not index parallel calls (Anthropic, the Responses API)
// leave ToolIndex at 0 for every event, where it means "the call in flight".
// Sequential content blocks must keep working on the fallback path.
func TestAccumulatorFallsBackToLastStartedWithoutIndex(t *testing.T) {
	a := NewAccumulator()
	a.Add(StreamEvent{Type: SEToolUseStart, ToolID: "a", ToolName: "Read"})
	a.Add(StreamEvent{Type: SEToolInputJSON, Text: `{"path":"/one"}`})
	a.Add(StreamEvent{Type: SEToolUseStart, ToolID: "b", ToolName: "Write"})
	a.Add(StreamEvent{Type: SEToolInputJSON, Text: `{"path":"/two"}`})
	a.Add(StreamEvent{Type: SEMessageStop})

	var got []ContentBlock
	for _, b := range a.Message().Content {
		if b.Type == BlockToolUse {
			got = append(got, b)
		}
	}
	if len(got) != 2 {
		t.Fatalf("want 2 tool_use blocks, got %d", len(got))
	}
	if in := string(got[0].Input); in != `{"path":"/one"}` {
		t.Errorf("block 0 input = %s, want {\"path\":\"/one\"}", in)
	}
	if in := string(got[1].Input); in != `{"path":"/two"}` {
		t.Errorf("block 1 input = %s, want {\"path\":\"/two\"}", in)
	}
}

// parseOpenAIFrame must tag both the start and the argument frames, or the
// accumulator has nothing to route by.
func TestParseOpenAIFrameCarriesToolIndex(t *testing.T) {
	started := map[int]bool{}
	frame := `{"choices":[{"delta":{"tool_calls":[` +
		`{"index":0,"id":"call_0","function":{"name":"Bash","arguments":""}},` +
		`{"index":1,"id":"call_1","function":{"name":"Grep","arguments":""}}` +
		`]}}]}`
	evs, _, _, _ := parseOpenAIFrame(frame, started)
	if len(evs) != 2 {
		t.Fatalf("want 2 start events, got %d", len(evs))
	}
	if evs[0].ToolIndex != 0 || evs[1].ToolIndex != 1 {
		t.Fatalf("start ToolIndex = %d,%d; want 0,1", evs[0].ToolIndex, evs[1].ToolIndex)
	}

	argFrame := `{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"command\":\"ls\"}"}}]}}]}`
	evs, _, _, _ = parseOpenAIFrame(argFrame, started)
	if len(evs) != 1 {
		t.Fatalf("want 1 argument event, got %d", len(evs))
	}
	if evs[0].Type != SEToolInputJSON {
		t.Fatalf("event type = %v, want %v", evs[0].Type, SEToolInputJSON)
	}
	if evs[0].ToolIndex != 0 {
		t.Fatalf("argument ToolIndex = %d, want 0 (the frame says index 0)", evs[0].ToolIndex)
	}
}
