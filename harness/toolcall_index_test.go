package harness

import (
	"context"
	"encoding/json"
	"sync"
	"testing"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

// recorder builds a tool that stores the input it was actually dispatched with.
func recorder(name string, mu *sync.Mutex, got map[string]string) tool.CoreTool {
	return tool.Build(tool.Spec{
		Name: name,
		Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"arg": map[string]any{"type": "string"}},
			"required":   []any{"arg"},
		},
		ReadOnly:    func(json.RawMessage) bool { return true },
		Concurrent:  func(json.RawMessage) bool { return true },
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision { return permission.Allowed() },
		Run: func(_ context.Context, in json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			mu.Lock()
			got[name] = string(in)
			mu.Unlock()
			return tool.Text("ok"), nil
		},
	})
}

// An OpenAI-compatible gateway may announce every parallel tool call before it
// streams any arguments. The loop used to finalize the call in flight as soon as
// the next one started, so call 0 was dispatched with "{}" and call 1 received
// both calls' JSON glued together — `{"arg":"zero"}{"arg":"one"}` — which
// jsonValid's brace counting accepts, so the schema gate rejected it with
// `invalid character '{' after top-level value`. Routing argument frames by the
// provider's tool_calls[] index is what keeps each call's arguments its own.
func TestParallelToolCallsAnnouncedBeforeArguments(t *testing.T) {
	var mu sync.Mutex
	got := map[string]string{}

	turn := []llm.StreamEvent{
		// One frame announcing both calls (ids + names, no arguments yet).
		{Type: llm.SEToolUseStart, ToolID: "call_0", ToolName: "T0", ToolIndex: 0},
		{Type: llm.SEToolUseStart, ToolID: "call_1", ToolName: "T1", ToolIndex: 1},
		// Arguments afterwards, tagged by index, call 0's arriving last to also
		// pin that ordering does not matter.
		{Type: llm.SEToolInputJSON, Text: `{"arg":"one"}`, ToolIndex: 1},
		{Type: llm.SEToolInputJSON, Text: `{"arg":"zero"}`, ToolIndex: 0},
		{Type: llm.SEMessageDelta, StopReason: "tool_use"},
		{Type: llm.SEMessageStop},
	}
	m := &scriptedModel{turns: [][]llm.StreamEvent{turn, textTurn("done")}}

	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(recorder("T0", &mu, got), recorder("T1", &mu, got)),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}
	drain(t, in, QueryDeps{CallModel: m.call})

	mu.Lock()
	defer mu.Unlock()
	if want := `{"arg":"zero"}`; got["T0"] != want {
		t.Errorf("T0 dispatched with %s, want %s", got["T0"], want)
	}
	if want := `{"arg":"one"}`; got["T1"] != want {
		t.Errorf("T1 dispatched with %s, want %s", got["T1"], want)
	}
}

// Fragmented arguments interleaved across indices must still land on the right
// call — this is the case that re-ordering events alone would not fix.
func TestParallelToolCallArgumentsInterleaved(t *testing.T) {
	var mu sync.Mutex
	got := map[string]string{}

	turn := []llm.StreamEvent{
		{Type: llm.SEToolUseStart, ToolID: "call_0", ToolName: "T0", ToolIndex: 0},
		{Type: llm.SEToolUseStart, ToolID: "call_1", ToolName: "T1", ToolIndex: 1},
		{Type: llm.SEToolInputJSON, Text: `{"arg":`, ToolIndex: 0},
		{Type: llm.SEToolInputJSON, Text: `{"arg":`, ToolIndex: 1},
		{Type: llm.SEToolInputJSON, Text: `"zero"}`, ToolIndex: 0},
		{Type: llm.SEToolInputJSON, Text: `"one"}`, ToolIndex: 1},
		{Type: llm.SEMessageDelta, StopReason: "tool_use"},
		{Type: llm.SEMessageStop},
	}
	m := &scriptedModel{turns: [][]llm.StreamEvent{turn, textTurn("done")}}

	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(recorder("T0", &mu, got), recorder("T1", &mu, got)),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}
	drain(t, in, QueryDeps{CallModel: m.call})

	mu.Lock()
	defer mu.Unlock()
	if want := `{"arg":"zero"}`; got["T0"] != want {
		t.Errorf("T0 dispatched with %s, want %s", got["T0"], want)
	}
	if want := `{"arg":"one"}`; got["T1"] != want {
		t.Errorf("T1 dispatched with %s, want %s", got["T1"], want)
	}
}

// Sequential tool calls with no index (Anthropic, the Responses API) must keep
// working exactly as before: each start follows the previous call's arguments.
func TestSequentialToolCallsWithoutIndexUnchanged(t *testing.T) {
	var mu sync.Mutex
	got := map[string]string{}

	turn := []llm.StreamEvent{
		{Type: llm.SEToolUseStart, ToolID: "a", ToolName: "T0"},
		{Type: llm.SEToolInputJSON, Text: `{"arg":"zero"}`},
		{Type: llm.SEToolUseStart, ToolID: "b", ToolName: "T1"},
		{Type: llm.SEToolInputJSON, Text: `{"arg":"one"}`},
		{Type: llm.SEMessageDelta, StopReason: "tool_use"},
		{Type: llm.SEMessageStop},
	}
	m := &scriptedModel{turns: [][]llm.StreamEvent{turn, textTurn("done")}}

	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(recorder("T0", &mu, got), recorder("T1", &mu, got)),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}
	drain(t, in, QueryDeps{CallModel: m.call})

	mu.Lock()
	defer mu.Unlock()
	if want := `{"arg":"zero"}`; got["T0"] != want {
		t.Errorf("T0 dispatched with %s, want %s", got["T0"], want)
	}
	if want := `{"arg":"one"}`; got["T1"] != want {
		t.Errorf("T1 dispatched with %s, want %s", got["T1"], want)
	}
}
