package noaadapter

import (
	"fmt"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/noa"
)

// Anthropic: every tool_use must be answered by tool_result blocks LEADING the
// next message. A summary rendered between them breaks that.
func assertAdjacentPairs(t *testing.T, msgs []llm.Message) {
	t.Helper()
	// Mirror the provider: adjacent same-role messages are merged first.
	var merged []llm.Message
	for _, m := range msgs {
		if n := len(merged); n > 0 && merged[n-1].Role == m.Role {
			merged[n-1].Content = append(append([]llm.ContentBlock{}, merged[n-1].Content...), m.Content...)
			continue
		}
		merged = append(merged, m)
	}
	for i, m := range merged {
		uses := m.ToolUses()
		if len(uses) == 0 {
			continue
		}
		got := map[string]bool{}
		if i+1 < len(merged) {
			for _, b := range merged[i+1].Content {
				if b.Type != llm.BlockToolResult {
					break
				}
				got[b.ToolUseID] = true
			}
		}
		for _, u := range uses {
			if !got[u.ID] {
				t.Errorf("messages.%d: tool_use %s has no tool_result immediately after", i, u.ID)
			}
		}
	}
}

func TestCompressOnePairOfParallelTurnKeepsPairsAdjacent(t *testing.T) {
	for _, pick := range []int{0, 4, 8} {
		t.Run(fmt.Sprintf("result_%d", pick), func(t *testing.T) {
			sess := simSession(t, 200_000)
			msgs := []llm.Message{userText("Plan the next round.")}
			var calls, results []llm.ContentBlock
			for i := range 9 {
				id := fmt.Sprintf("p%d", i)
				calls = append(calls, toolUse(id, "Bash", fmt.Sprintf(`{"command":"x%d"}`, i)))
				results = append(results, toolResult(id, fmt.Sprintf("r%d ", i)+strings.Repeat("long output line. ", 600)).Content...)
			}
			msgs = append(msgs, assistantWith(calls...), llm.Message{Role: llm.RoleUser, Content: results})
			for i := range 8 {
				id := fmt.Sprintf("t%d", i)
				msgs = append(msgs, assistantWith(toolUse(id, "Bash", `{"command":"y"}`)), toolResult(id, fmt.Sprintf("ok %d", i)))
			}
			assertAdjacentPairs(t, sess.View(msgs)) // control: fine before compression
			if t.Failed() {
				t.Fatal("control failed")
			}
			ref := refOfCore(t, sess, msgs, func(c noa.CoreMessage) bool {
				return c.ToolCallID == fmt.Sprintf("p%d", pick) && c.ContentType == noa.CTToolResult
			})
			t.Log(strings.SplitN(compressRange(t, sess, "tc1", ref, ref), "\n", 2)[0])
			assertAdjacentPairs(t, sess.View(msgs))
		})
	}
}
