# livekit-durable-handoff

What happens to a voice agent when the call drops?

On [LiveKit Agents](https://docs.livekit.io/agents/), by default, the session closes and everything it knew is gone. The caller rings back, gets the front desk again, and is asked for their PIN a second time.

This is a two-agent example where that does not happen. An intake agent verifies the caller and hands off to a support agent. Kill the process mid-call, start it again, and the support agent is back and carries on.

I built this by hand this autumn for a telecom contact centre, with no framework. I rebuilt it here to see what LiveKit Agents would have saved me, and what I would still have had to write.

## Try it

Needs [uv](https://docs.astral.sh/uv/) and a LiveKit Cloud project (`lk app env -w` writes `.env.local`).

```
uv sync
uv run python demo.py --call-id demo-1 --reset
```

```
[new call demo-1: IntakeAgent, verified=False]
you> anna jensen, 48213
  [tool record_identity]
agent> Please say your four-digit PIN.
you> 4471
  [tool verify_caller]
agent> What do you need help with today?
you> my internet keeps dropping on all devices since yesterday
  [tool transfer_to_support]
  [handoff to support]
agent> Hi Anna, I understand your internet has been dropping since yesterday. Have you tried restarting your router?
you> ^C
[process killed]
```

```
uv run python demo.py --call-id demo-1
[resumed call demo-1: SupportAgent, verified=True]
you> hello, connection dropped
agent> I'm sorry the connection dropped. Did you manage to restart your router?
```

With voice: `CALL_ID=voice-1 lk agent console`, talk, Ctrl+C, run it again.

## What I still had to build

On `livekit-agents` 1.9.1. The handoff, typed shared state and the test harness came for free and are good. These did not:

1. **Persistence.** `userdata` and the history live in the session's memory. I hook `conversation_item_added` and write my own checkpoint. I did not find a documented way to resume a closed session.
2. **`session.history` is empty on a resumed session.** The conversation I restore goes into the agent's `chat_ctx`, not into `session.history`. My first version saved `session.history` and quietly overwrote the checkpoint with only the new turns, so a second restart lost the first half of the call. This is the bug I would have shipped.
3. **Which agent has the call.** An `Agent` is a live object, so there is nothing to save. I store a name and rebuild through a factory. Past two agents that becomes a registry.
4. **Timestamps.** `to_dict()` drops them by default and `merge()` sorts by them, so a round trip can reorder history unless you pass `exclude_timestamp=False`.
5. **Cleaning restored history.** Old tool calls, the old system prompt and handoff markers have to go before a different agent can use it.
6. **Testing the first thing a resumed agent says.** `on_enter` output is not in the test result, so the test checks the turn after it.

This is the list I would bring to a conversation about durable sessions.

## How it works

- **The call has an identity outside the session.** The room name is the key.
- **Code owns the state, the model owns the conversation.** `transfer_to_support` checks `state.verified` and refuses otherwise. You can talk the model into trying to skip the PIN, not into succeeding.
- **The resumed agent is rebuilt, not restored.** A checkpoint (state plus conversation) is written after every message, tool call and handoff, to a temp file and then renamed. `agent_for` reads it back and builds the agent that had the call.

Three files: `src/durable.py`, `src/agent.py`, `demo.py`.

## Tests

`uv run pytest` runs four tests in about twelve seconds with no room: the checkpoint round trip, a caller who tries to skip the PIN, the handoff, and a restart that resumes on the support agent without asking who the caller is.

## Limits

A file per call stands in for Redis or Postgres. A tool that crashes before its result lands loses that one change. Rejoining the same room is modelled as a new process with the same call id.
