"""Call state that outlives the process.

LiveKit Agents keeps `userdata` and the chat history in memory, inside the AgentSession.
If the worker restarts or the caller's connection drops and the session closes, both are
gone. This module keeps a checkpoint per call on disk, written on every conversation
item, and rebuilds the right agent from it when the same call comes back.

The store is a JSON file per call so the example runs with no infrastructure. In
production it would be Redis or Postgres behind the same two methods.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from livekit.agents import AgentSession, ConversationItemAddedEvent, llm


@dataclass
class CallState:
    """Everything the agents know about the call. Code owns it, not the model."""

    call_id: str
    caller_name: str | None = None
    customer_number: str | None = None
    verified: bool = False
    reason: str | None = None
    active_agent: str = "intake"
    notes: list[str] = field(default_factory=list)


@dataclass
class Checkpoint:
    state: CallState
    history: dict[str, Any]


class FileStore:
    def __init__(self, root: str | Path = ".state") -> None:
        self.root = Path(root)

    def _path(self, call_id: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in call_id)
        return self.root / f"{safe}.json"

    def load(self, call_id: str) -> Checkpoint | None:
        path = self._path(call_id)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        return Checkpoint(state=CallState(**data["state"]), history=data["history"])

    def save(self, state: CallState, history: llm.ChatContext) -> None:
        """Write to a temp file and rename, so a kill mid-write never leaves half a file."""
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {
            "state": asdict(state),
            "history": history.to_dict(exclude_timestamp=False),
        }
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, self._path(state.call_id))

    def delete(self, call_id: str) -> None:
        self._path(call_id).unlink(missing_ok=True)


def checkpoint_on_every_item(
    session: AgentSession[CallState],
    store: FileStore,
    resumed_from: Checkpoint | None = None,
) -> None:
    """Save after each message, tool call and handoff, so at most one item is ever lost.

    `session.history` only holds what happened in this session. A resumed call passes
    the checkpoint it started from, and its history is merged in on every save, so a
    second restart still has the whole conversation.
    """
    earlier = llm.ChatContext.from_dict(resumed_from.history) if resumed_from else None

    def _save(_: ConversationItemAddedEvent) -> None:
        history = session.history
        if earlier is not None:
            history = earlier.copy().merge(session.history)
        store.save(session.userdata, history)

    session.on("conversation_item_added", _save)


def restored_chat_ctx(checkpoint: Checkpoint) -> llm.ChatContext:
    """The saved conversation, without the old system prompt or tool-call items.

    The agent that resumes gets fresh instructions built from CallState, and may not have
    the tools the earlier agent called, so only the spoken turns are carried over.
    """
    return llm.ChatContext.from_dict(checkpoint.history).copy(
        exclude_instructions=True,
        exclude_function_call=True,
        exclude_handoff=True,
        exclude_config_update=True,
        exclude_empty_message=True,
    )
