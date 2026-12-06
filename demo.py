"""Talk to the agents in a terminal, kill the process, start it again.

    uv run python demo.py --call-id demo-1
    ... get verified and transferred, then press Ctrl+C (or kill -9 the process)
    uv run python demo.py --call-id demo-1
    ... the support agent is back and still knows who you are

Text only, no room and no audio: it drives the same agents the voice entrypoint uses.
`--reset` forgets the call.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

sys.path.insert(0, "src")

from livekit.agents import AgentSession

from agent import agent_for
from durable import CallState, FileStore, checkpoint_on_every_item


def print_reply(result) -> None:
    for event in result.events:
        item = event.item
        if item.type == "agent_handoff":
            print("  [handoff to support]")
        elif item.type == "function_call":
            print(f"  [tool {item.name}]")
        elif item.type == "message" and item.role == "assistant":
            print(f"agent> {item.text_content}")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--call-id", default="demo-1")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    store = FileStore(".state")
    if args.reset:
        store.delete(args.call_id)
    checkpoint = store.load(args.call_id)
    state, agent = agent_for(checkpoint, args.call_id)
    print(
        f"[{'resumed' if checkpoint else 'new'} call {args.call_id}: "
        f"{type(agent).__name__}, verified={state.verified}]"
    )

    async with AgentSession[CallState](userdata=state) as session:
        checkpoint_on_every_item(session, store, resumed_from=checkpoint)
        await session.start(agent)
        while True:
            try:
                text = await asyncio.to_thread(input, "you> ")
            except EOFError:
                break
            if text.strip():
                print_reply(await session.run(user_input=text))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        # Die at once, like a killed worker. A thread is still blocked on input(),
        # and a clean interpreter shutdown would wait for it.
        print("\n[process killed]")
        os._exit(0)
