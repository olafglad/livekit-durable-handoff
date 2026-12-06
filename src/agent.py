"""Two agents and a handoff that survives a restart.

IntakeAgent identifies and verifies the caller, then hands off to SupportAgent with the
context. Every step is checkpointed (see durable.py). When the same call comes back
after a dropped connection or a worker restart, `agent_for` rebuilds the agent that was
active, with the caller's state and the conversation so far, and nobody is asked for
their PIN twice.
"""

from __future__ import annotations

import logging
import os
import textwrap

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    TurnHandlingOptions,
    cli,
    function_tool,
    inference,
    llm,
)

from durable import (
    CallState,
    Checkpoint,
    FileStore,
    checkpoint_on_every_item,
    restored_chat_ctx,
)

logger = logging.getLogger("agent")

load_dotenv(".env.local")

LLM_MODEL = "openai/gpt-4.1-mini"

# Stand-in for a CRM. One customer is enough to show the flow.
DIRECTORY = {
    "48213": {
        "name": "Anna Jensen",
        "pin": "4471",
        "plan": "Fiber 1000",
        "open_case": "router replacement, shipped last Tuesday",
    }
}

VOICE_RULES = textwrap.dedent(
    """\
    You are speaking on a phone line. Plain spoken sentences only: no lists, no markdown,
    no emojis. One to two sentences per turn, one question at a time. Never mention
    tools, systems or internal steps.
    """
)


class IntakeAgent(Agent):
    def __init__(self, chat_ctx: llm.ChatContext | None = None) -> None:
        super().__init__(
            llm=inference.LLM(model=LLM_MODEL),
            chat_ctx=chat_ctx,
            instructions=VOICE_RULES
            + textwrap.dedent(
                """\
                You are the front desk of a telecom support line. Your only job is to
                identify and verify the caller, find out why they are calling, and
                transfer them.

                1. Ask for their name and customer number, then call record_identity.
                2. Ask for their four-digit PIN, then call verify_caller.
                3. Ask what they need help with, then call transfer_to_support.

                Do not try to solve the problem yourself. If a tool refuses, tell the
                caller what is missing and ask for it.
                """
            ),
        )

    @function_tool
    async def record_identity(
        self, context: RunContext[CallState], name: str, customer_number: str
    ) -> str:
        """Record who is calling.

        Args:
            name: The caller's full name as they said it.
            customer_number: The caller's customer number, digits only.
        """
        state = context.userdata
        number = "".join(c for c in customer_number if c.isdigit())
        if number not in DIRECTORY:
            return "No customer with that number. Ask the caller to repeat it."
        state.caller_name = DIRECTORY[number]["name"]
        state.customer_number = number
        state.verified = False
        return f"Found customer {state.caller_name}. Now ask for the PIN."

    @function_tool
    async def verify_caller(self, context: RunContext[CallState], pin: str) -> str:
        """Check the caller's PIN.

        Args:
            pin: The four-digit PIN the caller said, digits only.
        """
        state = context.userdata
        if state.customer_number is None:
            return "Refused: record the caller's identity first."
        digits = "".join(c for c in pin if c.isdigit())
        if digits != DIRECTORY[state.customer_number]["pin"]:
            return "Wrong PIN. Ask the caller to try again."
        state.verified = True
        return "Verified. Ask what they need help with."

    @function_tool
    async def transfer_to_support(self, context: RunContext[CallState], reason: str):
        """Transfer a verified caller to the support agent.

        Args:
            reason: One sentence on why the caller is calling, in their words.
        """
        state = context.userdata
        if not state.verified:
            # The model does not get to decide this. Code does.
            return "Refused: the caller is not verified yet."
        state.reason = reason
        state.active_agent = "support"
        return SupportAgent(state, chat_ctx=self.chat_ctx), "Transferring to support."


class SupportAgent(Agent):
    def __init__(
        self,
        state: CallState,
        chat_ctx: llm.ChatContext | None = None,
        resumed: bool = False,
    ) -> None:
        customer = DIRECTORY[state.customer_number or ""]
        self._resumed = resumed
        super().__init__(
            llm=inference.LLM(model=LLM_MODEL),
            chat_ctx=(
                chat_ctx.copy(exclude_instructions=True, exclude_function_call=True)
                if chat_ctx
                else None
            ),
            instructions=VOICE_RULES
            + textwrap.dedent(
                f"""\
                You are a support specialist at a telecom company. The caller has
                already been identified and verified by a colleague. Never ask for their
                name, customer number or PIN again.

                What you know:
                - Caller: {state.caller_name}, customer number {state.customer_number}
                - Plan: {customer["plan"]}
                - Open case: {customer["open_case"]}
                - Why they called: {state.reason}
                - Notes so far: {"; ".join(state.notes) or "none"}

                Help with the reason they called. When you learn something a colleague
                would need later, call add_note.
                """
            ),
        )

    async def on_enter(self) -> None:
        if self._resumed:
            prompt = "The line dropped and the caller is back. Say so in a few words and pick up exactly where you left off."
        else:
            prompt = "Greet the caller by first name, say in one sentence what you understood they need, and start helping."
        await self.session.generate_reply(instructions=prompt)

    @function_tool
    async def add_note(self, context: RunContext[CallState], note: str) -> str:
        """Save a short note on the call for whoever handles it next.

        Args:
            note: One sentence, a fact about the problem or what was agreed.
        """
        context.userdata.notes.append(note)
        return "Noted."


def agent_for(checkpoint: Checkpoint | None, call_id: str) -> tuple[CallState, Agent]:
    """The state and agent a call should start with: fresh, or where it left off."""
    if checkpoint is None:
        return CallState(call_id=call_id), IntakeAgent()
    state, history = checkpoint.state, restored_chat_ctx(checkpoint)
    if state.active_agent == "support" and state.verified:
        return state, SupportAgent(state, chat_ctx=history, resumed=True)
    return state, IntakeAgent(chat_ctx=history)


server = AgentServer()


@server.rtc_session(agent_name="livekit-durable-handoff")
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    # The room name is the call's identity: the same room coming back is the same call.
    store = FileStore(os.environ.get("STATE_DIR", ".state"))
    call_id = os.environ.get("CALL_ID") or ctx.room.name
    checkpoint = store.load(call_id)
    state, agent = agent_for(checkpoint, call_id)
    logger.info("starting %s for call %s", type(agent).__name__, call_id)

    session = AgentSession[CallState](
        userdata=state,
        stt=inference.STT(model="assemblyai/assemblyai-stt-3-7-realtime-agent"),
        tts=inference.TTS(
            model="fishaudio/s2.1-pro", voice="fa4c9eb3dccc4806b382b40d61c6b10a"
        ),
        turn_handling=TurnHandlingOptions(turn_detection=inference.TurnDetector()),
    )
    checkpoint_on_every_item(session, store, resumed_from=checkpoint)

    await session.start(agent=agent, room=ctx.room)
    await ctx.connect()

    if isinstance(agent, IntakeAgent) and state.caller_name is None:
        await session.generate_reply(
            instructions="Greet the caller and ask for their name and customer number."
        )


if __name__ == "__main__":
    cli.run_app(server)
