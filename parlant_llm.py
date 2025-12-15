"""
Parlant LLM wrapper for LiveKit AgentSession.

Bridges LiveKit's LLM interface with Parlant API via event polling.
Uses asyncio.Event for proper background task coordination.
"""

import asyncio
import logging
from typing import Any, override
from types import TracebackType

from livekit.agents import AgentSession
from livekit.agents.llm import LLM, ChatContext, LLMStream, FunctionTool, RawFunctionTool
from livekit.agents.llm.chat_context import ChatMessage
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions, NOT_GIVEN, NotGivenOr
from livekit.agents.llm.tool_context import ToolChoice

from parlant.client import AsyncParlantClient

logger = logging.getLogger("parlant-llm")
logger.setLevel(logging.DEBUG)


class ParlantLLM(LLM):
    """LLM wrapper that integrates with Parlant API."""

    @override
    def __init__(self, client: AsyncParlantClient, session_id: str, greeting: str | None = None):
        super().__init__()
        self.client = client
        self.session_id = session_id
        self.greeting = greeting
        self._last_offset = -1

        # Use asyncio.Event for proper coordination instead of boolean flags
        self._call_ended_event = asyncio.Event()  # Signals when call should end
        self._cleanup_done_event = asyncio.Event()  # Signals cleanup completed
        self._waiting_for_goodbye_event = asyncio.Event()  # Waiting for Parlant's goodbye message

        self._agent_session: AgentSession | None = None
        self._room = None
        self._job_ctx = None

    async def start(self, agent_session: AgentSession, room, job_ctx=None):
        """Start the Parlant integration with the agent session."""
        self._agent_session = agent_session
        self._room = room
        self._job_ctx = job_ctx

        # Send greeting if provided
        if self.greeting:
            # Send greeting to Parlant as human_agent_on_behalf_of_ai_agent
            # This ensures it's in Parlant's conversation history
            event = await self.client.sessions.create_event(
                session_id=self.session_id,
                kind="message",
                source="human_agent_on_behalf_of_ai_agent",
                message=self.greeting,
            )
            self._last_offset = event.offset
            self._speak(self.greeting)

        self._poll_task = asyncio.create_task(self._poll_events())
        logger.info("[START] Polling task started")

    def handle_close(self, event):
        """Handle session close event. Call this from your close event handler."""
        logger.info(f"[EVENT] close | reason={event.reason}")
        self._call_ended_event.set()  # Signal polling loop to stop
        # Trigger cleanup asynchronously
        asyncio.create_task(self.aclose())


    async def _poll_events(self):
        """Poll Parlant events. Uses asyncio.Event to know when to stop."""
        while not self._call_ended_event.is_set():
            try:
                events = await self.client.sessions.list_events(
                    session_id=self.session_id,
                    min_offset=self._last_offset + 1,
                    kinds="message,tool",
                    wait_for_data=10,
                )
            except Exception as e:
                # 504 timeout is expected - retry immediately
                if "504" in str(e):
                    continue

                # Unexpected error - log and continue
                logger.warning(f"[POLL] Unexpected error: {e}")
                continue

            if not events:
                continue

            # Process all events in order
            for event in events:
                self._last_offset = max(self._last_offset, event.offset)

                if event.kind == "tool":
                    # Each tool event contains exactly one tool call (Parlant API contract)
                    tool_call = event.data["tool_calls"][0]
                    tool_id = tool_call.get("tool_id", "unknown")
                    arguments = tool_call.get("arguments", {})
                    result = tool_call.get("result", {"data": {}, "metadata": {}})
                    result_data = result["data"]
                    metadata = result["metadata"]

                    logger.info(f"[TOOL] {tool_id} | args={arguments} | result={result_data}")

                    if metadata.get("end_call"):
                        logger.info("[HANGUP] end_call=True, waiting for farewell message from Parlant")
                        self._waiting_for_goodbye_event.set()

                elif event.kind == "message" and event.source in ["ai_agent", "human_agent_on_behalf_of_ai_agent"]:
                    if not self._call_ended_event.is_set():
                        message = event.data["message"]

                        # If we're waiting for goodbye, don't allow interruptions
                        allow_interruptions = not self._waiting_for_goodbye_event.is_set()
                        last_speech_handle = self._speak(message, allow_interruptions=allow_interruptions)

                        # If this message came while waiting for goodbye, hang up after speaking it
                        if self._waiting_for_goodbye_event.is_set():
                            logger.info("[HANGUP] Received goodbye message from Parlant, will hang up after speaking")
                            await self._hang_up(last_speech_handle)
                            return

    async def _hang_up(self, last_speech_handle):
        """Hang up the call after waiting for farewell message to complete."""
        self._call_ended_event.set()  # Signal that call is ending

        # Wait for last speech to finish
        if last_speech_handle is not None:
            try:
                await last_speech_handle
                logger.info("[HANGUP] Farewell message completed")
            except Exception as e:
                logger.warning(f"[HANGUP] Error waiting for farewell: {e}")

        # Small additional delay to ensure audio is fully played
        await asyncio.sleep(1)

        # Delete room to properly hang up SIP call
        if self._job_ctx:
            logger.info("[HANGUP] Deleting room")
            self._job_ctx.delete_room()

    def _speak(self, message: str, allow_interruptions: bool = True):
        """Speak a message through the agent session.

        Returns the SpeechHandle which can be awaited to wait for speech completion.
        """
        if self._agent_session and not self._call_ended_event.is_set():
            try:
                logger.info(f"[AGENT] {message}")
                return self._agent_session.say(message, allow_interruptions=allow_interruptions)
            except RuntimeError:
                # AgentSession closed (user hung up)
                self._call_ended_event.set()
        return None

    @property
    def model(self) -> str:
        return "parlant"

    @override
    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[FunctionTool | RawFunctionTool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> LLMStream:
        return ParlantLLMStream(llm=self, chat_ctx=chat_ctx, tools=(tools or []), conn_options=conn_options)

    @override
    async def aclose(self) -> None:
        """Cleanup - idempotent and safe to call multiple times."""
        # Check if already cleaned up (could be called multiple times)
        if self._cleanup_done_event.is_set():
            logger.debug("[CLEANUP] Already cleaned up, skipping")
            return

        logger.info(f"[CLEANUP] aclose() called | session_id={self.session_id}")

        # Signal polling loop to stop
        self._call_ended_event.set()

        # Wait briefly for polling task, then cancel (call is over, no need to wait long)
        if hasattr(self, '_poll_task'):
            try:
                await asyncio.wait_for(self._poll_task, timeout=2.0)
                logger.info("[CLEANUP] Polling task finished")
            except asyncio.TimeoutError:
                logger.debug("[CLEANUP] Polling task didn't finish, cancelling")
                self._poll_task.cancel()
                try:
                    await self._poll_task
                except asyncio.CancelledError:
                    pass

        # Delete Parlant session to free resources
        if self.client and self.session_id:
            try:
                await self.client.sessions.delete(session_id=self.session_id)
                logger.info(f"[CLEANUP] Deleted Parlant session: {self.session_id}")
            except Exception as e:
                logger.error(f"[CLEANUP] Failed to delete Parlant session: {e}")

        # Mark cleanup as done
        self._cleanup_done_event.set()


class ParlantLLMStream(LLMStream):
    """Sends user message to Parlant. No chunks - responses come via polling."""

    @override
    def __init__(self, llm: ParlantLLM, *, chat_ctx: ChatContext, tools: list[FunctionTool | RawFunctionTool], conn_options: APIConnectOptions) -> None:
        super().__init__(llm=llm, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._llm = llm

    @override
    async def _run(self) -> None:
        user_messages = [msg for msg in self._chat_ctx._items if isinstance(msg, ChatMessage) and str(msg.role) == "user"]
        if user_messages:
            last_msg = user_messages[-1]
            text = last_msg.text_content if hasattr(last_msg, "text_content") else str(last_msg)
            logger.info(f"[USER] {text}")
            await self._llm.client.sessions.create_event(
                session_id=self._llm.session_id,
                kind="message",
                source="customer",
                message=text,
            )
