"""
LiveKit voice agent with Parlant integration (v2).

Uses ParlantLLM v2 wrapper with asyncio.Event for better task coordination.
"""

import logging
import os
from pathlib import Path
from dotenv import load_dotenv

from livekit.agents import AgentSession, Agent, JobContext, JobProcess, WorkerOptions, cli
from livekit.agents import AudioConfig, BackgroundAudioPlayer, BuiltinAudioClip
from livekit.plugins import openai, elevenlabs, silero

from parlant.client import AsyncParlantClient
from parlant_llm import ParlantLLM

load_dotenv()

logger = logging.getLogger("parlant-agent")
logger.setLevel(logging.DEBUG)

# Cache Parlant client and agent ID to avoid repeated API calls
_parlant_client = None
_agent_id = None


async def get_parlant_client() -> tuple[AsyncParlantClient, str]:
    """Get cached Parlant client and agent ID."""
    global _parlant_client, _agent_id
    if _parlant_client is None:
        _parlant_client = AsyncParlantClient(base_url="http://localhost:8800")
        agents = await _parlant_client.agents.list()
        _agent_id = agents[0].id
        logger.info(f"Initialized Parlant client with agent: {_agent_id}")
    return _parlant_client, _agent_id


def prewarm(proc: JobProcess):
    """Prewarm expensive resources before first call arrives."""
    logger.info("Prewarming resources...")

    # Prewarm VAD model - this is the slowest to load
    proc.userdata["vad"] = silero.VAD.load()
    logger.info("VAD model loaded")


async def entrypoint(ctx: JobContext):
    logger.info(f"Starting agent for room: {ctx.room.name}")
    await ctx.connect()

    logger.info("Initializing Parlant client...")
    client, agent_id = await get_parlant_client()

    # STT
    stt = openai.STT(
        model=os.getenv('STT_MODEL', ""),
        base_url=os.getenv('STT_BASE_URL', ""),
        language=os.getenv('STT_LANG', "")
    )

    # TTS
    tts = elevenlabs.TTS(
        voice_id=os.getenv("ELEVENLABS_VOICE_ID", ""),
        api_key=os.getenv("ELEVENLABS_API_KEY", ""),
        language="pt",
    )

    # Create Parlant session
    parlant_session = await client.sessions.create(agent_id=agent_id, customer_id="guest")
    logger.info(f"Parlant session: {parlant_session.id}")

    greeting = "Hello, I am your health assistant? How can I help you today?"
    parlant_llm = ParlantLLM(
        client=client,
        session_id=parlant_session.id,
        greeting=greeting,
    )

    agent_session = AgentSession(
        stt=stt,
        llm=parlant_llm,
        tts=tts,
        vad=ctx.proc.userdata["vad"],  # Use prewarmed VAD
    )

    await agent_session.start(agent=Agent(instructions=""), room=ctx.room)

    # Start Parlant integration - MUST be after agent_session.start()
    await parlant_llm.start(agent_session, ctx.room, job_ctx=ctx)

    # Handle session close events
    @agent_session.on("close")
    def on_close(event):
        """Handle agent session close - cleanup Parlant session."""
        parlant_llm.handle_close(event)

    # Background audio - thinking sound triggers automatically when agent state = "thinking"
    background_audio = BackgroundAudioPlayer(
        thinking_sound=[
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING, volume=0.8),
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING2, volume=0.7),
        ],
    )
    await background_audio.start(room=ctx.room, agent_session=agent_session)

    # Custom typing sound (commented out - using built-in clips instead)
    # typing_sound = Path("typing.wav")
    # if typing_sound.exists():
    #     bg_audio = BackgroundAudioPlayer(
    #         thinking_sound=[AudioConfig(str(typing_sound), volume=0.6)],
    #     )
    #     await bg_audio.start(room=ctx.room, agent_session=agent_session)

    logger.info("Agent ready")


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            agent_name=os.getenv("LIVEKIT_AGENT_NAME", "parlant-healthcare"),
        )
    )
