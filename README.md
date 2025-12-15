# Livekit Parlant Integration

The file `parlant_llm.py` is responsible for the integration replacing the LLM component in livekit with Parlant.

In `.env` it's needed to add the API keys for the third party services, check [docs](https://docs.livekit.io/agents/models) for more info. You can change the STT and TTS provides as you wish, just change them in `bot.py`.

This project uses `uv`so just run: `uv sync` to update libs and `ub run bot.py dev` to start.