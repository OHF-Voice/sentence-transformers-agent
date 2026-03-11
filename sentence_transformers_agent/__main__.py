import argparse
import asyncio
import logging
import threading
from functools import partial
from typing import Optional

from wyoming.asr import Transcript
from wyoming.event import Event
from wyoming.handle import Handled, NotHandled
from wyoming.info import Attribution, Describe, HandleModel, HandleProgram, Info
from wyoming.server import AsyncEventHandler, AsyncServer

from .agent import async_converse
from .hass_api import HomeAssistant
from .loader import CommandLoader
from .state import AppState
from .web_ui import get_flask_app

_LOGGER = logging.getLogger()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hass-token", required=True, help="Long-lived access token for Home Assistant"
    )
    parser.add_argument(
        "--hass-websocket-api",
        default="ws://homeassistant.local:8123/api/websocket",
        help="URL of Home Assistant websocket API",
    )
    #
    parser.add_argument("--uri", default="stdio://", help="unix:// or tcp://")
    #
    parser.add_argument(
        "--command-dir",
        required=True,
        action="append",
        help="Directory with <language>/<command>.yaml files",
    )
    parser.add_argument(
        "--model-cache-dir", help="Directory to cache sentence transformer models"
    )
    parser.add_argument(
        "--model-local-files",
        action="store_true",
        help="Only look for model files locally",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Print DEBUG messages to log"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    _LOGGER.debug(args)

    hass = HomeAssistant(
        token=args.hass_token, websocket_api_url=args.hass_websocket_api
    )
    state = AppState(
        loader=CommandLoader(
            command_dirs=args.command_dir,
            model_cache_dir=args.model_cache_dir,
            model_local_files=args.model_local_files,
        )
    )

    flask_app = get_flask_app(state)

    server = AsyncServer.from_uri(args.uri)
    _LOGGER.info("Ready")

    flask_thread = threading.Thread(
        target=flask_app.run,
        kwargs={"host": "0.0.0.0", "port": 5000, "debug": False, "use_reloader": False},
        daemon=True,
    )
    flask_thread.start()
    _LOGGER.info("Flask web UI running on http://0.0.0.0:5000")

    await server.run(partial(EventHandler, hass, state, args))


class EventHandler(AsyncEventHandler):
    def __init__(
        self,
        hass: HomeAssistant,
        state: AppState,
        cli_args: argparse.Namespace,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.hass = hass
        self.state = state
        self.args = cli_args

    async def handle_event(self, event: Event) -> bool:
        try:
            return await self._handle_event(event)
        except Exception:
            _LOGGER.exception("Unexpected error handling event: %s", event)

        return False

    async def _handle_event(self, event: Event) -> bool:
        if Transcript.is_type(event.type):
            transcript = Transcript.from_event(event)
            lang = transcript.language or "en"
            text = (transcript.text or "").strip()

            if not text:
                _LOGGER.debug("No command")
                await self.write_event(
                    NotHandled("No command", context=transcript.context).event()
                )
                return True

            satellite_id: Optional[str] = None
            if transcript.context:
                satellite_id = transcript.context.get("satellite_id")

            _LOGGER.debug(
                "Processing transcript with language '%s': %s (satellite_id=%s)",
                lang,
                text,
                satellite_id,
            )

            success, response = await async_converse(
                self.hass,
                text,
                language=lang,
                loader=self.state.loader,
                satellite_id=satellite_id,
            )
            if not success:
                _LOGGER.debug("Failed to handle: %s", response)
                await self.write_event(
                    NotHandled(response, context=transcript.context).event()
                )
                return True

            _LOGGER.debug("Successfully handled: %s", response)
            await self.write_event(
                Handled(response, context=transcript.context).event()
            )

            return True

        if Describe.is_type(event.type):
            await self.write_event(
                Info(
                    handle=[
                        HandleProgram(
                            name="sentence-transfomers-agent",
                            description="Sentence Transfomers Agent",
                            attribution=Attribution(
                                name="OHF Voice", url="https://github.com/OHF-Voice"
                            ),
                            installed=True,
                            version="1.0",
                            models=[
                                HandleModel(
                                    name="sentence-transfomers",
                                    description="Sentence Transfomers Model",
                                    attribution=Attribution(
                                        name="HuggingFace",
                                        url="https://huggingface.co/",
                                    ),
                                    installed=True,
                                    version="",
                                    languages=[],
                                )
                            ],
                        )
                    ]
                ).event()
            )
            return True

        return True


if __name__ == "__main__":
    asyncio.run(main())
