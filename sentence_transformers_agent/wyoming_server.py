import asyncio
import argparse
import logging
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from wyoming.info import Attribution, Info, HandleModel, HandleProgram
from wyoming.server import AsyncServer, AsyncEventHandler
from wyoming.info import Describe
from wyoming.event import Event
from wyoming.handle import Handled
from wyoming.asr import Transcript

import yaml
from sentence_transformers import SentenceTransformer

from .const import Model
from .command_matcher import CommandMatch, CommandMatcher, Command
from .hass_api import HomeAssistant

_LOGGER = logging.getLogger()


class CommandLoader:
    def __init__(
        self,
        command_dirs: List[Union[str, Path]],
        model_cache_dir: Optional[Union[str, Path]] = None,
        model_local_files: bool = False,
    ) -> None:
        self.lang_command_dirs: Dict[str, List[Path]] = defaultdict(list)
        self.model_cache_dir = (
            str(Path(model_cache_dir).absolute()) if model_cache_dir else None
        )
        self.model_local_files = model_local_files
        self.matchers: Dict[str, CommandMatcher] = {}
        self.models: Dict[Model, SentenceTransformer] = {}

        for command_dir in command_dirs:
            for lang_command_dir in Path(command_dir).iterdir():
                if not lang_command_dir.is_dir():
                    continue

                lang = lang_command_dir.name

                # en_US -> en-us
                lang = lang.lower().replace("_", "-")

                self.lang_command_dirs[lang].append(lang_command_dir)

    def get_matcher(
        self, language: str, force_multilingual: bool = False
    ) -> Optional[CommandMatcher]:
        language = language.lower().replace("_", "-")

        matcher = self.matchers.get(language)
        if matcher is not None:
            _LOGGER.debug("Found loaded matcher for language: %s", language)
            return matcher

        if language in self.lang_command_dirs:
            # Use full language code first (e.g., en-us)
            return self._load_matcher(language, force_multilingual=force_multilingual)

        if "-" not in language:
            # Language not supported.
            _LOGGER.warning("Language not supported: %s", language)
            return self._load_fallback_matcher()

        # Try with language family (e.g., en for en-us)
        language_family = language.split("-", maxsplit=1)[0]
        matcher = self.matchers.get(language_family)
        if matcher is not None:
            _LOGGER.debug("Found loaded matcher for language: %s", language_family)
            return matcher

        return self._load_matcher(
            language_family, force_multilingual=force_multilingual
        )

    def _load_fallback_matcher(self) -> Optional[CommandMatcher]:
        # Fall back to using the English commands with the multilingual model.
        if "en" not in self.lang_command_dirs:
            _LOGGER.error("English commands are missing")
            return None

        _LOGGER.warning("Falling back to en/multilingual")
        return self._load_matcher("en", force_multilingual=True)

    def _load_matcher(
        self, language: str, force_multilingual: bool = False
    ) -> Optional[CommandMatcher]:
        if language not in self.lang_command_dirs:
            # Language not supported
            _LOGGER.warning("Language not supported: %s", language)
            return self._load_fallback_matcher()

        if force_multilingual or (language != "en"):
            model_name = Model.MULTILINGUAL
        else:
            model_name = Model.ENGLISH

        model = self.models.get(model_name)
        if model is None:
            _LOGGER.debug(
                "Loading sentence transformers model: %s (cache_dir=%s)",
                model_name.value,
                self.model_cache_dir,
            )
            model = SentenceTransformer(
                model_name.value,
                cache_folder=self.model_cache_dir,
                local_files_only=self.model_local_files,
            )
            self.models[model_name] = model

        matcher = CommandMatcher(model)
        for lang_command_dir in self.lang_command_dirs[language]:
            _LOGGER.debug("Loading commands from directory: %s", lang_command_dir)
            for command_path in lang_command_dir.glob("*.yaml"):
                _LOGGER.debug("Loading commands from file: %s", command_path)
                with open(command_path, "r", encoding="utf-8") as command_file:
                    command_dict = yaml.safe_load(command_file)

                matcher.add(Command.from_dict(command_dict))

        self.matchers[language] = matcher
        return matcher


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
    parser.add_argument("--uri", default="stdio://", help="unix:// or tcp://")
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
    loader = CommandLoader(
        command_dirs=args.command_dir,
        model_cache_dir=args.model_cache_dir,
        model_local_files=args.model_local_files,
    )
    server = AsyncServer.from_uri(args.uri)
    print("Ready")
    await server.run(partial(EventHandler, hass, loader))


class EventHandler(AsyncEventHandler):
    def __init__(
        self,
        hass: HomeAssistant,
        loader: CommandLoader,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.hass = hass
        self.loader = loader

    async def handle_event(self, event: Event) -> bool:
        if Transcript.is_type(event.type):
            transcript = Transcript.from_event(event)
            lang = transcript.language or "en"
            text = transcript.text or ""
            _LOGGER.debug("Processing transcript with language '%s': %s", lang, text)

            result: Optional[CommandMatch] = None
            if text:
                matcher = self.loader.get_matcher(lang)
                if matcher is not None:
                    result = matcher.match(transcript.text)
                    _LOGGER.debug(result)

            if result is not None:
                if result.command.response:
                    _LOGGER.debug("Rendering response template in HA")
                    response = await self.hass.render_template(result.command.response)
                else:
                    response = "Done"
            else:
                response = "Not recognized"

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
