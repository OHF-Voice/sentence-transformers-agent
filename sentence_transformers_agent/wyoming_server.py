import argparse
import asyncio
import logging
from collections import defaultdict
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from sentence_transformers import SentenceTransformer
from wyoming.asr import Transcript
from wyoming.event import Event
from wyoming.handle import Handled
from wyoming.info import Attribution, Describe, HandleModel, HandleProgram, Info
from wyoming.intent import Entity, Intent
from wyoming.server import AsyncEventHandler, AsyncServer

from .command_matcher import Command, CommandMatch, CommandMatcher
from .const import Model
from .hass_api import HomeAssistant
from .util import get_environment, is_template_string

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

                if not command_dict.get("enabled", True):
                    _LOGGER.debug("Skipping disabled command file: %s", command_path)
                    continue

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
        "--intent-mode",
        action="store_true",
        help="Send intents instead of running actions",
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
    await server.run(partial(EventHandler, hass, loader, args))


class EventHandler(AsyncEventHandler):
    def __init__(
        self,
        hass: HomeAssistant,
        loader: CommandLoader,
        cli_args: argparse.Namespace,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.hass = hass
        self.loader = loader
        self.args = cli_args
        self.env = get_environment()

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
            text = transcript.text or ""

            satellite_id: Optional[str] = None
            if transcript.context:
                satellite_id = transcript.context.get("satellite_id")

            _LOGGER.debug(
                "Processing transcript with language '%s': %s (satellite_id=%s)",
                lang,
                text,
                satellite_id,
            )

            result: Optional[CommandMatch] = None
            response: Optional[str] = None
            ha_intent: Optional[Intent] = None
            if text:
                matcher = self.loader.get_matcher(lang)
                if matcher is not None:
                    result = matcher.match(transcript.text)

            if result is not None:
                _LOGGER.debug(
                    "Matched command '%s' (%s)",
                    result.command.name,
                    "strict" if result.template_result else "fuzzy",
                )

                template_variables: Dict[str, Any] = {
                    "slots": result.data or {},
                    "slots_text": result.data_text or {},
                }
                if satellite_id:
                    template_variables["satellite_id"] = satellite_id

                checks_passed = True
                if result.command.checks:
                    check_data: Dict[str, Any] = {}
                    for check in result.command.checks:
                        if not check.before_intent and self.args.intent_mode:
                            _LOGGER.debug("Skipping check '%s'", check.name)
                            continue

                        _LOGGER.debug("Running check '%s' in HA", check.name)
                        check_result = await self.hass.render_template(
                            check.check, template_variables
                        )
                        if isinstance(check_result, str):
                            check_result = check_result.strip()

                        if not bool(check_result):
                            _LOGGER.debug("Command check '%s' failed", check.name)
                            response = check.fail_response
                            checks_passed = False
                            break

                        if isinstance(check_result, dict):
                            check_data.update(check_result)

                    template_variables["checks"] = check_data
                    _LOGGER.debug("Check data: %s", check_data)

                # NOTE: Templates here are rendered locally
                if checks_passed:
                    if self.args.intent_mode:
                        cmd_intent = result.command.intent
                        if cmd_intent:
                            ha_intent = Intent(name=cmd_intent.name)
                            if cmd_intent.slots:
                                ha_slots = self.render_templates_recursive(
                                    cmd_intent.slots, template_variables
                                )
                                ha_intent.entities = [
                                    Entity(name=slot_name, value=slot_value)
                                    for slot_name, slot_value in ha_slots.items()
                                ]
                        else:
                            response = "No intent for command."
                    elif result.command.actions:
                        for action in result.command.actions:
                            domain, service = action.action.split(".", maxsplit=1)
                            action_data: Dict[str, Any] = {}
                            action_target: Dict[str, Any] = {}

                            if action.data:
                                action_data = self.render_templates_recursive(
                                    action.data, template_variables
                                )

                            if action.target:
                                action_target = self.render_templates_recursive(
                                    action.target.to_dict(), template_variables
                                )

                            _LOGGER.debug(
                                "Running action: %s with target=%s, data=%s",
                                action.action,
                                action_target,
                                action_data,
                            )

                            # TODO: handle responses
                            await self.hass.trigger_service(
                                domain,
                                service,
                                service_data=action_data,
                                target=action_target,
                            )

                response = response or result.command.response
                if response:
                    _LOGGER.debug("Rendering response template in HA")
                    response = await self.hass.render_template(
                        response, template_variables
                    )
                else:
                    response = "Done"
            else:
                _LOGGER.debug("No match")
                response = "Not recognized"

            if ha_intent:
                ha_intent.text = response
                ha_intent.context = transcript.context
                await self.write_event(ha_intent.event())
                _LOGGER.debug("Sent intent: %s", ha_intent)
            else:
                handled = Handled(response, context=transcript.context).event()
                await self.write_event(handled)
                _LOGGER.debug("Sent handled: %s", handled)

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

    def render_templates_recursive(
        self, data: Any, variables: Mapping[str, Any]
    ) -> Any:
        # Template string handling
        if isinstance(data, str) and is_template_string(data):
            return self.render_template(data, variables)

        # Mapping (dict-like)
        if isinstance(data, Mapping):
            return {
                k: self.render_templates_recursive(v, variables)
                for k, v in data.items()
            }

        # Sequence (but not str/bytes)
        if isinstance(data, (list, tuple)):
            rendered = [self.render_templates_recursive(v, variables) for v in data]
            return rendered if isinstance(data, list) else tuple(rendered)

        return data

    def render_template(
        self,
        template: str,
        variables: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        if variables is None:
            variables = {}

        _LOGGER.debug("Rendering template: '%s' with variables %s", template, variables)
        result = self.env.from_string(template).render(**variables, min=min, max=max)
        if isinstance(result, str):
            result = " ".join(result.strip().split())

        return result


if __name__ == "__main__":
    asyncio.run(main())
