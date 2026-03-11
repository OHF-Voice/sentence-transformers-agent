import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Union

import yaml
from sentence_transformers import SentenceTransformer

from .command_matcher import Command, CommandMatcher
from .const import Model
from .util import normalize_language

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

                lang = normalize_language(lang_command_dir.name)
                self.lang_command_dirs[lang].append(lang_command_dir)

    def get_matcher(
        self, language: str, force_multilingual: bool = False
    ) -> Optional[CommandMatcher]:
        language = normalize_language(language)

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

    def clear_matchers(self, language: Optional[str] = None) -> None:
        """Ensures matchers must be reloaded next time."""
        if language:
            language = normalize_language(language)
            self.matchers.pop(language, None)
        else:
            # All languages
            self.matchers.clear()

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

                command = Command.from_dict(command_dict)
                command.source_file = str(command_path)
                matcher.add(command)

        self.matchers[language] = matcher
        return matcher
