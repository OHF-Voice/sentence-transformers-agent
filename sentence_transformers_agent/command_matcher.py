"""Command matcher that uses both HassIL templates (strict) and sentence transformers (fuzzy)."""

import datetime
import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from functools import partial
from typing import Any, Collection, Dict, List, Optional, Union

import lingua_franca
import numpy as np
from hassil import RecognizeResult, recognize_best
from hassil.intents import Intent, IntentData, Intents
from lingua_franca.parse import extract_duration, extract_number
from sentence_transformers import SentenceTransformer

_THRESHOLD = 0.85
_MARGIN = 0.015

_LOGGER = logging.getLogger()

# for module in ("sentence_transformers", "transformers", "torch"):
#     logging.getLogger(module).setLevel(logging.WARNING)


@dataclass
class CommandCheck:
    name: str
    check: str
    fail_response: str
    before_intent: bool = True


@dataclass
class CommandActionTarget:
    entity_id: Optional[Union[str, List[str]]] = None
    area_id: Optional[Union[str, List[str]]] = None
    floor_id: Optional[Union[str, List[str]]] = None

    def to_dict(self) -> Dict[str, Any]:
        target_dict = {}
        if self.entity_id:
            target_dict["entity_id"] = self.entity_id

        if self.area_id:
            target_dict["area_id"] = self.area_id

        if self.floor_id:
            target_dict["floor_id"] = self.floor_id

        return target_dict


@dataclass
class CommandAction:
    action: str
    target: Optional[CommandActionTarget] = None
    data: Optional[Dict[str, Any]] = None


@dataclass
class CommandIntent:
    name: str
    slots: Optional[Dict[str, Any]] = None


@dataclass
class Command:
    language: str
    name: str
    examples: Optional[List[str]] = None
    description: Optional[str] = None
    templates: Optional[Intents] = None
    response: Optional[str] = None
    extractors: "Optional[List[Callable[[str], Dict[str, Any]]]]" = None
    checks: Optional[List[CommandCheck]] = None
    actions: Optional[List[CommandAction]] = None
    intent: Optional[CommandIntent] = None
    source_file: Optional[str] = None

    def add_templates(self, sentences: List[str]) -> "Command":
        self.templates = Intents(
            language=self.language,
            intents={
                self.name: Intent(
                    name=self.name, data=[IntentData(sentence_texts=sentences)]
                )
            },
        )
        return self

    @staticmethod
    def from_dict(command_dict: Dict[str, Any]) -> "Command":
        command = Command(
            language=command_dict["language"],
            name=command_dict["name"],
            description=command_dict.get("description"),
            examples=command_dict.get("examples"),
            response=command_dict.get("response"),
        )

        templates_dict = command_dict.get("templates")
        if templates_dict:
            templates_outer_dict = dict(templates_dict)
            templates_data = templates_outer_dict.pop("data")
            command.templates = Intents.from_dict(
                {
                    "language": command.language,
                    "intents": {"Command": {"data": templates_data}},
                    **templates_outer_dict,
                }
            )

        extractors_list = command_dict.get("extractors")
        if extractors_list:
            for extractor_info in extractors_list:
                if isinstance(extractor_info, str):
                    extractor_info = {"name": extractor_info}

                extractor_name = extractor_info["name"]
                if extractor_name not in ("number", "hours_minutes_seconds"):
                    _LOGGER.warning("Extractor not recognized: %s", extractor_name)
                    continue

                if command.extractors is None:
                    command.extractors = []

                if extractor_name == "number":
                    command.extractors.append(
                        partial(
                            parse_number, command=command, extractor_info=extractor_info
                        )
                    )
                elif extractor_name == "hours_minutes_seconds":
                    command.extractors.append(
                        partial(
                            parse_duration,
                            command=command,
                            extractor_info=extractor_info,
                        )
                    )
                else:
                    raise ValueError(f"Extractor not recognized: {extractor_info}")

        checks_list = command_dict.get("checks")
        if checks_list:
            command.checks = []
            for check_dict in checks_list:
                command.checks.append(
                    CommandCheck(
                        name=check_dict["name"],
                        check=check_dict["check"],
                        fail_response=check_dict["fail_response"],
                        before_intent=check_dict.get("before_intent", True),
                    )
                )

        actions_list = command_dict.get("actions")
        if actions_list:
            command.actions = []
            for action_dict in actions_list:
                action = CommandAction(
                    action=action_dict["action"],
                    data=action_dict.get("data"),
                )
                target_dict = action_dict.get("target")
                if target_dict:
                    action.target = CommandActionTarget(
                        entity_id=target_dict.get("entity_id"),
                        area_id=target_dict.get("area_id"),
                        floor_id=target_dict.get("floor_id"),
                    )
                command.actions.append(action)

        intent_info = command_dict.get("intent")
        if intent_info:
            command.intent = CommandIntent(name=intent_info["name"])
            command.intent.slots = intent_info.get("slots")

        return command


@dataclass
class CommandMatch:
    command: Command
    data: Optional[Dict[str, Any]] = None
    data_text: Optional[Dict[str, str]] = None
    template_result: Optional[RecognizeResult] = None

    margin: Optional[float] = None
    """How close the best command was to the second best (examples only)."""


class CommandMatchFailureReason(Enum):
    """Reason for command match failure."""

    NO_COMMANDS = auto()
    NO_MATCH = auto()
    BELOW_THRESHOLD = auto()
    BELOW_MARGIN = auto()


@dataclass
class CommandMatchFailure:
    reason: CommandMatchFailureReason
    best_command: Optional[Command] = None
    second_best_command: Optional[Command] = None

    def to_string(self) -> str:
        text = ""
        if self.reason == CommandMatchFailureReason.NO_COMMANDS:
            text += "no commands"
        elif self.reason == CommandMatchFailureReason.NO_MATCH:
            text += "no match"
        elif self.reason == CommandMatchFailureReason.BELOW_THRESHOLD:
            text += "matched command was below threshold"
            if self.best_command:
                text += f", command={self.best_command.name}"
        elif self.reason == CommandMatchFailureReason.BELOW_MARGIN:
            text += "matched command was too close to another command"
            if self.best_command:
                text += f", command={self.best_command.name}"
            if self.second_best_command:
                text += f", other_command={self.second_best_command.name}"

        return text


class CommandMatcher:
    def __init__(self, model: SentenceTransformer) -> None:
        self.model = model
        self.all_commands: List[Command] = []
        self.centroid_commands: List[Command] = []
        self.centroids: Optional[np.ndarray] = None

    def add(self, command: Command) -> None:
        if (not command.examples) and (not command.templates):
            raise ValueError("Invalid command")

        self.all_commands.append(command)

        if command.examples:
            # Encode all examples for this command
            # normalize_embeddings=True gives unit vectors out of the box,
            # but we'll L2-normalize again after averaging just to be safe.
            emb = self.model.encode(
                command.examples,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            # Average to get a centroid for the command
            centroid = emb.mean(axis=0, keepdims=True)
            centroid = l2_normalize(centroid)  # re-normalize after averaging

            # Must match 1-to-1 with self.centroids
            self.centroid_commands.append(command)

            if self.centroids is None:
                self.centroids = centroid
            else:
                self.centroids = np.vstack((self.centroids, centroid[0]))

    def match(
        self,
        text: str,
        threshold: float = _THRESHOLD,
        min_margin: float = _MARGIN,
        disabled_commands: Optional[Collection[str]] = None,
    ) -> Union[CommandMatch, CommandMatchFailure]:
        if not self.all_commands:
            return CommandMatchFailure(CommandMatchFailureReason.NO_COMMANDS)

        _LOGGER.debug(
            "Matching '%s' (threshold=%s, min_margin=%s, disabled_commands=%s)",
            text,
            threshold,
            min_margin,
            disabled_commands,
        )

        # Check for template match first
        for command in self.all_commands:
            if not command.templates:
                continue

            if disabled_commands and (command.name in disabled_commands):
                continue

            intent_result = recognize_best(text, command.templates)
            if intent_result is not None:
                return CommandMatch(
                    command,
                    data={e.name: e.value for e in intent_result.entities_list},
                    data_text={e.name: e.text for e in intent_result.entities_list},
                    template_result=intent_result,
                )

        if self.centroids is None:
            # No fuzzy commands, so no match possible
            return CommandMatchFailure(CommandMatchFailureReason.NO_MATCH)

        # Encode query
        q = self.model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )  # shape (1, dim)

        # Cosine similarity = dot product since vectors are normalized
        # intent_centroids: (N, dim), q.T: (dim, 1) → sims: (N, 1)

        sims = (self.centroids @ q.T).squeeze(-1)  # shape (N,)
        order = np.argsort(-sims)  # descending

        for order_idx, best_idx in enumerate(order):
            best_score = float(sims[best_idx])
            best_command = self.centroid_commands[best_idx]
            if best_score < threshold:
                # Below threshold
                _LOGGER.debug(
                    "Command was below threshold: text=%s, score=%s, threshold=%s",
                    text,
                    best_score,
                    threshold,
                )
                return CommandMatchFailure(
                    CommandMatchFailureReason.BELOW_THRESHOLD, best_command=best_command
                )

            if disabled_commands and (best_command.name in disabled_commands):
                _LOGGER.debug("Matched '%s' but is was disabled", best_command.name)
                continue

            # Check how close this command was to the next one
            margin: Optional[float] = None
            second_order_idx = order_idx + 1
            while second_order_idx < len(order):
                second_best_idx = order[second_order_idx]
                second_best_command = self.centroid_commands[second_best_idx]
                second_order_idx += 1
                if disabled_commands and (
                    second_best_command.name in disabled_commands
                ):
                    continue

                second_best_score = float(sims[second_best_idx])
                margin = best_score - second_best_score
                if margin < min_margin:
                    # Too close to other command
                    _LOGGER.debug(
                        "Matched '%s' but it was too close to '%s' (margin=%s, min_margin=%s)",
                        best_command.name,
                        second_best_command.name,
                        margin,
                        min_margin,
                    )
                    return CommandMatchFailure(
                        CommandMatchFailureReason.BELOW_MARGIN,
                        best_command=best_command,
                        second_best_command=second_best_command,
                    )

            # Run extractors
            best_command_data: Dict[str, Any] = {}
            if best_command.extractors:
                for extractor_func in best_command.extractors:
                    best_command_data = extractor_func(
                        text=text, data=best_command_data
                    )

            return CommandMatch(best_command, data=best_command_data, margin=margin)

        return CommandMatchFailure(CommandMatchFailureReason.NO_MATCH)


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


_LOADED_LANGS = set()


def parse_duration(
    text: str,
    data: Dict[str, Any],
    command: Command,
    extractor_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Parse duration from text using lingua_franca."""
    language = command.language
    if language not in _LOADED_LANGS:
        lingua_franca.load_language(language)
        _LOADED_LANGS.add(language)

    # Hack because lingua_franca fails on "twenty-five"
    text = text.replace("-", " ")

    result = extract_duration(text, lang=language)
    if result and result[0]:
        duration: datetime.timedelta = result[0]
        total_seconds = int(duration.total_seconds())
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)

        if hours > 0:
            data["hours"] = hours

        if minutes > 0:
            data["minutes"] = minutes

        if seconds > 0:
            data["seconds"] = seconds

    return data


def parse_number(
    text: str,
    data: Dict[str, Any],
    command: Command,
    extractor_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Parse number from text using lingua_franca."""
    language = command.language
    if language not in _LOADED_LANGS:
        lingua_franca.load_language(language)
        _LOADED_LANGS.add(language)

    # Hack to fix lingua_franca not recognizing "twenty-five"
    text = text.replace("-", " ")

    result = extract_number(text, lang=language)
    if result is False:
        return data

    slot_name = extractor_info.get("slot", "number")

    return {**data, slot_name: result}
