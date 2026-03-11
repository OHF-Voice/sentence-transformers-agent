from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

import pytest
from jinja2 import Environment
from sentence_transformers import SentenceTransformer
from yaml import safe_load

from sentence_transformers_agent import Command, CommandMatch, CommandMatcher, Model
from sentence_transformers_agent.util import FalsyUndefined

_TESTS_DIR = Path(__file__).parent
_REPO_DIR = _TESTS_DIR.parent
_COMMANDS_DIR = _REPO_DIR / "commands"
_LOCAL_DIR = _REPO_DIR / "local"

_TEST_DATETIME = datetime(year=2013, month=9, day=17, hour=1, minute=2)


@pytest.fixture(name="en_model", scope="session")
def en_model_fixture(pytestconfig) -> SentenceTransformer:
    return SentenceTransformer(
        Model.ENGLISH.value,
        cache_folder=str(_LOCAL_DIR),
        local_files_only=pytestconfig.option.local_files_only,
    )


@pytest.fixture(name="multilingual_model", scope="session")
def multilingual_model_fixture(pytestconfig) -> SentenceTransformer:
    return SentenceTransformer(
        Model.MULTILINGUAL.value,
        cache_folder=str(_LOCAL_DIR),
        local_files_only=pytestconfig.option.local_files_only,
    )


@pytest.fixture(name="env", scope="session")
def env_fixture() -> Environment:
    return Environment(loader=None, undefined=FalsyUndefined)


def render_response(
    response: str, env: Environment, variables: Optional[Dict[str, Any]] = None
) -> str:
    if variables is None:
        variables = {}

    def as_timestamp(d: datetime) -> float:
        return d.timestamp()

    variables["now"] = lambda: _TEST_DATETIME
    variables["as_timestamp"] = as_timestamp
    variables["checks"] = {
        "timer_id": "timer.test_timer",
        "weather_id": "weather.test_weather",
    }

    def states(entity_id: str) -> str:
        if entity_id.startswith("timer."):
            return "active"

        if entity_id.startswith("weather."):
            return "sunny"

        return "unknown"

    def state_attr(entity_id: str, attr_name: str) -> Any:
        if entity_id.startswith("timer."):
            if attr_name == "finishes_at":
                return _TEST_DATETIME + timedelta(minutes=5, seconds=30)

        if entity_id.startswith("weather."):
            if attr_name == "temperature":
                return 72

        return None

    variables["states"] = states
    variables["state_attr"] = state_attr

    return env.from_string(response).render(**variables).strip()


def load_command_tests():
    tests = []
    for lang_commands_dir in _COMMANDS_DIR.iterdir():
        if not lang_commands_dir.is_dir():
            continue

        language = lang_commands_dir.name
        model_value = (
            Model.ENGLISH.value if language == "en" else Model.MULTILINGUAL.value
        )

        for command_path in sorted(lang_commands_dir.glob("*.yaml")):
            with open(command_path, "r", encoding="utf-8") as command_file:
                command_dict = safe_load(command_file)

            command = Command.from_dict(command_dict)
            tests.append(
                {
                    "language": language,
                    "model_value": model_value,
                    "command_path": command_path,
                    "command_name": command.name,
                    "command_dict": command_dict,
                    "tests": command_dict.get("tests", {}),
                }
            )
    return tests


@pytest.fixture(name="matchers", scope="session")
def matchers_fixture(
    en_model: SentenceTransformer, multilingual_model: SentenceTransformer
) -> Dict[str, CommandMatcher]:
    matchers: Dict[str, CommandMatcher] = {}

    for lang_commands_dir in _COMMANDS_DIR.iterdir():
        if not lang_commands_dir.is_dir():
            continue

        language = lang_commands_dir.name
        model = en_model if language == "en" else multilingual_model
        matcher = CommandMatcher(model)

        for command_path in sorted(lang_commands_dir.glob("*.yaml")):
            with open(command_path, "r", encoding="utf-8") as command_file:
                command_dict = safe_load(command_file)

            matcher.add(Command.from_dict(command_dict))

        matchers[language] = matcher

    return matchers


@pytest.mark.parametrize(
    "test_data",
    load_command_tests(),
    ids=lambda t: f"{t['language']}_{t['command_path'].stem}",
)
def test_commands(
    test_data: Dict[str, Any],
    matchers: Dict[str, CommandMatcher],
    env: Environment,
) -> None:
    language = test_data["language"]
    command_name = test_data["command_name"]
    command_dict = test_data["command_dict"]
    all_command_tests = command_dict["tests"]

    matcher = matchers[language]

    for test_type, type_tests in all_command_tests.items():
        for command_test in type_tests:
            expected_response = command_test.get("response")
            expected_slots = command_test.get("slots")

            for test_sentence in command_test["sentences"]:
                error_info = (
                    f"test_sentence={test_sentence}, "
                    f"test_type={test_type}, "
                    f"command_name={command_name}, "
                    f"language={language}"
                )

                # Disable margin checks for tests.
                # TODO: Decide how to adjust tests or margin.
                result = matcher.match(test_sentence, min_margin=0)
                assert isinstance(result, CommandMatch), (
                    f"Command not recognized: {error_info}. "
                    f"Reason: {result.to_string()}"
                )
                assert result.command.name == command_name, (
                    "Wrong command recognized. "
                    f"Expected {command_name}, got {result.command.name}: {error_info}"
                )

                if test_type == "templates":
                    assert (
                        result.template_result is not None
                    ), f"Expected template match, got examples: {error_info}"
                elif test_type == "examples":
                    assert (
                        result.template_result is None
                    ), f"Expected examples match, got template: {error_info}"

                actual_slots = result.data or {}
                if expected_slots:
                    assert actual_slots, f"Expected slots, but got none: {error_info}"
                    assert (
                        expected_slots == actual_slots
                    ), f"Slots don't match: {error_info}"
                else:
                    assert (
                        not result.data
                    ), f"Command has slots, but they are not checked in test: {error_info}"

                actual_slots_text = result.data_text or {}
                if expected_response:
                    assert (
                        result.command.response
                    ), f"Expected response, got none: {error_info}"
                    actual_response = render_response(
                        result.command.response,
                        env,
                        {
                            "slots": actual_slots,
                            "slots_text": actual_slots_text,
                        },
                    )
                    assert (
                        expected_response == actual_response
                    ), f"Expected response '{expected_response}', got '{actual_response}': {error_info}"
                else:
                    assert (
                        not result.command.response
                    ), f"Command has response, but it is not checked in test: {error_info}"
