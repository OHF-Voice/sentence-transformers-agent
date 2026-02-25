import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


import pytest
import voluptuous as vol
from yaml import safe_load
from sentence_transformers import SentenceTransformer
from jinja2 import BaseLoader, Environment, StrictUndefined
from voluptuous.humanize import validate_with_humanized_errors

from sentence_transformers_agent import Model, CommandMatcher, Command

_TESTS_DIR = Path(__file__).parent
_REPO_DIR = _TESTS_DIR.parent
_COMMANDS_DIR = _REPO_DIR / "commands"
_LOCAL_DIR = _REPO_DIR / "local"

_TEST_DATETIME = datetime(year=2013, month=9, day=17, hour=1, minute=2)

non_empty_str = vol.All(str, vol.Strip, vol.Length(min=1))


def is_json_serializable(value):
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        raise vol.Invalid("Value is not JSON serializable")
    return value


def _require_templates_or_examples_and_matching_tests(cmd: dict) -> dict:
    has_templates = "templates" in cmd
    has_examples = "examples" in cmd

    if not (has_templates or has_examples):
        raise vol.Invalid("At least one of 'templates' or 'examples' must be present.")

    tests = cmd.get("tests") or {}
    tests_has_templates = "templates" in tests
    tests_has_examples = "examples" in tests

    missing_in_tests = []
    if has_templates and not tests_has_templates:
        missing_in_tests.append("templates")
    if has_examples and not tests_has_examples:
        missing_in_tests.append("examples")

    if missing_in_tests:
        raise vol.Invalid(
            f"'tests' must include the same section(s) as the command: missing {missing_in_tests}"
        )

    return cmd


COMMAND_SCHEMA = vol.All(
    vol.Schema(
        {
            vol.Required("language"): non_empty_str,
            vol.Required("name"): non_empty_str,
            vol.Required("description"): non_empty_str,
            vol.Optional("enabled"): bool,
            vol.Optional("templates"): {
                vol.Required("data"): [
                    {
                        vol.Required("sentences"): vol.All(
                            [non_empty_str], vol.Length(min=1)
                        )
                    }
                ],
                vol.Optional("expansion_rules"): {
                    # rule name
                    str: non_empty_str
                },
                vol.Optional("lists"): {
                    # list name
                    str: vol.Any(
                        {
                            # Fixed values
                            vol.Required("values"): [
                                vol.Any(
                                    vol.All(non_empty_str),
                                    {
                                        vol.Required("in"): vol.All(non_empty_str),
                                        vol.Required("out"): vol.Any(str, int),
                                    },
                                )
                            ]
                        },
                        {
                            # Range of numbers
                            vol.Required("range"): {
                                vol.Required("from"): int,
                                vol.Required("to"): int,
                            }
                        },
                        {
                            # Wildcard
                            vol.Required("wildcard"): bool
                        },
                    )
                },
            },
            vol.Optional("examples"): vol.All([non_empty_str], vol.Length(min=1)),
            vol.Optional("extractors"): vol.All(
                [
                    vol.Any(
                        non_empty_str,
                        {
                            vol.Required("name"): non_empty_str,
                            vol.Optional("slot"): non_empty_str,
                        },
                    )
                ],
                vol.Length(min=1),
            ),
            vol.Optional("checks"): vol.All(
                [
                    {
                        vol.Required("name"): non_empty_str,
                        vol.Required("check"): non_empty_str,
                        vol.Required("fail_response"): non_empty_str,
                    }
                ],
                vol.Length(1),
            ),
            vol.Optional("actions"): vol.All(
                [
                    {
                        vol.Required("action"): non_empty_str,
                        vol.Optional("target"): {
                            vol.Optional("entity_id"): vol.Any(
                                non_empty_str,
                                vol.All([non_empty_str], vol.Length(min=1)),
                            ),
                            vol.Optional("area_id"): vol.Any(
                                non_empty_str,
                                vol.All([non_empty_str], vol.Length(min=1)),
                            ),
                            vol.Optional("floor_id"): vol.Any(
                                non_empty_str,
                                vol.All([non_empty_str], vol.Length(min=1)),
                            ),
                        },
                        vol.Optional("data"): is_json_serializable,
                        vol.Optional("response_variable"): non_empty_str,
                    }
                ],
                vol.Length(min=1),
            ),
            vol.Optional("response"): non_empty_str,
            vol.Required("tests"): {
                vol.Optional("templates"): [
                    {
                        vol.Required("sentences"): vol.All(
                            [non_empty_str], vol.Length(min=1)
                        ),
                        vol.Optional("response"): non_empty_str,
                        vol.Optional("slots"): {
                            # slot name
                            str: vol.Any(str, int)
                        },
                    }
                ],
                vol.Optional("examples"): [
                    {
                        vol.Required("sentences"): vol.All(
                            [non_empty_str], vol.Length(min=1)
                        ),
                        vol.Optional("response"): non_empty_str,
                        vol.Optional("slots"): {
                            # slot name
                            str: vol.Any(str, int)
                        },
                    }
                ],
            },
        },
        extra=vol.PREVENT_EXTRA,
    ),
    _require_templates_or_examples_and_matching_tests,
)


@pytest.fixture(name="en_model", scope="session")
def en_model_fixture() -> SentenceTransformer:
    return SentenceTransformer(
        Model.ENGLISH.value, cache_folder=str(_LOCAL_DIR), local_files_only=True
    )


@pytest.fixture(name="multilingual_model", scope="session")
def multilingual_model_fixture() -> SentenceTransformer:
    return SentenceTransformer(
        Model.MULTILINGUAL.value, cache_folder=str(_LOCAL_DIR), local_files_only=True
    )


@pytest.fixture(name="env", scope="session")
def env_fixture() -> Environment:
    return Environment(loader=BaseLoader(), undefined=StrictUndefined)


def render_response(
    response: str, env: Environment, variables: Optional[Dict[str, Any]] = None
) -> str:
    if variables is None:
        variables = {}

    # Fixed datetime for testing
    variables["now"] = lambda: _TEST_DATETIME

    return env.from_string(response).render(**variables).strip()


def test_validate() -> None:
    for lang_commands_dir in _COMMANDS_DIR.iterdir():
        if not lang_commands_dir.is_dir:
            continue

        for command_path in lang_commands_dir.glob("*.yaml"):
            with open(command_path, "r", encoding="utf-8") as command_file:
                command_dict = safe_load(command_file)

            try:
                validate_with_humanized_errors(command_dict, COMMAND_SCHEMA)
            except vol.Error as err:
                raise ValueError(command_path) from err


def test_commands(
    en_model: SentenceTransformer,
    multilingual_model: SentenceTransformer,
    env: Environment,
) -> None:
    for lang_commands_dir in _COMMANDS_DIR.iterdir():
        if not lang_commands_dir.is_dir:
            continue

        language = lang_commands_dir.name
        if language == "en":
            model = en_model
        else:
            model = multilingual_model

        matcher = CommandMatcher(model)
        all_command_tests: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

        for command_path in lang_commands_dir.glob("*.yaml"):
            with open(command_path, "r", encoding="utf-8") as command_file:
                command_dict = safe_load(command_file)

            command = Command.from_dict(command_dict)
            matcher.add(command)

            all_command_tests[command.name] = command_dict["tests"]

        for command_name, command_tests in all_command_tests.items():
            for test_type, type_tests in command_tests.items():
                for command_test in type_tests:
                    expected_response = command_test.get("response")
                    expected_slots = command_test.get("slots")

                    for test_sentence in command_test["sentences"]:
                        error_info = f"test_sentence={test_sentence}, test_type={test_type}, command_name={command_name}, language={language}"

                        result = matcher.match(test_sentence)
                        assert (
                            result is not None
                        ), f"Command not recognized: {error_info}"
                        assert (
                            result.command.name == command_name
                        ), f"Wrong command recognized. Expected {command_name}, got {result.command.name}: {error_info}"

                        # Check strict vs. fuzzy
                        if test_type == "templates":
                            assert (
                                result.template_result is not None
                            ), f"Expected template match, got examples: {error_info}"
                        elif test_type == "examples":
                            assert (
                                result.template_result is None
                            ), f"Expected examples match, got template: {error_info}"

                        # Check slots
                        actual_slots = result.data or {}
                        if expected_slots:
                            assert (
                                actual_slots
                            ), f"Expected slots, but got none: {error_info}"
                            assert (
                                expected_slots == actual_slots
                            ), f"Slots don't match: {error_info}"
                        else:
                            assert (
                                not result.data
                            ), f"Command has slots, but they are not checked in test: {error_info}"

                        # Check response.
                        # This is checked after slots because the response may use them.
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
