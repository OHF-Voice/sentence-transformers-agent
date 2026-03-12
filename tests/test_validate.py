import json
from pathlib import Path

import voluptuous as vol
from voluptuous.humanize import validate_with_humanized_errors
from yaml import safe_load

_TESTS_DIR = Path(__file__).parent
_REPO_DIR = _TESTS_DIR.parent
_COMMANDS_DIR = _REPO_DIR / "commands"

non_empty_str = vol.All(str, vol.Strip, vol.Length(min=1))


def is_json_serializable(value):
    try:
        json.dumps(value)
    except (TypeError, ValueError) as err:
        raise vol.Invalid("Value is not JSON serializable") from err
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
                        vol.Optional("before_intent"): bool,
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


def test_validate() -> None:
    for lang_commands_dir in _COMMANDS_DIR.iterdir():
        if not lang_commands_dir.is_dir():
            continue

        for command_path in lang_commands_dir.glob("*.yaml"):
            with open(command_path, "r", encoding="utf-8") as command_file:
                command_dict = safe_load(command_file)

            expected_name = command_path.stem
            actual_name = command_dict.get("name")
            if actual_name != expected_name:
                raise ValueError(
                    f"File '{command_path}' has name '{actual_name}', expected '{expected_name}'"
                )

            try:
                validate_with_humanized_errors(command_dict, COMMAND_SCHEMA)  # type: ignore[arg-type]
            except vol.Error as err:
                raise ValueError(command_path) from err
