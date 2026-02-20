from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


import pytest
from yaml import safe_load
from sentence_transformers import SentenceTransformer
from jinja2 import BaseLoader, Environment, StrictUndefined

from sentence_transformers_agent import Model, CommandMatcher, Command

_TESTS_DIR = Path(__file__).parent
_REPO_DIR = _TESTS_DIR.parent
_COMMANDS_DIR = _REPO_DIR / "commands"
_LOCAL_DIR = _REPO_DIR / "local"

_TEST_DATETIME = datetime(year=2013, month=9, day=17, hour=1, minute=2)


@pytest.fixture(name="model", scope="session")
def model_fixture() -> SentenceTransformer:
    return SentenceTransformer(
        Model.ENGLISH_SMALL.value, cache_folder=_LOCAL_DIR, local_files_only=True
    )


@pytest.fixture(name="env", scope="session")
def env_fixture() -> Environment:
    return Environment(loader=BaseLoader(), undefined=StrictUndefined)


def render_response(response: str, env: Environment) -> str:
    return env.from_string(response).render(now=lambda: _TEST_DATETIME)


def test_commands(model: SentenceTransformer, env: Environment) -> None:
    language = "en"
    matcher = CommandMatcher(model)

    lang_commands_dir = _COMMANDS_DIR / language
    all_command_tests: Dict[str, List[Dict[str, Any]]] = {}

    for command_path in lang_commands_dir.glob("*.yaml"):
        with open(command_path, "r", encoding="utf-8") as command_file:
            command_dict = safe_load(command_file)

        command = Command.from_dict(command_dict)
        matcher.add(command)

        all_command_tests[command.name] = command_dict["tests"]

    for command_name, command_tests in all_command_tests.items():
        for command_test in command_tests:
            expected_response = command_test.get("response")
            for test_sentence in command_test["sentences"]:
                result = matcher.match(test_sentence)
                assert result is not None, test_sentence
                assert result.command.name == command_name

                if expected_response:
                    assert result.command.response
                    actual_response = render_response(result.command.response, env)
                    assert expected_response == actual_response
