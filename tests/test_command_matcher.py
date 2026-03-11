from pathlib import Path

import pytest
from sentence_transformers import SentenceTransformer

from sentence_transformers_agent import (
    Command,
    CommandMatcher,
    CommandMatchFailure,
    Model,
)

_TESTS_DIR = Path(__file__).parent
_REPO_DIR = _TESTS_DIR.parent
_LOCAL_DIR = _REPO_DIR / "local"


@pytest.fixture(name="model", scope="session")
def model_fixture(pytestconfig) -> SentenceTransformer:
    return SentenceTransformer(
        Model.ENGLISH.value,
        cache_folder=str(_LOCAL_DIR),
        local_files_only=pytestconfig.option.local_files_only,
    )


@pytest.fixture(name="matcher", scope="session")
def matcher_fixture(model: SentenceTransformer) -> CommandMatcher:
    matcher = CommandMatcher(model)
    matcher.add(
        Command(
            language="en", name="lights_on", examples=["turn on the lights"]
        ).add_templates(["turn on [the] lights"]),
    )
    matcher.add(
        Command(
            language="en", name="lights_off", examples=["turn off the lights"]
        ).add_templates(["turn off [the] lights"]),
    )

    return matcher


def test_template_match(matcher: CommandMatcher) -> None:
    result = matcher.match("turn on the lights")
    assert not isinstance(result, CommandMatchFailure)
    assert result.command.name == "lights_on"
    assert result.template_result is not None


def test_fuzzy_match(matcher: CommandMatcher) -> None:
    result = matcher.match("lights off")
    assert not isinstance(result, CommandMatchFailure)
    assert result.command.name == "lights_off"
    assert result.template_result is None


def test_no_match(matcher: CommandMatcher) -> None:
    result = matcher.match("this shouldn't match anything")
    assert isinstance(result, CommandMatchFailure)
