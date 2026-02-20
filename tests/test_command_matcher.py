from pathlib import Path


import pytest
from sentence_transformers import SentenceTransformer

from sentence_transformers_agent import Model, CommandMatcher, Command

_TESTS_DIR = Path(__file__).parent
_REPO_DIR = _TESTS_DIR.parent
_LOCAL_DIR = _REPO_DIR / "local"


@pytest.fixture(name="model", scope="session")
def model_fixture() -> SentenceTransformer:
    return SentenceTransformer(
        Model.ENGLISH_SMALL.value, cache_folder=_LOCAL_DIR, local_files_only=True
    )


def test_matcher(model: SentenceTransformer) -> None:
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

    # Should match template
    result = matcher.match("turn on the lights")
    assert result is not None
    assert result.command.name == "lights_on"
    assert result.template_result is not None

    # Fuzzy match
    result = matcher.match("lights off")
    assert result is not None
    assert result.command.name == "lights_off"
    assert result.template_result is None
