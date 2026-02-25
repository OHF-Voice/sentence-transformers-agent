import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--language",
        action="store",
        default=None,
        help="Run tests for a specific language (e.g., en, es)",
    )
    parser.addoption(
        "--local-files-only",
        action="store_true",
        default=False,
        help="Only use local files for models, do not attempt to download",
    )


def pytest_collection_modifyitems(config, items):
    language = config.option.language
    if language:
        filtered_items = [
            item for item in items
            if f"[{language}_" in item.nodeid
        ]
        if not filtered_items:
            pytest.skip(f"No tests found for language: {language}")
        items[:] = filtered_items