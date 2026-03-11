import json
from typing import Any, Iterator

from jinja2 import BaseLoader, ChainableUndefined, Environment
from jinja2.nativetypes import NativeEnvironment


class FalsyUndefined(ChainableUndefined):
    """
    Jinja undefined that is:
    - falsy
    - stringifies to ""
    - chainable (foo.bar.baz is safe)
    - JSON serializable as null
    """

    # Falsy in conditionals
    def __bool__(self) -> bool:
        return False

    # Render as empty string in templates
    def __str__(self) -> str:
        return ""

    def __repr__(self) -> str:
        return ""

    # Safe iteration
    def __iter__(self) -> Iterator[Any]:
        return iter(())

    def __len__(self) -> int:
        return 0

    # Make JSON treat this as None
    def __json__(self) -> None:
        return None


def get_environment() -> Environment:
    return NativeEnvironment(loader=BaseLoader(), undefined=FalsyUndefined)


def json_dumps(data: Any) -> Any:
    return json.dumps(data, default=json_default)


def json_default(obj: Any) -> Any:
    if hasattr(obj, "__json__"):
        return obj.__json__()
    raise TypeError(f"{type(obj)} not serializable")


def is_template_string(maybe_template: str) -> bool:
    """Check if the input is a Jinja2 template."""
    return "{" in maybe_template and (
        "{%" in maybe_template or "{{" in maybe_template or "{#" in maybe_template
    )


def normalize_language(language: str) -> str:
    # en_US -> en-us
    return language.lower().replace("_", "-")
