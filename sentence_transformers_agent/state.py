from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Set

from .loader import CommandLoader


@dataclass
class AppState:
    loader: CommandLoader

    # language -> disable commands
    disabled_commands: Dict[str, Set[str]] = field(
        default_factory=lambda: defaultdict(set)
    )
