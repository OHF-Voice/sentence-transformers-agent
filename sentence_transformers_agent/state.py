from dataclasses import dataclass

from .loader import CommandLoader


@dataclass
class AppState:
    loader: CommandLoader
