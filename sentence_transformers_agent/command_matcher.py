from dataclasses import dataclass
from typing import Optional, List, Dict, Any

import numpy as np
from sentence_transformers import SentenceTransformer
from hassil import recognize_best, RecognizeResult
from hassil.intents import Intents, Intent, IntentData

_THRESHOLD = 0.85


@dataclass
class Command:
    language: str
    name: str
    examples: Optional[List[str]] = None
    description: Optional[str] = None
    templates: Optional[Intents] = None
    response: Optional[str] = None

    def add_templates(self, sentences: List[str]) -> "Command":
        self.templates = Intents(
            language=self.language,
            intents={
                self.name: Intent(
                    name=self.name, data=[IntentData(sentence_texts=sentences)]
                )
            },
        )
        return self

    @staticmethod
    def from_dict(command_dict: Dict[str, Any]) -> "Command":
        command = Command(
            language=command_dict["language"],
            name=command_dict["name"],
            description=command_dict.get("description"),
            examples=command_dict.get("examples"),
            response=command_dict.get("response"),
        )

        templates_dict = command_dict.get("templates")
        if templates_dict:
            templates_outer_dict = dict(templates_dict)
            templates_data = templates_outer_dict.pop("data")
            command.templates = Intents.from_dict(
                {
                    "language": command.language,
                    "intents": {"Command": {"data": templates_data}},
                    **templates_outer_dict,
                }
            )

        return command


@dataclass
class CommandMatch:
    command: Command
    data: Optional[Dict[str, Any]] = None
    template_result: Optional[RecognizeResult] = None


class CommandMatcher:
    def __init__(self, model: SentenceTransformer) -> None:
        self.model = model
        self.all_commands: List[Command] = []
        self.centroid_commands: List[Command] = []
        self.centroids: Optional[np.ndarray] = None

    def add(self, command: Command) -> None:
        if (not command.examples) and (not command.templates):
            raise ValueError("Invalid command")

        self.all_commands.append(command)

        if command.examples:
            # Encode all examples for this command
            # normalize_embeddings=True gives unit vectors out of the box,
            # but we'll L2-normalize again after averaging just to be safe.
            emb = self.model.encode(
                command.examples,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            # Average to get a centroid for the command
            centroid = emb.mean(axis=0, keepdims=True)
            centroid = l2_normalize(centroid)  # re-normalize after averaging

            # Must match 1-to-1 with self.centroids
            self.centroid_commands.append(command)

            if self.centroids is None:
                self.centroids = centroid
            else:
                self.centroids = np.vstack((self.centroids, centroid[0]))

    def match(self, text: str, threshold: float = _THRESHOLD) -> Optional[CommandMatch]:
        if not self.all_commands:
            return None  # no commands

        # Check for template match first
        for command in self.all_commands:
            if not command.templates:
                continue

            intent_result = recognize_best(text, command.templates)
            if intent_result is not None:
                return CommandMatch(
                    command,
                    data={e.name: e.value for e in intent_result.entities_list},
                    template_result=intent_result,
                )

        if self.centroids is None:
            return None  # no fuzzy commands

        # Encode query
        q = self.model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )  # shape (1, dim)

        # Cosine similarity = dot product since vectors are normalized
        # intent_centroids: (N, dim), q.T: (dim, 1) → sims: (N, 1)

        sims = (self.centroids @ q.T).squeeze(-1)  # shape (N,)
        order = np.argsort(-sims)  # descending
        best_idx = order[0]
        best_score = float(sims[best_idx])
        if best_score < threshold:
            # Below threshold
            return None

        best_command = self.centroid_commands[best_idx]

        return CommandMatch(best_command)


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)
