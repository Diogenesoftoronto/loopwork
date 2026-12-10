"""One decision example = evidence (`state`) + typed questions with answers we know for sure.

The layout mirrors the `/v1/systemone` wire protocol that our teacher clients, jev-code and
jevgrep already speak (`state` + `questions` of type `choice`, `noul`, `score`), so a generated
example can be sent to any decision model unchanged (`DecisionExample.wire`) and scored against
`Question.answer` / `Question.target`.

No label in this package comes from a model. Every answer is computed: by executing generated code,
by solving a generated problem, or by reading off the probability of a generative process we drew
ourselves (`target`, a soft label for calibration).

Stdlib only: this module is imported inside the Halo image as well as locally.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

QuestionType = Literal["choice", "noul", "score"]
Split = Literal["train", "test"]

CANNOT_TELL = "cannot_tell"
CANNOT_TELL_TEXT = "The evidence given is not enough to decide."
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(slots=True, frozen=True)
class Question:
    """One typed question.

    - `choice`: `criteria` maps option key -> description; `answer` is the correct key.
      `target`, when set, is the exact probability of each key (sums to 1).
    - `noul`: a yes/no probability question; `answer` is 1.0 (yes) or 0.0 (no) and `target`, when
      set, is the exact probability of yes.
    - `score`: `criteria` is an ordered rubric; `answer` is a float in [0, 1].
    """

    id: str
    type: QuestionType
    instructions: str
    answer: str | float
    criteria: dict[str, str] | list[str] | None = None
    target: dict[str, float] | float | None = None

    def wire(self) -> dict[str, Any]:
        q: dict[str, Any] = {"type": self.type, "instructions": self.instructions}
        if self.criteria is not None:
            q["criteria"] = dict(self.criteria) if isinstance(self.criteria, dict) else list(self.criteria)
        return q


@dataclass(slots=True, frozen=True)
class DecisionExample:
    id: str
    family: str
    task: str
    state: str
    questions: tuple[Question, ...]
    difficulty: int
    group: str  # everything generated from one source (codebase, table, series) shares a group
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def split(self) -> Split:
        """By group hash, unless pinned in `meta["split"]` (replayed training items stay in train)."""
        pinned = self.meta.get("split")
        return pinned if pinned in ("train", "test") else split_of(self.group)

    def wire(self) -> dict[str, Any]:
        """The `/v1/systemone` request body (without `model`)."""
        return {"state": self.state, "questions": {q.id: q.wire() for q in self.questions}}

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, line: str) -> DecisionExample:
        d = json.loads(line)
        d["questions"] = tuple(Question(**q) for q in d["questions"])
        return cls(**d)

    def choice_items(self) -> list[tuple[str, tuple[str, ...], int, tuple[float, ...] | None]]:
        """Each choice question as (prompt, option texts, gold index, soft target or None).

        This is the shape the CLM decision heads train on (`loopwork.clm.inkling.ChoiceItem`).
        """
        out = []
        for q in self.questions:
            if q.type != "choice" or not isinstance(q.criteria, dict):
                continue
            keys = list(q.criteria)
            texts = tuple(f"{k}: {v}" for k, v in q.criteria.items())
            soft = tuple(float(q.target.get(k, 0.0)) for k in keys) if isinstance(q.target, Mapping) else None
            out.append((f"{self.state}\n\nQUESTION: {q.instructions}", texts, keys.index(str(q.answer)), soft))
        return out

    def render(self, question: Question) -> tuple[str, str]:
        """Plain-text (prompt, completion) for SFT on a text model; choice options get letters."""
        head = f"{self.state}\n\nQUESTION: {question.instructions}\n"
        if question.type == "choice" and isinstance(question.criteria, dict):
            keys = list(question.criteria)
            opts = "\n".join(f"{LETTERS[i]}. {question.criteria[k]}" for i, k in enumerate(keys))
            return f"{head}{opts}\nAnswer with one letter.", LETTERS[keys.index(str(question.answer))]
        if question.type == "noul":
            return f"{head}Answer yes or no.", "yes" if float(question.answer) >= 0.5 else "no"
        return f"{head}Answer with a number between 0 and 1.", f"{float(question.answer):.2f}"


def split_of(group: str, test_frac: float = 0.1) -> Split:
    """Deterministic split by group hash, so no codebase/table/series is in both splits."""
    h = int.from_bytes(hashlib.sha256(f"loopwork-data-v1:{group}".encode()).digest()[:8], "big")
    return "test" if h / 2**64 < test_frac else "train"


def stable_id(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


def options_with_cannot_tell(options: Mapping[str, str], *, include: bool) -> dict[str, str]:
    return {**options, CANNOT_TELL: CANNOT_TELL_TEXT} if include else dict(options)
