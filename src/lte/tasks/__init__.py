"""Task families. Each family is a sequence of change requests against one small Python module.

A task of length L is the first L steps of a family. The agent sees only the current files, its own
NOTES.md and the current instruction, never earlier instructions, so remembering earlier
requirements is part of the task. Many implementations are valid; grading is by rubric items.

Each step carries:
  instruction: what the agent is asked to do at that step
  rubric:      the requirement as a rubric item the judge grades against the final code
  check:       hidden executable check (Python, module imported as ``m``) used as the reference label
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Step:
    instruction: str
    rubric: str
    check: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Family:
    name: str
    module: str
    goal: str
    steps: tuple[Step, ...] = field(default_factory=tuple)

    def task(self, length: int) -> "Task":
        if not 1 <= length <= len(self.steps):
            raise ValueError(f"{self.name} has {len(self.steps)} steps, asked for {length}")
        return Task(self, length)


@dataclass(frozen=True)
class Task:
    family: Family
    length: int

    @property
    def id(self) -> str:
        return f"{self.family.name}-L{self.length}"

    @property
    def steps(self) -> tuple[Step, ...]:
        return self.family.steps[: self.length]


def families() -> dict[str, Family]:
    from . import inventory, ledger, textkit

    return {f.name: f for f in (inventory.FAMILY, textkit.FAMILY, ledger.FAMILY)}
