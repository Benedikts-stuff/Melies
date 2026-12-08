"""Interactive timeline state: world state, checkpoints and story chapters."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

import torch


class Intent(StrEnum):
    """Conversational intents routed by the StoryBrain."""

    ADVANCE = "advance"
    REVISE = "revise"
    UNDO = "undo"


class Transition(StrEnum):
    """Film transition between two chapters."""

    CONTINUOUS = "continuous"
    HARD_CUT = "hard_cut"
    MATCH_CUT = "match_cut"
    DISSOLVE = "dissolve"


@dataclass(frozen=True)
class WorldState:
    """Immutable snapshot of the story world."""

    characters: dict[str, str] = field(default_factory=dict)
    setting: str = ""
    palette: str = ""
    mood: str = ""

    def evolve(self, **changes: Any) -> WorldState:
        """Return a new state with the given fields applied.

        Character dicts are merged into the existing ones instead of
        replaced, so partial updates never drop previously locked
        characters.
        """
        if "characters" in changes:
            merged = dict(self.characters)
            merged.update(changes.pop("characters"))
            changes["characters"] = merged
        return replace(self, **changes)


@dataclass(frozen=True)
class Checkpoint:
    """Rollback point: a world state and its tail latents."""

    world: WorldState
    tail_latents: torch.Tensor | None = None

    @classmethod
    def capture(cls, world: WorldState, latents: torch.Tensor) -> Checkpoint:
        """Store a detached CPU copy of the given latents."""
        return cls(world=world, tail_latents=latents.detach().to("cpu", copy=True))


@dataclass
class StoryChapter:
    """One chapter of the interactive timeline."""

    utterance: str
    clean_narration: str
    visual_prompt: str
    transition: Transition
    start: Checkpoint
    world: WorldState
    tail: Checkpoint | None = None
    frame_count: int = 0
    ambient_frame_count: int = 0
    take: int = 1


class StoryTimeline:
    """Ordered chapters with rollback-safe ADVANCE / REVISE / UNDO."""

    def __init__(self, world: WorldState) -> None:
        self.initial_checkpoint = Checkpoint(world=world)
        self.chapters: list[StoryChapter] = []

    def resume_point(self) -> Checkpoint:
        """Last chapter's tail if set, else its start, else the initial state."""
        if not self.chapters:
            return self.initial_checkpoint
        last = self.chapters[-1]
        return last.tail if last.tail is not None else last.start

    def advance(
        self,
        utterance: str,
        clean_narration: str,
        visual_prompt: str,
        transition: Transition,
        world: WorldState,
    ) -> StoryChapter:
        """Append a new chapter starting at the current resume point."""
        chapter = StoryChapter(
            utterance=utterance,
            clean_narration=clean_narration,
            visual_prompt=visual_prompt,
            transition=transition,
            start=self.resume_point(),
            world=world,
        )
        self.chapters.append(chapter)
        return chapter

    def revise(
        self,
        visual_prompt: str,
        world: WorldState,
        transition: Transition | None = None,
    ) -> StoryChapter:
        """Replace the last chapter's take without touching narration.

        The utterance and clean_narration are kept verbatim so meta
        commands like "use purple instead" never leak into narration.
        """
        if not self.chapters:
            raise ValueError("cannot revise an empty timeline")
        last = self.chapters[-1]
        take = StoryChapter(
            utterance=last.utterance,
            clean_narration=last.clean_narration,
            visual_prompt=visual_prompt,
            transition=transition if transition is not None else last.transition,
            start=last.start,
            world=world,
            tail=None,
            frame_count=0,
            ambient_frame_count=0,
            take=last.take + 1,
        )
        self.chapters[-1] = take
        return take

    def undo(self) -> StoryChapter | None:
        """Pop and return the last chapter, if any."""
        return self.chapters.pop() if self.chapters else None

    def record_frames(self, n: int, ambient: bool = False) -> None:
        """Add rendered frames to the last chapter's counters."""
        last = self.chapters[-1]
        if ambient:
            last.ambient_frame_count += n
        else:
            last.frame_count += n

    def close_chapter(self, tail: Checkpoint) -> None:
        """Set the last chapter's tail checkpoint."""
        self.chapters[-1].tail = tail

    def script(self) -> str:
        """All clean narration lines, paragraph-separated."""
        return "\n\n".join(chapter.clean_narration for chapter in self.chapters)

    def cut_lengths(self, max_ambient_frames: int) -> list[int]:
        """Per-chapter frame counts with ambient frames trimmed."""
        return [
            chapter.frame_count + min(chapter.ambient_frame_count, max_ambient_frames)
            for chapter in self.chapters
        ]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict of everything except latents (dropped)."""
        return {
            "initial_world": _world_to_dict(self.initial_checkpoint.world),
            "chapters": [_chapter_to_dict(chapter) for chapter in self.chapters],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StoryTimeline:
        """Rebuild a timeline from :meth:`to_dict`; latents load as None."""
        timeline = cls(_world_from_dict(data["initial_world"]))
        for chapter in data["chapters"]:
            timeline.chapters.append(
                StoryChapter(
                    utterance=chapter["utterance"],
                    clean_narration=chapter["clean_narration"],
                    visual_prompt=chapter["visual_prompt"],
                    transition=Transition(chapter["transition"]),
                    start=_checkpoint_from_dict(chapter["start"]),
                    world=_world_from_dict(chapter["world"]),
                    tail=_checkpoint_from_dict(chapter["tail"]) if chapter["tail"] else None,
                    frame_count=chapter["frame_count"],
                    ambient_frame_count=chapter["ambient_frame_count"],
                    take=chapter["take"],
                )
            )
        return timeline


def _world_to_dict(world: WorldState) -> dict[str, Any]:
    return {
        "characters": dict(world.characters),
        "setting": world.setting,
        "palette": world.palette,
        "mood": world.mood,
    }


def _world_from_dict(data: dict[str, Any]) -> WorldState:
    return WorldState(
        characters=dict(data["characters"]),
        setting=data["setting"],
        palette=data["palette"],
        mood=data["mood"],
    )


def _checkpoint_to_dict(checkpoint: Checkpoint) -> dict[str, Any]:
    return {"world": _world_to_dict(checkpoint.world)}


def _checkpoint_from_dict(data: dict[str, Any]) -> Checkpoint:
    return Checkpoint(world=_world_from_dict(data["world"]), tail_latents=None)


def _chapter_to_dict(chapter: StoryChapter) -> dict[str, Any]:
    return {
        "utterance": chapter.utterance,
        "clean_narration": chapter.clean_narration,
        "visual_prompt": chapter.visual_prompt,
        "transition": chapter.transition.value,
        "start": _checkpoint_to_dict(chapter.start),
        "world": _world_to_dict(chapter.world),
        "tail": _checkpoint_to_dict(chapter.tail) if chapter.tail is not None else None,
        "frame_count": chapter.frame_count,
        "ambient_frame_count": chapter.ambient_frame_count,
        "take": chapter.take,
    }
