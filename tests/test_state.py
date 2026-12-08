"""Tests for the interactive timeline state."""

import json

import pytest
import torch

from melies.brain.state import (
    Checkpoint,
    StoryTimeline,
    Transition,
    WorldState,
)


def _timeline_with_two_chapters() -> StoryTimeline:
    timeline = StoryTimeline(WorldState(setting="attic", palette="amber"))
    first = timeline.advance(
        "a line",
        "Once, in the attic.",
        "attic, dusk",
        Transition.DISSOLVE,
        WorldState(setting="attic"),
    )
    timeline.close_chapter(Checkpoint.capture(first.world, torch.ones(2, 2)))
    timeline.advance(
        "a line",
        "She opened the door.",
        "door, candlelight",
        Transition.HARD_CUT,
        WorldState(setting="attic door"),
    )
    return timeline


def test_advance_chains_start_to_previous_tail() -> None:
    timeline = _timeline_with_two_chapters()

    first, second = timeline.chapters

    assert first.start == timeline.initial_checkpoint
    assert second.start is first.tail
    assert second.start is not None
    assert second.start.tail_latents is not None
    assert second.start.tail_latents.equal(torch.ones(2, 2))


def test_revise_keeps_narration_bumps_take_keeps_start_clears_tail_and_frames() -> None:
    timeline = _timeline_with_two_chapters()
    timeline.record_frames(10)
    timeline.record_frames(4, ambient=True)
    timeline.close_chapter(Checkpoint.capture(timeline.chapters[-1].world, torch.zeros(2)))
    old = timeline.chapters[-1]

    revised = timeline.revise("purple lighting", WorldState(setting="attic door", palette="violet"))

    assert revised.utterance == old.utterance
    assert revised.clean_narration == old.clean_narration
    assert revised.take == old.take + 1
    assert revised.start is old.start
    assert revised.tail is None
    assert revised.frame_count == 0
    assert revised.ambient_frame_count == 0
    assert revised.transition == old.transition


def test_revise_on_empty_timeline_raises() -> None:
    timeline = StoryTimeline(WorldState())

    with pytest.raises(ValueError):
        timeline.revise("something", WorldState())


def test_undo_pops_and_resume_point_falls_back() -> None:
    timeline = _timeline_with_two_chapters()
    first_tail = timeline.chapters[0].tail

    popped = timeline.undo()

    assert popped is not None
    assert timeline.chapters[0].tail is first_tail
    assert timeline.resume_point() is first_tail

    timeline.undo()

    assert timeline.chapters == []
    assert timeline.undo() is None
    assert timeline.resume_point() is timeline.initial_checkpoint


def test_evolve_merges_characters() -> None:
    base = WorldState(characters={"ana": "tall, red scarf"})
    merged = base.evolve(characters={"ben": "short, blue coat"}, mood="calm")

    assert merged.characters == {"ana": "tall, red scarf", "ben": "short, blue coat"}
    assert merged.mood == "calm"
    assert base.characters == {"ana": "tall, red scarf"}


def test_cut_lengths_trims_ambient_frames() -> None:
    timeline = _timeline_with_two_chapters()
    timeline.record_frames(10)
    timeline.record_frames(8, ambient=True)

    assert timeline.cut_lengths(5) == [0, 15]
    assert timeline.cut_lengths(10) == [0, 18]


def test_dict_roundtrip_via_json() -> None:
    timeline = _timeline_with_two_chapters()

    loaded = StoryTimeline.from_dict(json.loads(json.dumps(timeline.to_dict())))

    assert loaded.initial_checkpoint.world == timeline.initial_checkpoint.world
    assert len(loaded.chapters) == len(timeline.chapters)
    for original, restored in zip(loaded.chapters, timeline.chapters, strict=True):
        assert restored.utterance == original.utterance
        assert restored.clean_narration == original.clean_narration
        assert restored.visual_prompt == original.visual_prompt
        assert restored.transition == original.transition
        assert restored.world == original.world
        assert restored.start.world == original.start.world
        assert restored.frame_count == original.frame_count
        assert restored.ambient_frame_count == original.ambient_frame_count
        assert restored.take == original.take


def test_checkpoint_capture_copies_to_cpu() -> None:
    latents = torch.ones(3, 3)
    checkpoint = Checkpoint.capture(WorldState(), latents)

    assert checkpoint.tail_latents is not None
    assert checkpoint.tail_latents.device.type == "cpu"

    latents.fill_(7.0)

    assert checkpoint.tail_latents.equal(torch.ones(3, 3))
