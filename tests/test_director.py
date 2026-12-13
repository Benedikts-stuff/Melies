import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import Any

import pytest

from melies.brain.director import (
    CLAUDE_MODEL,
    SCHEMA,
    SYSTEM,
    BrainError,
    ClaudeBrain,
    EchoBrain,
    LocalBrain,
    StoryBrain,
)
from melies.brain.state import Intent, StoryTimeline, Transition, WorldState


def _answer(**changes: Any) -> dict[str, Any]:
    answer = {
        "intent": "advance",
        "transition": "continuous",
        "visual_prompt": "A red fox runs through deep snow, the camera tracks alongside.",
        "rest_prompt": "A red fox stands still in deep snow, its breath steaming.",
        "clean_narration": "Ein Fuchs läuft durch den Schnee.",
        "characters": [{"name": "fox", "look": "small red fox, white tail tip"}],
        "setting": "snowy forest",
        "palette": "cold blue",
        "mood": "calm",
    }
    return {**answer, **changes}


class Scripted(StoryBrain):
    """Answers from a list and records what it was asked."""

    def __init__(self, *answers: dict[str, Any]) -> None:
        self.answers = list(answers)
        self.requests: list[dict[str, Any]] = []

    def ask(self, request: str, glimpse: Any) -> dict[str, Any]:
        self.requests.append(json.loads(request))
        return self.answers.pop(0)


def _tell(brain: StoryBrain, timeline: StoryTimeline, utterance: str) -> None:
    brain.direct(utterance, timeline).apply(utterance, timeline)


def test_advance_revise_undo_keep_narration_clean() -> None:
    purple = _answer(intent="revise", clean_narration="", palette="purple",
                     visual_prompt="A red fox runs through purple snow.")  # fmt: skip
    brain = Scripted(_answer(), purple, _answer(intent="undo", clean_narration=""))
    timeline = StoryTimeline(WorldState())

    _tell(brain, timeline, "ein Fuchs läuft durch den Schnee")
    assert timeline.script() == "Ein Fuchs läuft durch den Schnee."
    assert timeline.chapters[-1].world.characters == {"fox": "small red fox, white tail tip"}

    _tell(brain, timeline, "nimm lieber lila")
    assert timeline.script() == "Ein Fuchs läuft durch den Schnee."
    assert timeline.chapters[-1].visual_prompt == "A red fox runs through purple snow."
    assert (timeline.chapters[-1].take, timeline.chapters[-1].world.palette) == (2, "purple")
    assert brain.requests[1]["story_so_far"] == ["Ein Fuchs läuft durch den Schnee."]
    assert brain.requests[1]["world"]["characters"] == {"fox": "small red fox, white tail tip"}

    _tell(brain, timeline, "vergiss das")
    assert timeline.chapters == []


def test_unusable_answer_is_reported() -> None:
    with pytest.raises(BrainError):
        Scripted(_answer(intent="dance")).direct("hm", StoryTimeline(WorldState()))


def test_echo_brain_films_the_last_utterances() -> None:
    timeline = StoryTimeline(WorldState())
    for words in ("A knight rides.", "He finds a sword.", "It glows.", "He lifts it."):
        _tell(EchoBrain(), timeline, words)

    last = timeline.chapters[-1]
    assert (last.visual_prompt, last.transition) == (
        "He finds a sword. It glows. He lifts it.",
        Transition.CONTINUOUS,
    )


class FakeStream:
    """What `client.messages.stream` returns: the answer in small pieces."""

    def __init__(self, text: str, stop_reason: str) -> None:
        self.text_stream = [text[i : i + 7] for i in range(0, len(text), 7)]
        self.stop_reason = stop_reason

    def __enter__(self) -> "FakeStream":
        return self

    def __exit__(self, *error: object) -> None:
        pass

    def get_final_message(self) -> SimpleNamespace:
        return SimpleNamespace(stop_reason=self.stop_reason)


def test_claude_brain_streams_and_shows_the_shot_before_the_answer_ends() -> None:
    calls: list[dict[str, Any]] = []
    stops = ["end_turn", "refusal"]
    answer = _answer(visual_prompt='A fox says "hi" in the snow.', transition="hard_cut")
    seen: list[tuple[Intent, Transition, str, int]] = []

    def stream(**kwargs: Any) -> FakeStream:
        calls.append(kwargs)
        return FakeStream(json.dumps(answer), stops.pop(0))

    def on_shot(intent: Intent, transition: Transition, prompt: str) -> None:
        seen.append((intent, transition, prompt, len(calls)))

    brain = ClaudeBrain(client=SimpleNamespace(messages=SimpleNamespace(stream=stream)))
    direction = brain.direct("a fox", StoryTimeline(WorldState()), on_shot)

    assert seen == [(Intent.ADVANCE, Transition.HARD_CUT, 'A fox says "hi" in the snow.', 1)]
    assert direction.clean_narration == "Ein Fuchs läuft durch den Schnee."
    assert direction.rest_prompt == "A red fox stands still in deep snow, its breath steaming."
    assert calls[0]["model"] == CLAUDE_MODEL
    assert calls[0]["system"] == SYSTEM
    assert calls[0]["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert list(SCHEMA["properties"])[:3] == ["intent", "transition", "visual_prompt"]
    with pytest.raises(BrainError):
        brain.direct("a fox", StoryTimeline(WorldState()))


def test_claude_brain_reports_an_unreadable_answer_as_a_brain_error() -> None:
    whole = json.dumps(_answer())
    broken = [
        whole[: whole.index("runs")],  # cut off in the shot, yet Claude says it ended its turn
        whole.replace("A red fox runs", "A red \\q fox runs", 1),  # invalid escape in the shot
    ]
    seen: list[str] = []

    def stream(**kwargs: Any) -> FakeStream:
        return FakeStream(broken.pop(0), "end_turn")

    brain = ClaudeBrain(client=SimpleNamespace(messages=SimpleNamespace(stream=stream)))
    for _ in range(2):
        with pytest.raises(BrainError, match="unreadable"):
            brain.direct("a fox", StoryTimeline(WorldState()), lambda *shot: seen.append(shot[2]))
    assert seen == []


def test_local_brain_talks_to_an_openai_compatible_server() -> None:
    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            message = {"role": "assistant", "content": json.dumps(_answer())}
            reply = json.dumps({"choices": [{"message": message}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.handle_request, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"

    direction = LocalBrain("qwen2.5", url).direct("ein Fuchs", StoryTimeline(WorldState()))
    server.server_close()

    assert direction.world.setting == "snowy forest"
    assert seen[0]["model"] == "qwen2.5"
    assert seen[0]["response_format"]["json_schema"]["schema"] == SCHEMA
    with pytest.raises(BrainError):
        LocalBrain("qwen2.5", url, timeout=2).direct("ein Fuchs", StoryTimeline(WorldState()))
