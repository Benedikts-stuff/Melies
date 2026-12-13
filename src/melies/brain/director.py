"""StoryBrain: turns what the narrator says into the next shot of the film.

Three interchangeable brains: `ClaudeBrain` (Anthropic API), `LocalBrain` (any OpenAI-compatible
server such as Ollama or llama.cpp) and `EchoBrain` (no model, the words themselves are filmed).
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from melies.brain.state import Intent, StoryTimeline, Transition, WorldState

CLAUDE_MODEL = "claude-haiku-5-5"
MEMORY = 6
MOODS = ("calm", "warm", "joyful", "wonder", "melancholy", "tense", "eerie", "dark")

SYSTEM = """\
You are the director of a live film. A narrator tells or reads a story aloud, and a video \
model films it while they speak. For each thing the narrator says, you write the next shot.

Film what was said and nothing else. Do not interpret, embellish or continue the story: no \
events, objects, people, feelings, weather or time of day that the narrator did not mention. \
Everyone and everything the narrator names is in the picture, also a character who appears \
for the first time, and whoever is on screen stays until the story has them leave. The only \
thing you add is each character's look, which the video model needs to draw the same person \
every time. Where no place was mentioned there is none, and the figures stand in a cone of \
light with everything else black. When what was said shows nothing new, such as a thought or \
a question, the current shot stays.

You receive JSON with the story world, the narration so far, the shot now on screen, and what \
the narrator just said. That is a speech transcript in any language and may contain \
recognition errors. It can be several sentences or a page read aloud, which still become one \
shot: the moment that says most about what happens.

`intent`:
- "advance": the narrator goes on with the story. This is the usual case.
- "revise": the narrator tells you how the current shot should look ("make it night", "she \
should be older"). Rewrite the current shot with that change.
- "undo": the narrator takes the last thing back ("no, forget that"). Repeat the current \
shot.

`visual_prompt`: English, present tense, at most 55 words in three plain sentences. First the \
shot size, everyone the narrator names and what happens between them. Then where they are and \
the light. Then one camera movement, or none. The video model follows the start of a prompt \
best and has no memory, so describe every visible character in full in every shot, from their \
first one on, with the same look from `world.characters`. Write only what a camera sees: no \
dialogue, sound, thoughts or written text, and no art style.

The picture is coarse, about 200 by 120 character cells, so keep it simple: the subject large \
in the frame, a plain background with at most two elements, no crowds and no small props. \
People are filmed in a "Medium shot" from the waist up, in a "Close-up" when the sentence is \
about a face, eyes, hair or a feeling. A "Wide shot" is only for a sentence about a place.

`transition`: "continuous" when the shot goes on in the same place with the same figures. A \
running shot cannot change its place or take in a new figure, so choose "hard_cut" whenever \
the place changes or someone appears who is not on screen now. "match_cut" is for two \
pictures linked by a shape or movement, "dissolve" for a passage of time or a dream.

`rest_prompt`: the same shot a few seconds later, when the action is over. Everyone stays \
where they now are, with only small motion such as breathing or cloth in the wind, and the \
camera holds still. The film stays on it until the narrator goes on, so nothing new happens \
in it.

`clean_narration`: the narrator's words as they said them, in their language. Correct \
recognition errors and punctuation and change nothing else. Leave it empty for "revise" and \
"undo".

Return the whole world after this: every character so far with a short fixed look (age, \
build, hair, clothes and their colors), the setting, the palette and the mood. Give a \
character a plain look when they first appear and never change it unless the narrator asks. \
The mood also chooses the sound under the scene.
"""

_TEXT = {"type": "string"}
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": [intent.value for intent in Intent]},
        "transition": {"type": "string", "enum": [cut.value for cut in Transition]},
        "visual_prompt": _TEXT,
        "rest_prompt": _TEXT,
        "clean_narration": _TEXT,
        "characters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": _TEXT, "look": _TEXT},
                "required": ["name", "look"],
                "additionalProperties": False,
            },
        },
        "setting": _TEXT,
        "palette": _TEXT,
        "mood": {"type": "string", "enum": list(MOODS)},
    },
    "required": ["intent", "visual_prompt", "rest_prompt", "transition", "clean_narration",
                 "characters", "setting", "palette", "mood"],
    "additionalProperties": False,
}  # fmt: skip

# The shot comes first in `SCHEMA`, so a streamed answer can be filmed before it is complete.
_SHOT = re.compile(
    r'"intent"\s*:\s*"(?P<intent>\w+)".*?"transition"\s*:\s*"(?P<transition>\w+)".*?'
    r'"visual_prompt"\s*:\s*(?P<prompt>"(?:[^"\\]|\\.)*")',
    re.DOTALL,
)

OnShot = Callable[[Intent, Transition, str], None]


class BrainError(RuntimeError):
    """The model behind a brain could not be reached or gave no usable answer."""


@dataclass(frozen=True)
class Direction:
    """What a brain decided for one utterance."""

    intent: Intent
    clean_narration: str
    visual_prompt: str
    transition: Transition
    world: WorldState
    rest_prompt: str = ""
    """The shot once its action is over: what the film holds while the narrator is silent."""

    def apply(self, utterance: str, timeline: StoryTimeline) -> None:
        """Carries the decision out on `timeline`; REVISE and UNDO never add narration."""
        if self.intent is Intent.UNDO:
            timeline.undo()
        elif self.intent is Intent.REVISE and timeline.chapters:
            timeline.revise(self.visual_prompt, self.world, self.transition)
        else:
            timeline.advance(
                utterance, self.clean_narration, self.visual_prompt, self.transition, self.world
            )


def _current_world(timeline: StoryTimeline) -> WorldState:
    return timeline.chapters[-1].world if timeline.chapters else timeline.initial_checkpoint.world


class StoryBrain:
    """A brain that asks a model for one JSON decision per utterance (see `SCHEMA`)."""

    def direct(
        self, utterance: str, timeline: StoryTimeline, on_shot: OnShot | None = None
    ) -> Direction:
        """Decides what `utterance` means for the film that `timeline` describes.

        `on_shot` is called once with intent, transition and visual prompt as soon as they are
        known, which for a streaming brain is well before the rest of the answer.
        """
        world = _current_world(timeline)
        request = {
            "world": {
                "characters": world.characters,
                "setting": world.setting,
                "palette": world.palette,
                "mood": world.mood,
            },
            "story_so_far": [chapter.clean_narration for chapter in timeline.chapters[-MEMORY:]],
            "current_shot": timeline.chapters[-1].visual_prompt if timeline.chapters else "",
            "narrator_says": utterance,
        }
        shown: list[str] = []

        def glimpse(text: str) -> None:
            shot = _SHOT.search(text)
            known = shot and shot["intent"] in set(Intent) and shot["transition"] in set(Transition)
            if shot and known and on_shot and not shown:
                try:
                    prompt = json.loads(shot["prompt"])
                except ValueError:  # not a valid JSON string; the whole answer is judged later
                    return
                shown.append(prompt)
                on_shot(Intent(shot["intent"]), Transition(shot["transition"]), prompt)

        answer = self.ask(json.dumps(request, ensure_ascii=False), glimpse)
        direction = self._direction(answer, world)
        if on_shot and not shown:
            on_shot(direction.intent, direction.transition, direction.visual_prompt)
        return direction

    @staticmethod
    def _direction(answer: dict[str, Any], world: WorldState) -> Direction:
        try:
            return Direction(
                intent=Intent(answer["intent"]),
                clean_narration=str(answer["clean_narration"]),
                visual_prompt=str(answer["visual_prompt"]),
                transition=Transition(answer["transition"]),
                world=world.evolve(
                    characters={c["name"]: c["look"] for c in answer["characters"]},
                    setting=answer["setting"],
                    palette=answer["palette"],
                    mood=answer["mood"],
                ),
                rest_prompt=str(answer.get("rest_prompt", "")),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise BrainError(f"unusable answer: {error!r}") from error

    def ask(self, request: str, glimpse: Callable[[str], None]) -> dict[str, Any]:
        """Sends `SYSTEM` and `request` to the model and returns its answer, parsed.

        A brain that streams calls `glimpse` with the answer text received so far.
        """
        raise NotImplementedError


class EchoBrain(StoryBrain):
    """No model: every utterance is a new beat, and the last few utterances are the prompt."""

    def direct(
        self, utterance: str, timeline: StoryTimeline, on_shot: OnShot | None = None
    ) -> Direction:
        """Films the narrator's own words."""
        recent = [chapter.utterance for chapter in timeline.chapters[-2:]]
        direction = Direction(
            intent=Intent.ADVANCE,
            clean_narration=utterance,
            visual_prompt=" ".join([*recent, utterance]),
            transition=Transition.CONTINUOUS,
            world=_current_world(timeline),
        )
        if on_shot:
            on_shot(direction.intent, direction.transition, direction.visual_prompt)
        return direction


class ClaudeBrain(StoryBrain):
    """Claude through the Anthropic API.

    Needs ``pip install melies[claude]`` and credentials in the environment
    (``ANTHROPIC_API_KEY``), unless a `client` is passed in.
    """

    def __init__(self, model: str = CLAUDE_MODEL, client: Any = None) -> None:
        self._errors: tuple[type[Exception], ...] = ()
        try:
            import anthropic
        except ImportError:
            if client is None:
                raise
        else:
            self._errors = (anthropic.APIConnectionError, anthropic.APIStatusError)
            client = client or anthropic.Anthropic(timeout=30.0, max_retries=1)
        self.client: Any = client
        self.model = model

    def ask(self, request: str, glimpse: Callable[[str], None]) -> dict[str, Any]:
        """One streamed structured-output request at low effort, so the film reacts quickly."""
        text = ""
        try:
            with self.client.messages.stream(
                model=self.model,
                max_tokens=4000,
                system=SYSTEM,
                messages=[{"role": "user", "content": request}],
                output_config={
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": SCHEMA},
                },
            ) as stream:
                for delta in stream.text_stream:
                    text += delta
                    glimpse(text)
                stopped = stream.get_final_message().stop_reason
        except self._errors as error:
            raise BrainError(f"Claude: {error}") from error

        if stopped != "end_turn":
            raise BrainError(f"Claude stopped with {stopped!r}")
        try:
            answer: dict[str, Any] = json.loads(text)
        except ValueError as error:
            raise BrainError(f"Claude: unreadable answer: {error}") from error
        return answer


class LocalBrain(StoryBrain):
    """A local model behind an OpenAI-compatible server (Ollama, llama.cpp, LM Studio, vLLM)."""

    def __init__(
        self, model: str, base_url: str = "http://127.0.0.1:11434/v1", timeout: float = 60.0
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def ask(self, request: str, glimpse: Callable[[str], None]) -> dict[str, Any]:
        """One chat completion constrained to `SCHEMA` (not streamed, so `glimpse` stays unused)."""
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": request},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "direction", "strict": True, "schema": SCHEMA},
            },
        }
        call = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(call, timeout=self.timeout) as reply:
                content = json.load(reply)["choices"][0]["message"]["content"]
            answer: dict[str, Any] = json.loads(content)
        except (OSError, LookupError, TypeError, ValueError) as error:
            raise BrainError(f"local model at {self.base_url}: {error!r}") from error
        return answer
