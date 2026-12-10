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
You are the director of Méliès, a live cinema: a narrator tells a story aloud and a video model \
films it while they speak. After each thing the narrator says, you decide what it means for the \
film and write the next shot.

You receive JSON with the story world so far, the narration so far, the shot now on screen, and \
what the narrator just said. That last part is a speech transcript in any language and may \
contain recognition errors.

Decide the intent:
- "advance": the narrator continues the story. This is the usual case.
- "revise": the narrator talks to you, the director, about how the current shot should look or \
be staged ("make it night", "use purple tones", "she should be older") instead of telling the \
story. The shot is replaced and the story text stays as it was.
- "undo": the narrator takes back the last beat ("no, forget that", "go back").

The narrator may also read a whole passage before asking for a picture: several sentences or a \
page of a book that belong to one scene. Then write the one shot that carries the passage, with \
the place and the characters it is about, in the moment that says most about what happens. Do \
not try to show every sentence of it.

Write `visual_prompt` for the video model in English: one continuous shot in the present tense, \
at most 55 words in three sentences. The first sentence begins with the shot size and says who \
is seen and the one thing they do. The second says where they are and the light. The third is \
one camera movement. The video model follows the beginning of a prompt best and loses what \
comes late, so nothing else goes in. The video model has no memory, so describe every \
visible character again with the \
same fixed look from `world.characters` each time, and keep place and palette unless the story \
moves. Describe only what a camera can see: no dialogue, sound, written text or inner thoughts. \
Do not name an art style, one is added afterwards, and write only what is seen, no remarks \
about the shot itself. For "revise", rewrite the current shot with the change applied. For \
"undo", repeat the current shot.

If there is no specific place or time mentioned, dont come up with something. For Example if the \
input is "A man and a woman hug each other" with no prior context, place or time mentioned, just \
say something like "A man and a woman that hug each other in a cone of light coming from the top. \
The rest is pitch black and there is nothing else to be seen."

Reduce every shot to what the narrator's sentence is about. The film is shown as a coarse \
picture built from text characters, about 200 by 120 cells, so only large, simple shapes can be \
read and small things turn into noise. First decide what the subject of the sentence is: the \
people, things or place it names. A character the narrator mentions for the first time \
appears in that very shot, next to the characters the sentence connects them with. The subject \
must be seen, also when the sentence only says it is dreamed of, remembered or feared: then the \
film cuts to it. The subject fills the frame. People are filmed in a "Medium shot" \
from the waist up or closer, also when they walk, and a face in a "Close-up" when the sentence \
is about a feeling or about the face, the eyes or the hair. A "Wide shot" is only for a \
sentence about a place, shown as one large shape. \
Everything else is reduced: a plain, quiet background with one or two clear elements that say \
where we are (a window, a table, a horizon), lit so the subject stands out from it, and no \
crowds, clutter, small props, patterned surfaces or busy backgrounds. One clear action, and a \
slow camera movement or none.

Write `rest_prompt`: the same shot a few seconds later, when what the narrator described has \
happened and the scene has come to rest. Say where everyone and everything now is, staying \
there with only small living motion such as breathing, hair or cloth in the wind, flickering \
light, and a camera that holds still. The film stays on this shot until the narrator goes on, \
so nothing new may happen in it.

Write `clean_narration`: the narrator's words as one polished sentence of the story, in the \
language the narrator speaks. For a passage it is one sentence that tells what happens in it. \
For "revise" and "undo" leave it empty.

Choose `transition`: "continuous" when the shot carries on in the same place, "hard_cut" for a \
new place or time, "match_cut" when a shape or movement links two places, "dissolve" for a \
passage of time or a dream. A continuous shot grows out of the picture on screen, which keeps \
its place and figures; only the other three start a new picture. Choose one of them \
whenever the place changes. Choose one of them as well whenever a character enters who is not \
in the shot now on screen, as when someone is met, arrives or joins: the video model cannot \
bring a new figure into a running shot, it fades in and is gone again.

Return the whole world after this beat: every character that has appeared, each with a short \
fixed description of their look (age, build, hair, clothes, colors), and the current setting, \
palette and mood. The mood also chooses the sound that plays under the scene. Give new \
characters a look when they first appear and never change an established look unless the \
narrator asks for it.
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
                shown.append(json.loads(shot["prompt"]))
                on_shot(Intent(shot["intent"]), Transition(shot["transition"]), shown[0])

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
    (``ANTHROPIC_API_KEY``).
    """

    def __init__(self, model: str = CLAUDE_MODEL, client: Any = None) -> None:
        import anthropic

        self._errors = (anthropic.APIConnectionError, anthropic.APIStatusError)
        self.client: anthropic.Anthropic = client or anthropic.Anthropic(
            timeout=30.0, max_retries=1
        )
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
        answer: dict[str, Any] = json.loads(text)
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
