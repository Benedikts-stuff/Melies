"""Write LongLive prompts the way the live StoryBrain writes them.

Usage: ``uv run python research/story_prompts.py --stories 230 [--out FILE] [--seed 2]``

Claude invents short stories as someone would tell them aloud, sentence by sentence, and the
StoryBrain turns every sentence into a shot, with the same system prompt and running world state
as on stage. The shots (several figures, the things they handle, a consistent cast) are what
picasscii meets live, unlike the one-figure template prompts of `longlive_prompts`.
Needs ``ANTHROPIC_API_KEY``.
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from live_probe import DATA
from longlive_prompts import ACTORS, SETS, STYLE

from melies.brain.director import BrainError, ClaudeBrain
from melies.brain.state import Intent, StoryTimeline, WorldState

KINDS = [
    "a quiet everyday scene",
    "an adventure",
    "a fairy tale",
    "a mystery",
    "a comedy",
    "a ghost story",
    "a journey",
    "a story about friendship",
    "a science fiction tale",
]
SENTENCES = 6
STORYTELLER = f"""\
You improvise a short story aloud, the way a person tells one to a friend: plain spoken \
sentences, one event per sentence, {SENTENCES} sentences. People and creatures do things with \
each other and with objects (they sit at tables, carry lanterns, open doors, hand things over), \
and the story moves through more than one place. Do not describe camera or style."""
SCHEMA = {
    "type": "object",
    "properties": {"sentences": {"type": "array", "items": {"type": "string"}}},
    "required": ["sentences"],
    "additionalProperties": False,
}


def tell(brain: ClaudeBrain, rng: random.Random) -> list[str]:
    """One improvised story as a list of spoken sentences."""
    cast = " and ".join(rng.sample(ACTORS, rng.choice([1, 2, 2, 3])))
    language = rng.choice(["German", "English"])
    seed = f"Tell {rng.choice(KINDS)} in {language} about {cast}, starting {rng.choice(SETS)}."
    response = brain.client.messages.create(
        model=brain.model,
        max_tokens=2000,
        system=STORYTELLER,
        messages=[{"role": "user", "content": seed}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    text = next(block.text for block in response.content if block.type == "text")
    return [str(sentence) for sentence in json.loads(text)["sentences"]]


def shots(seed: int) -> list[str]:
    """The StoryBrain's shots for one story; empty if the API fails on it."""
    brain, timeline, prompts = ClaudeBrain(), StoryTimeline(WorldState()), []
    try:
        for sentence in tell(brain, random.Random(seed)):
            direction = brain.direct(sentence, timeline)
            direction.apply(sentence, timeline)
            if direction.intent is Intent.ADVANCE:
                prompts.append(" ".join(f"{direction.visual_prompt} {STYLE}".split()))
    except (BrainError, *brain._errors, ValueError, StopIteration) as error:
        print(f"story {seed} stopped early: {error!r}"[:200], flush=True)
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stories", type=int, default=230)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--out", type=Path, default=DATA / "story_prompts.txt")
    args = parser.parse_args()

    seeds = range(args.seed * 100_000, args.seed * 100_000 + args.stories)
    with ThreadPoolExecutor(8) as pool:
        prompts = [prompt for story in pool.map(shots, seeds) for prompt in story]
    args.out.write_text("\n".join(prompts) + "\n")
    print(f"{len(prompts)} prompts from {args.stories} stories -> {args.out}")


if __name__ == "__main__":
    main()
