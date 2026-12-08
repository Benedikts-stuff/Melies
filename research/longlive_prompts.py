"""Write diverse LongLive prompts in Méliès' locked cinematic anime style.

Usage: ``uv run research/longlive_prompts.py [--count 300]`` -> ``$MELIES_DATA/prompts.txt``
"""

import argparse
import os
import random
from pathlib import Path

STYLE = (
    "High-end 2D anime film art in the style of Makoto Shinkai and Satoshi Kon, clean contour "
    "lines, rich cel-shaded surfaces, luminous atmospheric lighting. Cinematic medium "
    "three-quarter shot, the main figure prominent and filling about 60 percent of the frame "
    "height."
)

ACTORS = [
    "a young woman in her thirties with a dark bob haircut",
    "an elderly man with a grey beard and a wool coat",
    "a child in a yellow raincoat",
    "a tall courier with a backpack",
    "a cat with amber eyes",
    "a small robot with round glowing eyes",
    "two friends in casual clothes",
    "a violinist in a dark suit",
    "a red fox",
    "a girl holding a paper lantern",
    "a teenage boy with messy hair and headphones",
    "an old woman with a knitted shawl",
    "a knight in dented silver armor",
    "a mechanic in oil-stained overalls",
    "a white owl",
    "a shaggy brown dog",
    "a witch with a wide-brimmed hat",
    "a sailor in a striped shirt",
    "a tired office worker with loosened tie",
    "a ballerina in a pale dress",
    "a boy and his little sister holding hands",
    "an astronaut in a white suit without helmet",
    "a chef in a white apron",
    "a tall android with a porcelain face",
    "a monk in orange robes",
    "a street musician with an accordion",
    "a deer with large antlers",
    "a detective in a trench coat",
    "a farmer with a straw hat",
    "a woman in a red kimono",
    "a bearded fisherman in a rain jacket",
    "a small dragon with green scales",
    "a schoolgirl with a sailor uniform and braids",
    "a boxer with bandaged hands",
    "a painter with a paint-stained smock",
    "a mother carrying a sleeping toddler",
    "a pilot in a leather jacket",
    "a crow",
    "three children with school bags",
    "a ghostly pale girl in a white nightgown",
]
ACTIONS = [
    "walks slowly through the room and turns toward the light",
    "sits at a desk sketching on a glowing tablet",
    "sits on a sofa and slowly settles into lying down",
    "looks out of a large window while rain runs down the glass",
    "waters plants and smiles softly",
    "reads a book while the pages flutter",
    "opens a door and steps inside",
    "stretches and yawns",
    "plays a quiet melody",
    "waits at a tram stop and checks a watch",
    "runs past from left to right",
    "turns around quickly and looks over the shoulder",
    "climbs a flight of stairs",
    "sits down on the ground and looks up at the sky",
    "waves with one raised arm",
    "walks away from the camera into the distance",
    "comes closer until the face fills the frame",
    "dances in slow circles",
    "kneels down and picks something up",
    "leans against a wall and breathes out",
    "eats from a steaming bowl",
    "lifts a heavy box and carries it across",
    "jumps over a puddle",
    "pours tea into a cup",
    "laughs and claps hands",
    "falls asleep with the head sinking forward",
    "lights a lamp and holds it up",
    "writes on a blackboard",
    "stands still while wind moves hair and clothes",
    "spins around with arms spread wide",
]
SETS = [
    "a cozy apartment interior with warm lamps and bookshelves",
    "a sleek design office with glowing monitors",
    "a rooftop garden above a futuristic metropolis with flying cars",
    "a rainy night street with neon signs reflecting in puddles",
    "a misty pine forest clearing with fireflies",
    "a small train station platform at dusk",
    "a lighthouse room by the sea at night",
    "a bakery with glowing ovens at dawn",
    "a snowy mountain hut with a crackling fireplace",
    "a library with tall windows and floating dust in sunbeams",
    "a wide wheat field under towering clouds",
    "a narrow alley with hanging laundry and paper lanterns",
    "a subway car rattling through a tunnel",
    "a school classroom with empty desks",
    "a harbor with fishing boats and gulls",
    "a desert canyon with red rock walls",
    "a greenhouse full of hanging plants",
    "a castle hall with stone pillars and banners",
    "a spaceship cockpit with blinking consoles",
    "a kitchen with steaming pots and hanging pans",
    "a bamboo grove swaying in the wind",
    "a beach with gentle waves and a wooden pier",
    "a crowded night market with food stalls",
    "a hospital corridor with flickering lights",
    "a frozen lake surrounded by bare trees",
    "an attic full of old trunks and cobwebs",
    "a shrine at the top of a long stone stairway",
    "a workshop with tools, gears and a workbench",
    "a concert stage with spotlights and haze",
    "a village square with a fountain",
    "a bridge over a river at night with city lights behind",
    "a cave with glowing crystals",
    "a laundromat with humming machines",
    "a cherry orchard in full bloom with falling petals",
    "a rusty junkyard with stacked cars",
    "a mountain pass above a sea of clouds",
    "a small boat drifting on a calm river",
    "an empty swimming pool hall with rippling light",
    "a cemetery with old leaning stones in fog",
    "a playground with swings at sunset",
]
LIGHT = [
    "warm amber rim light",
    "moody violet and teal neon light",
    "soft golden sunset light",
    "cold blue moonlight",
    "flickering candle light",
    "overcast silver daylight",
    "harsh white noon sun with deep shadows",
    "pink and orange dawn light",
    "green light filtering through leaves",
    "red emergency light",
    "pale fog light without shadows",
    "the glow of a single bare bulb",
]
CAMERA = [
    "The camera stays almost still.",
    "The camera slowly dollies in.",
    "The camera gently pans to the right.",
    "The camera drifts slightly upward.",
    "The camera pans to the left.",
    "The camera slowly pulls back.",
    "The camera tracks alongside the figure.",
]


def prompt(rng: random.Random) -> str:
    scene = f"In {rng.choice(SETS)} under {rng.choice(LIGHT)}, {rng.choice(ACTORS)}"
    return f"{scene} {rng.choice(ACTIONS)}. {rng.choice(CAMERA)} {STYLE}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    prompts = sorted({prompt(rng) for _ in range(args.count * 3)})[: args.count]
    rng.shuffle(prompts)
    out = Path(os.environ.get("MELIES_DATA", "/mnt/mimo/melies-data")) / "prompts.txt"
    out.write_text("\n".join(prompts) + "\n")
    print(f"{len(prompts)} prompts -> {out}")


if __name__ == "__main__":
    main()
