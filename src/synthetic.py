from collections import Counter
from functools import lru_cache
from pathlib import Path
import random
import string

from PIL import Image, ImageDraw, ImageFont

from .config import ROOT
from .dataset import Sample, prepare_manifest

FONT_ROOT = ROOT / "assets/fonts"
WORDS = """
about above after amber angle apple april atlas autumn baker beach berry bird
bloom blue book brain bread bridge bright brook brush cabin cactus candy cedar
chair chalk charm cherry city class clean clear clock cloud cocoa color coral
crane cream crisp dance dawn delta dream drift eagle early earth echo ember
empty entry fair field flame flower flute forest frame fresh fruit garden
ghost giant glass globe gold grape grass green happy heart honey house ivory
jelly joint juice kite label lake laser leaf lemon light linen lions little
lotus lunch mango maple march medal melon mint moon moss music night north
ocean olive opera orange orbit paper peach pear pencil petal piano pilot pine
pixel plain plant plum point pond poppy prism quiet radio rain raven river
robin rose round ruler saint sand scale shade silver sky slate snow solar sound
spark speed spice spring stack steam stone storm sugar sunny sweet swift table
tango thyme tiger toast tower trail tree tulip under valley violet voice water
wave wheat white willow wind winter word world yellow young zebra
""".split()


def font_paths():
    fonts = sorted(path for path in FONT_ROOT.glob("*/*.ttf")
                   if (path.parent / "OFL.txt").is_file())
    if len(fonts) < 3:
        raise FileNotFoundError("Licensed handwriting fonts are missing from assets/fonts.")
    return fonts


@lru_cache(maxsize=256)
def get_font(path, size):
    return ImageFont.truetype(str(path), size)


def render(text, path, rng):
    font = get_font(path, rng.randint(32, 57))
    left, top, right, bottom = font.getbbox(text)
    width = right - left + 30
    height = bottom - top + 30
    paper = rng.randint(239, 255)
    image = Image.new("L", (width, height), paper)
    ImageDraw.Draw(image).text((15 - left, 15 - top), text, fill=rng.randint(0, 42),
                               font=font, stroke_width=int(rng.random() < 0.12))
    return image.rotate(rng.uniform(-4.0, 4.0), resample=Image.Resampling.BICUBIC,
                        expand=True, fillcolor=paper)


def prepare_synthetic(root, variants=2, seed=342, word_limit=None):
    rng = random.Random(seed)
    candidates = []
    for font in font_paths():
        writer = font.parent.name
        output = root / "images" / writer
        output.mkdir(parents=True, exist_ok=True)
        words = WORDS[:word_limit]
        for variant in range(variants):
            for index, word in enumerate(words):
                # Extra unstructured strings expose more characters and adjacencies in training.
                if variant > 0 and rng.random() < 0.25:
                    word = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 7)))
                id_ = f"{writer}-{variant:02}-{index:04}"
                target = output / f"{id_}.png"
                render(word, font, rng).save(target)
                candidates.append(Sample(id_, str(target.relative_to(root)), word, writer))
    return prepare_manifest(root, candidates, Counter(), "synthetic", seed)
