"""MicroShapes-64 v0: deterministic, balanced procedural RGB dataset."""
import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path
from PIL import Image, ImageDraw, __version__ as pillow_version

VERSION = "microshapes64-v0"
COLORS = {"red": (201, 57, 57), "blue": (53, 105, 209),
          "green": (44, 153, 85), "yellow": (226, 173, 41)}
SHAPES = ("circle", "square", "triangle", "diamond")
POSITIONS = {"left": (15, 19), "center": (30, 34), "right": (44, 48)}
SIZES = {"small": (6, 9), "large": (11, 14)}
HOLDOUT = set(zip(COLORS, SHAPES))
SPLITS = {"train": 695, "validation_seen": 30, "test_seen": 30, "test_unseen": 90}

def strata(split):
    for color, shape, position, size in itertools.product(COLORS, SHAPES, POSITIONS, SIZES):
        if ((color, shape) in HOLDOUT) == (split == "test_unseen"):
            yield color, shape, position, size

def stable_rng(seed, split, factors):
    key = json.dumps([VERSION, seed, split, *factors], separators=(",", ":"))
    return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))

def scene(rng, factors):
    color, shape, position, size = factors
    lo, hi = POSITIONS[position]
    rlo, rhi = SIZES[size]
    # Quarter-pixel geometric grid; 4x rendering makes it integral.
    return {"color": color, "shape": shape, "position": position, "size": size,
            "cx": rng.randint(4 * lo, 4 * hi) / 4,
            "cy": rng.randint(4 * 16, 4 * 47) / 4,
            "radius": rng.randint(4 * rlo, 4 * rhi) / 4}

def render(s):
    scale = 4
    im = Image.new("RGB", (64 * scale, 64 * scale), (232, 232, 232))
    draw = ImageDraw.Draw(im)
    x, y, r = (round(s[key] * scale) for key in ("cx", "cy", "radius"))
    color = COLORS[s["color"]]
    bounds = (x-r, y-r, x+r, y+r)
    if s["shape"] == "circle":
        draw.ellipse(bounds, fill=color)
    elif s["shape"] == "square":
        draw.rectangle(bounds, fill=color)
    elif s["shape"] == "triangle":
        draw.polygon([(x, y-r), (x-r, y+r), (x+r, y+r)], fill=color)
    elif s["shape"] == "diamond":
        draw.polygon([(x, y-r), (x+r, y), (x, y+r), (x-r, y)], fill=color)
    else:
        raise ValueError(f"Unknown shape: {s['shape']}")
    return im.resize((64, 64), Image.Resampling.LANCZOS)

def caption(s):
    position = "in the center" if s["position"] == "center" else f"on the {s['position']}"
    return f"a {s['size']} {s['color']} {s['shape']} {position}"

def generate(output, seed=42, smoke=False):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    seen_hashes = set()
    counts = {}
    with (output / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as manifest:
        for split, amount in SPLITS.items():
            (output / split).mkdir()
            count = 0
            for factors in strata(split):
                rng = stable_rng(seed, split, factors)
                for _ in range(2 if smoke else amount):
                    for attempt in range(1000):
                        s = scene(rng, factors)
                        im = render(s)
                        digest = hashlib.sha256(im.tobytes()).hexdigest()
                        if digest not in seen_hashes:
                            break
                    else:
                        raise RuntimeError(f"Could not find unique image for {split}: {factors}")
                    seen_hashes.add(digest)
                    name = f"{split}/{count:06d}.png"
                    im.save(output / name)
                    row = {"id": f"{split}-{count:06d}", "split": split, "image": name,
                           "caption": caption(s), "scene": s, "pixel_sha256": digest}
                    manifest.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
                    count += 1
            counts[split] = count
    meta = {"version": VERSION, "seed": seed, "pillow": pillow_version, "smoke": smoke,
            "counts": counts, "held_out_pairs": sorted(HOLDOUT),
            "image_size": [64, 64, 3], "manifest_sha256": hashlib.sha256((output / "manifest.jsonl").read_bytes()).hexdigest()}
    (output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="Render two samples per stratum")
    args = p.parse_args()
    print(json.dumps(generate(args.out, args.seed, args.smoke), indent=2))
