"""MicroShapes-64 v0 pixel-only, single-object concept evaluator."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from generate import COLORS, POSITIONS, SIZES

VERSION = "microshapes-eval-v0"
BG = np.array([232, 232, 232], dtype=float)
ATTRIBUTES = ("color", "shape", "position", "size")
PALETTE = np.array(list(COLORS.values()), dtype=float)
# Explicit thresholds for this renderer, not generic object detection.
CONTRAST = 65.0
MIN_AREA = 35
MIN_SHAPE_IOU = 0.75
MIN_SHAPE_MARGIN = 0.07
MAX_COLOR_DISTANCE = 65.0

def components(mask):
    """8-connected foreground components, largest first."""
    remaining = set(map(tuple, np.argwhere(mask)))
    result = []
    while remaining:
        start = remaining.pop()
        stack = [start]
        region = [start]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    q = (y + dy, x + dx)
                    if q in remaining:
                        remaining.remove(q)
                        stack.append(q)
                        region.append(q)
        result.append(np.asarray(region))
    return sorted(result, key=len, reverse=True)

def invalid(reason, **diagnostic):
    return {"valid": False, "reason": reason, **diagnostic}

def evaluate(image):
    if image.size != (64, 64) or image.mode != "RGB":
        return invalid("image_format")
    rgb = np.asarray(image, dtype=float)
    mask = np.linalg.norm(rgb - BG, axis=2) >= CONTRAST
    regions = components(mask)
    if not regions or len(regions[0]) < MIN_AREA:
        return invalid("missing_object")
    main = regions[0]
    if any(len(r) >= max(12, 0.10 * len(main)) for r in regions[1:]):
        return invalid("multiple_components")
    ys, xs = main.T
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    w, h = x1-x0+1, y1-y0+1
    if x0 == 0 or y0 == 0 or x1 == 63 or y1 == 63 or not 0.75 <= w/h <= 1.33:
        return invalid("geometry")
    dominant = np.median(rgb[ys, xs], axis=0)
    distances = np.linalg.norm(PALETTE - dominant, axis=1)
    order = np.argsort(distances)
    if distances[order[0]] > MAX_COLOR_DISTANCE or distances[order[1]]-distances[order[0]] < 25:
        return invalid("ambiguous_color")
    color = list(COLORS)[int(order[0])]
    # Reject large mixed-color regions, not just by dominant color.
    core = rgb[ys, xs]
    nearest = np.argmin(np.linalg.norm(core[:, None, :] - PALETTE[None, :, :], axis=2), axis=1)
    near = np.min(np.linalg.norm(core[:, None, :] - PALETTE[None, :, :], axis=2), axis=1) < 60
    if float(np.mean((nearest != order[0]) & near)) > 0.10:
        return invalid("mixed_color")
    observed = np.zeros((h, w), dtype=bool)
    observed[ys-y0, xs-x0] = True
    y, x = np.meshgrid(2*(np.arange(h)+0.5)/h-1, 2*(np.arange(w)+0.5)/w-1, indexing="ij")
    templates = {"circle": x*x+y*y <= 1, "square": np.ones((h,w),dtype=bool),
                 "triangle": np.abs(x) <= (y+1)/2, "diamond": np.abs(x)+np.abs(y)<=1}
    ious = {name: float(np.count_nonzero(observed & t)/np.count_nonzero(observed | t))
            for name,t in templates.items()}
    ranked = sorted(ious, key=ious.get, reverse=True)
    shape = ranked[0]
    if ious[shape] < MIN_SHAPE_IOU or ious[shape]-ious[ranked[1]] < MIN_SHAPE_MARGIN:
        return invalid("ambiguous_shape", shape_ious=ious)
    cx = (x0+x1+1)/2  # pixel-center convention
    radius = (w+h)/4
    position = next((name for name,(lo,hi) in POSITIONS.items() if lo-2 <= cx <= hi+2), None)
    size = "small" if 5 <= radius < 10 else "large" if 10.5 <= radius <= 15.5 else None
    if position is None or size is None:
        return invalid("ambiguous_position_or_size", cx=cx, radius=radius)
    return {"valid": True, "color": color, "shape": shape, "position": position, "size": size,
            "cx": cx, "radius": radius, "shape_ious": ious}

def score(expected, predicted):
    valid = predicted["valid"]
    checks = {a: bool(valid and predicted.get(a) == expected[a]) for a in ATTRIBUTES}
    return {**checks, "valid": valid, "joint": all(checks[a] for a in ("color","shape","position")),
            "joint4": all(checks.values())}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    args = p.parse_args()
    with Image.open(args.image) as im:
        print(json.dumps(evaluate(im), indent=2))
