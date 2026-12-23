"""Audit generated MicroShapes-64 manifests, labels, splits and pixel digests."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from PIL import Image
from generate import VERSION, HOLDOUT, SPLITS, POSITIONS, SIZES, caption, strata

def require(condition, message):
    if not condition:
        raise ValueError(message)

def audit(root):
    root = Path(root)
    meta = json.loads((root / "metadata.json").read_text())
    require(meta["version"] == VERSION, "Generator version differs")
    manifest = (root / "manifest.jsonl").read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == meta["manifest_sha256"], "Manifest digest differs")
    rows = [json.loads(line) for line in manifest.splitlines()]
    counts = Counter()
    seen = set()
    ids = set()
    for row in rows:
        s = row["scene"]
        split = row["split"]
        factors = tuple(s[k] for k in ("color", "shape", "position", "size"))
        require(split in SPLITS, f"Unknown split: {split}")
        require(((s["color"], s["shape"]) in HOLDOUT) == (split == "test_unseen"), f"Pair leakage: {row['id']}")
        require(row["caption"] == caption(s), f"Caption mismatch: {row['id']}")
        require(row["id"] not in ids, f"Duplicate ID: {row['id']}")
        ids.add(row["id"])
        lo, hi = POSITIONS[s["position"]]
        rlo, rhi = SIZES[s["size"]]
        x, y, r = s["cx"], s["cy"], s["radius"]
        require(lo <= x <= hi and 16 <= y <= 47 and rlo <= r <= rhi, f"Invalid geometry: {row['id']}")
        require(0 <= x-r and x+r < 64 and 0 <= y-r and y+r < 64, f"Out of bounds: {row['id']}")
        with Image.open(root / row["image"]) as im:
            require(im.size == (64, 64) and im.mode == "RGB", f"Invalid format: {row['id']}")
            digest = hashlib.sha256(im.tobytes()).hexdigest()
        require(digest == row["pixel_sha256"] and digest not in seen, f"Invalid or duplicate pixels: {row['id']}")
        seen.add(digest)
        counts[(split, *factors)] += 1
    expected = {(split, *f): 2 if meta["smoke"] else amount
                for split, amount in SPLITS.items() for f in strata(split)}
    require(counts == expected, "Unbalanced or unexpected semantic strata")
    require(meta["counts"] == dict(Counter(row["split"] for row in rows)), "Metadata count mismatch")
    print(f"PASS: {len(rows)} images / {len(seen)} unique hashes; captions, splits, geometry and balance verified")
    return meta["manifest_sha256"]

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--compare", type=Path, help="Audit a second run and compare manifest digests")
    args = p.parse_args()
    digest = audit(args.dataset)
    if args.compare:
        require(digest == audit(args.compare), "Manifest digests differ")
        print("PASS: identical manifest digests")
