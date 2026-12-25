"""Reproducible evaluator stress test using independent seen-pair scenes."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageDraw
from generate import COLORS, SHAPES, POSITIONS, SIZES, HOLDOUT, strata, scene, stable_rng, render
from evaluate import ATTRIBUTES, VERSION, evaluate, score

def summarize(rows):
    n = len(rows)
    totals = Counter()
    for expected, prediction in rows:
        totals.update({k: int(v) for k,v in score(expected,prediction).items()})
    return {"n": n, **{k: totals[k] for k in (*ATTRIBUTES,"valid","joint","joint4")}}

def corrupt(image, rng, sigma):
    arr = np.asarray(image,dtype=float)
    return Image.fromarray(np.clip(np.rint(arr+rng.normal(0,sigma,arr.shape)),0,255).astype(np.uint8))

def double_object(s):
    image = Image.new("RGB",(64,64),(232,232,232))
    left = render({**s,"cx":15,"cy":32,"radius":7})
    right = render({**s,"cx":48,"cy":32,"radius":7})
    rgb = np.asarray(left).copy()
    other = np.asarray(right)
    foreground = np.linalg.norm(other.astype(float)-232,axis=2)>5
    rgb[foreground] = other[foreground]
    return Image.fromarray(rgb)

def run(seed, samples_per_stratum):
    cases = {k: [] for k in ("clean","noise_5","noise_15","noise_30","blur_1",
                              "wrong_color","wrong_shape","wrong_position","wrong_size","blank","two_objects")}
    seen_pixels=set()
    confusion = {a:{} for a in ATTRIBUTES}
    rng_noise = np.random.default_rng(seed)
    for factors in strata("validation_seen"):
        rng = stable_rng(seed, "evaluator_diagnostic", factors)
        for _ in range(samples_per_stratum):
            for attempt in range(1000):
                s=scene(rng,factors)
                im=render(s)
                digest=hashlib.sha256(im.tobytes()).hexdigest()
                if digest not in seen_pixels: break
            else: raise RuntimeError("Could not draw a unique diagnostic scene")
            seen_pixels.add(digest)
            clean=evaluate(im)
            cases["clean"].append((s,clean))
            for a in ATTRIBUTES:
                actual = clean.get(a,"invalid")
                confusion[a].setdefault(s[a],Counter())[actual]+=1
            for sigma in (5,15,30):
                cases[f"noise_{sigma}"].append((s,evaluate(corrupt(im,rng_noise,sigma))))
            cases["blur_1"].append((s,evaluate(im.filter(ImageFilter.GaussianBlur(1)))))
            # Wrong attribute images are clean renderings; keep the other labels fixed.
            c=next(c for c in COLORS if c!=s["color"] and (c,s["shape"]) not in HOLDOUT)
            sh=next(sh for sh in SHAPES if sh!=s["shape"] and (s["color"],sh) not in HOLDOUT)
            pos=next(p for p in POSITIONS if p!=s["position"])
            sz=next(t for t in SIZES if t!=s["size"])
            cases["wrong_color"].append((s,evaluate(render({**s,"color":c}))))
            cases["wrong_shape"].append((s,evaluate(render({**s,"shape":sh}))))
            cases["wrong_position"].append((s,evaluate(render({**s,"position":pos,"cx":sum(POSITIONS[pos])/2}))))
            cases["wrong_size"].append((s,evaluate(render({**s,"size":sz,"radius":sum(SIZES[sz])/2}))))
            cases["blank"].append((s,evaluate(Image.new("RGB",(64,64),(232,232,232)))))
            cases["two_objects"].append((s,evaluate(double_object(s))))
    return {"evaluator":VERSION,"seed":seed,"samples_per_stratum":samples_per_stratum,
            "unique_clean_images": len(seen_pixels),
            "cases":{k:summarize(v) for k,v in cases.items()}, "clean_confusion":confusion}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=20261225)
    p.add_argument("--samples-per-stratum",type=int,default=4)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=run(args.seed,args.samples_per_stratum)
    data=json.dumps(result,indent=2)+"\n"
    if args.output: args.output.write_text(data)
    print(data)
