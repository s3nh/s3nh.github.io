# MicroShapes-64 v0

Procedural RGB benchmark supporting the December 23, 2026 dataset-design article.

Use a Python environment with the pinned Pillow version:

```bash
pip install -r requirements.txt
python generate.py --out ./smoke --smoke
python audit.py ./smoke
python generate.py --out ./dataset-v0 --seed 42
python audit.py ./dataset-v0
```

The smoke mode writes 480 examples; the full configuration is intended to write 56,520 examples (50,040 train, 2,160 each for seen validation, seen test and unseen test). Full generation is not yet verified. Each output directory must be empty. It contains PNGs, a JSONL scene/caption manifest, and metadata including a deterministic manifest digest. Pixel hashes are checked globally for exact duplicates. The split excludes the four diagonal color–shape pairs from every seen split and includes only these pairs in the unseen test. No neural model is trained by this script.

The renderer is versioned; use matching Pillow and Python versions for exact reproduction. Freeze the full manifest and verify the split, marginal balance, image bounds and caption correctness before training. The evaluation algorithm for procedurally generated model outputs is separate work.

## Pixel-only evaluator v0

```bash
pip install -r requirements-eval.txt
python evaluate.py smoke/validation_seen/000000.png
python stress_test.py --seed 20261225 --samples-per-stratum 4 --output evaluator-stress-v0.json
```

The evaluator detects one object on the known neutral background, estimates its
palette color and bounding-box position/size, and compares its foreground mask
with analytic shape templates. It is not a general object detector. It receives
only the image; `score(expected, predicted)` compares its predictions with a
structured caption target and counts invalid outputs as incorrect. The primary
joint metric requires color, shape and position; joint4 also requires size.

The committed JSON contains a reproducible 288-scene-per-case diagnostic,
using only seen color–shape pairs and a separate RNG stream. Clean results,
intentional attribute mismatches, missing/multiple objects, noise and blur are
reported separately. No diffusion-generated images were evaluated and the
reserved unseen model test was not used. These are synthetic acceptance tests
of the evaluator, not measurements of model capability. The thresholds are
specific to MicroShapes-64 v0; manual audits of model outputs are still required.
