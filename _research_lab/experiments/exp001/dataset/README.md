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
