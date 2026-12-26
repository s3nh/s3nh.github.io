# MicroT2I-64 v0

A plain PyTorch, pixel-space, conditional epsilon predictor. The narrow design
targets 704,483 analytical parameters; reference and wide target 1,038,619 and
1,438,931. The runtime test compares actual trainable counts to the estimates.

## Setup and smoke test

Run from this directory in a Python 3.12 environment. Install an appropriate
PyTorch build for your hardware, then the remaining requirements.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_math test_torch
python ../dataset/generate.py --out ./smoke-data --smoke
python ../dataset/audit.py ./smoke-data
python train.py --data ./smoke-data --out ./run-smoke --steps 20 --batch-size 4
python sample.py --checkpoint ./run-smoke/step-20.pt --caption "a small red square on the left" --out ./sample.png
```

Training defaults are for a **pipeline smoke test**, not the research baseline.
The planned full comparison uses 20,000 updates with effective batch 64 and
three training seeds, subject to hardware profiling. The current script does
not implement gradient accumulation, EMA, resume or full evaluation; choose
batch 64 only if device memory allows it. It reads only the training split,
logs each epsilon MSE, and saves model-only checkpoints at planned fractions.
Seeded sampling does not guarantee bitwise reproducibility across hardware.

The math tests require only the standard library. They were run locally on
December 26, 2026. PyTorch is absent from that runtime, so the tensor tests and
training have not been executed there. The GitHub CPU workflow is provided to
execute the tests, not to train a model. No diffusion samples or quality scores
are claimed until actual training and evaluation runs have been recorded.

Use DDIM with 1 to T denoiser steps, or DDPM with T steps. Guidance w=1 is
ordinary conditional prediction, w=0 unconditional; other weights use two
denoiser evaluations per step. Outputs are clipped only when saving pixels.
