# s3nh / research

The root homepage and /research/ section are generated static HTML served by the existing GitHub Pages site. Existing Jekyll posts, layouts, custom-domain settings and routes remain intact; the original homepage lives at /archive/.

## Maintenance

1. Edit articles in notes/*.body.html, paper metadata in papers/papers.json, or assets/ or build.py as needed.
2. Run `python3 _research_lab/build.py` from the repository root.
3. Commit both the source and generated root index.html and research/ pages.

No Python dependencies are required. The source directory starts with an underscore so Jekyll does not publish development source.

## Status

The notes are research proposals, not measured results. The 64×64 noise visualizer demonstrates deterministic Gaussian corruption. The Diffusion Observatory API is a design proposal; the training runs are planned.
