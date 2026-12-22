# s3nh / research

The root homepage and /research/ section are generated static HTML served by the existing GitHub Pages site. Existing Jekyll content and the original homepage at /archive/ remain intact.

## Publish a post

1. Write a new HTML article body in posts/<slug>.body.html.
2. Add its title, slug, ISO publication date and description to posts/posts.json. The blog lists posts newest first.
3. Run `python3 _research_lab/build.py` from the repository root.
4. Commit both source files and generated index.html and research/ pages.

Source lives under an underscore-prefixed directory, excluded by Jekyll. No Python dependencies are required. The former fragmented notes are retained in source and their old URLs point readers to the consolidated article. The interactive visualizer is a Gaussian corruption simulation, not trained-model inference.
