from pathlib import Path
from html import escape
import shutil
import json
import re
import posixpath
SOURCE=Path(__file__).resolve().parent
ROOT=SOURCE.parent / "research"
ROOT.mkdir(exist_ok=True)
shutil.copytree(SOURCE/"assets",ROOT/"assets",dirs_exist_ok=True)
def page(path,title,body,prefix="",active=""):
    links=[("Blog","posts/"),("Papers","papers/"),("Work","work/"),("Library","library/")]
    nav=''.join(f'<a href="{prefix}{url}"'+(' aria-current="page"' if label==active else '')+f'>{label}</a>' for label,url in links)
    html=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="description" content="Independent research on observable, efficient generative models."><title>{escape(title)} · s3nh.research</title><link rel="stylesheet" href="{prefix}assets/style.css"></head><body><header class="header"><div class="wrap"><nav class="nav" aria-label="Main navigation"><a class="brand" href="{prefix}../index.html">s3nh / research</a><div class="navlinks">{nav}<a href="{prefix}about.html">About</a></div></nav></div></header><main class="wrap">{body}</main><div class="wrap"><footer class="footer"><span>s3nh · independent research</span><div><a href="{prefix}../archive/">Previous site</a> · <a href="https://github.com/s3nh">GitHub ↗</a></div></footer></div><script src="{prefix}assets/lab.js" defer></script></body></html>'''
    (ROOT/path).parent.mkdir(parents=True,exist_ok=True)
    (ROOT/path).write_text(html,encoding="utf-8")
def intro(k,title,desc):
    return f'<div class="titleblock"><div class="eyebrow">{k}</div><h1>{title}</h1><p>{desc}</p></div>'
from datetime import date
posts = sorted(json.loads((SOURCE/"posts"/"posts.json").read_text()), key=lambda p:p["date"], reverse=True)
def date_label(iso):
    d=date.fromisoformat(iso)
    return f"{d.strftime('%b')} {d.day}, {d.year}"
def post_list(relative=""):
    return '<div class="post-list">'+''.join(f'<article class="post-entry"><time datetime="{p["date"]}">{date_label(p["date"])}</time><h2><a href="{relative}{p["slug"]}.html">{escape(p["title"])}</a></h2><p>{escape(p["description"])}</p></article>' for p in posts)+'</div>'
page("index.html","Independent research",'<section class="blog-intro"><h1>s3nh / research</h1><p>I’m interested in how generative models work, how small they can be, and what we can learn by looking inside them. This is a place to write through the ideas, experiments and failures as I go.</p><p><a href="https://github.com/s3nh">GitHub</a> · <a href="about.html">About</a></p></section><section class="blog-feed"><h2 class="feed-title">Posts</h2>'+post_list("posts/")+'</section><section class="section"><div class="sectionhead"><h2>Ongoing work</h2></div><p><a href="work/#exp001">MicroT2I-64</a> — a small text-to-image baseline.<br><a href="library/">Diffusion Observatory</a> — instrumentation for understanding and optimizing generative models.</p><p><a href="papers/">Reading list</a> · <a href="lab/">Interactive diffusion demo</a></p></section>')
page("posts/index.html","Blog",'<div class="titleblock"><h1>Posts</h1></div>'+post_list(),"../","Blog")
for post in posts:
    slug=post["slug"]
    body=(SOURCE/"posts"/(slug+".body.html")).read_text(encoding="utf-8")
    page(f"posts/{slug}.html",post["title"],f'<div class="post-header"><p class="post-date"><time datetime="{post["date"]}">{date_label(post["date"])}</time></p><h1>{escape(post["title"])}</h1><p class="post-summary">{escape(post["description"])}</p></div><article class="article longform">{body}<p class="backlink"><a href="../posts/">← All posts</a></p></article>',"../","Blog")

# Keep old bookmarks valid, but no longer publish fragmented notes.
for old_path, anchor in [("notes/index.html",""),("notes/baseline.html","#architecture"),("notes/observatory.html","#observability"),("notes/conditioning.html","#text"),("papers/ddpm.html","#forward")]:
    target="../posts/diffusion-from-first-principles.html"+anchor
    page(old_path,"Article moved",f'<article class="article moved"><h1>This article has moved.</h1><p>It is now part of <a href="{target}">Understanding diffusion models from first principles</a>.</p></article>',"../","Blog")
page("lab/index.html","Observatory",intro("Interactive lab / 001","A microscope for noise","Explore the exact forward corruption process on a synthetic 64×64 image. No trained network is involved.")+'''<div class="labgrid"><div><canvas class="labcanvas" id="noise-canvas" aria-label="Simulated noisy 64 by 64 image"></canvas><p class="caption">Illustration: <span id="prompt"></span>. RGB values clipped for display.</p></div><div class="controls"><div class="eyebrow">Forward diffusion</div><label for="noise">Noise level: <strong id="noise-value">0.35</strong></label><input id="noise" type="range" min="0" max="1" step=".01" value=".35"><div class="readouts"><div class="readout"><strong id="alpha"></strong>Signal α</div><div class="readout"><strong id="sigma"></strong>Noise σ</div><div class="readout"><strong id="snr"></strong>SNR</div></div><label for="shape">Shape</label><select id="shape"><option>circle</option><option>square</option><option>triangle</option></select><label for="color">Color</label><select id="color"><option value="#cf4a42">Red</option><option value="#4775c4">Blue</option><option value="#6da64d">Green</option></select><label for="seed">Noise seed</label><input id="seed" type="number" value="42" step="1"><div class="actions"><button id="new-seed" class="btn alt">Next seed ↗</button></div></div></div><section class="article"><h2>Mathematics</h2><div class="math">α = cos(πt/2)<br>σ = sin(πt/2)<br>xₜ = αx₀ + σε<br>SNR = α² / σ²</div><p>This visualizer uses a deterministic pseudorandom Gaussian sample for a given seed. Moving the slider preserves the same noise realization, illustrating how signal is gradually replaced by noise. It is not a generative model or a benchmark result.</p></section>''',"../","Lab")
page("library/index.html","Diffusion Observatory",intro("Open source / Development plan","Diffusion Observatory","A proposed PyTorch instrumentation library for measuring, understanding and improving small generative models.")+'''<article class="article"><div class="callout"><strong>Status: design stage.</strong> The following API is a proposal, not an installed package.</div><h2>Proposed interface</h2><pre><code>from diffusion_observatory import Observatory

obs = Observatory(model)
obs.track(activations=True, gradients=True)
obs.probe(concepts=["color", "shape"], noise_bins=8)
obs.intervene(target="bottleneck", mode="residual_ablation")
report = obs.analyze()</code></pre><h2>Implementation milestones</h2><ul><li>Capture named activations with removable PyTorch hooks.</li><li>Aggregate statistics into log-SNR bins without storing training graphs.</li><li>Run deterministic paired interventions and measure semantic effects.</li><li>Export machine-readable JSON and publish reproducible dashboards.</li></ul><h2>Research principle</h2><p>Every diagnosis should be paired with a testable architectural decision. Every proposed improvement should be validated against a matched-budget control.</p><p><a href="../lab/">Open the first interactive experiment ↗</a></p></article>''',"../","Library")
page("about.html","About",intro("About the lab","Understanding intelligence through small models.","S3NH Research is a proposed independent research project exploring the mechanics of efficient generative neural networks.")+'''<article class="article"><h2>Mission</h2><p>Investigate how generative capabilities emerge, interact and consume computational resources. Build models that are observable by design and share experiments that other independent researchers can reproduce.</p><h2>Research principles</h2><ul><li>Measure rather than assume.</li><li>Separate hypotheses from findings.</li><li>Document failures and limitations.</li><li>Compare equal budgets and publish the configurations.</li><li>Make explanations and tools accessible.</li></ul></article>''')

papers=json.loads((SOURCE/"papers"/"papers.json").read_text())
tracks=["Foundations","Architecture","Conditioning","Observability"]
def paper_card(p):
    note='<a class="more" href="../posts/diffusion-from-first-principles.html#forward">Read the derivation ↗</a>' if p["id"]=="P001" else ""
    return f'<div class="paper" data-category="{escape(p["track"])}"><div class="meta"><span>{p["id"]}</span><span class="tag">{escape(p["track"])}</span></div><h3><a href="{escape(p["url"])}">{escape(p["title"])}</a></h3><p class="caption">{escape(p["authors"])} · {escape(p["status"])}</p><p>{escape(p["focus"])}</p><p><strong>Research question:</strong> {escape(p["question"])}</p><p><strong>64×64 experiment:</strong> {escape(p["application"])}</p>{note}<a class="more" href="{escape(p["url"])}">Original paper ↗</a></div>'
filters='<button data-filter="all" aria-pressed="true">All</button>'+''.join(f'<button data-filter="{t}" aria-pressed="false">{t}</button>' for t in tracks)
page("papers/index.html","Reading room",intro("Research library","Learn from first principles.","A curated reading sequence for small generative models, with research questions and candidate experiments. Queued papers are not claimed as fully reviewed.")+f'<div class="filter">{filters}</div><div class="grid" style="padding-bottom:70px">{"".join(paper_card(p) for p in papers)}</div>',"../","Papers")


page("work/index.html","Work",intro("Research agenda","Work in progress.","A public record of research questions, planned experiments and reproducible findings. No results are claimed before the experiments have run.")+'''<section class="article"><div id="exp001" class="work-detail"><div class="meta"><span>EXP-001</span><span>Planned</span></div><h2>MicroT2I-64: minimum viable diffusion</h2><p>How small can a pixel-space conditional diffusion model be while learning color, shape and spatial composition?</p><p><a href="../posts/diffusion-from-first-principles.html#experiment">Read the experiment plan →</a></p><p class="caption">Pending: implement baseline, train, evaluate, publish configuration and outcomes.</p></div><div class="work-detail"><div class="meta"><span>EXP-002</span><span>Planned</span></div><h2>Conditioning observability</h2><p>Compare correct versus counterfactual captions across noise levels. Diagnose failures of semantic grounding before optimizing the model.</p><p><a href="../posts/diffusion-from-first-principles.html#observability">Read the research approach →</a></p></div><div class="work-detail"><div class="meta"><span>EXP-003</span><span>Planned</span></div><h2>Gradient conflict by layer</h2><p>Do denoising tasks at distant log-SNR levels compete for the same capacity? Measure layerwise gradients and compare against matched-budget architectural variants.</p><p><a href="../papers/">Related reading →</a></p></div><div class="work-detail"><div class="meta"><span>Future work</span><span>Reserved</span></div><h2>Capacity allocation and model scaling</h2><p>Space for the next experiment, its hypothesis, configuration, results, limitations and reproduction material.</p></div></section>''',"../","Work")

# Publish the main research landing at the repository root. Keep the
# research section self-contained, and preserve the original Jekyll site.
def root_link(match):
    attr, url = match.groups()
    path = posixpath.normpath("research/" + url.split("#", 1)[0])
    if url.split("#", 1)[0].endswith("/"):
        path += "/"
    if "#" in url:
        path += "#" + url.split("#", 1)[1]
    return f'{attr}="{path}"'
homepage = (ROOT / "index.html").read_text(encoding="utf-8")
homepage = re.sub(r'(href|src)="(?![a-zA-Z][a-zA-Z0-9+.-]*:|#|/)([^"]+)"', root_link, homepage)
(SOURCE.parent / "index.html").write_text(homepage, encoding="utf-8")
