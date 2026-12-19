---
hide:
  - navigation
  - toc
title: Overview
---

<div class="hero" markdown="1">
<div class="intro" markdown="1">

# preate

Pre-exposure Strata Average Treatment Effects

[Get started](quick-start.md){ .start } [API reference](estimate.md){ .reference }

</div>
<div class="plot">
<div class="readout">Average treatment effect <output id="ate" for="share">12 pp</output></div>
<svg viewBox="0 0 420 156" role="img" aria-label="Illustrative effect in percentage points, from 18 at zero prior exposure to 6 at full prior exposure">
<g stroke="currentColor" opacity=".27" stroke-dasharray="3 4"><path d="M38 20H404M38 74H404M38 128H404"/></g>
<g fill="currentColor" font-size="14"><text x="5" y="25">18</text><text x="5" y="79">12</text><text x="13" y="133">6</text></g>
<path d="M38 20L404 128" stroke="#ffb4b8" stroke-width="3" fill="none"/>
<g fill="#ffb4b8"><circle cx="38" cy="20" r="5"/><circle cx="404" cy="128" r="5"/></g>
<path id="guide" d="M221 74V144" stroke="white" stroke-dasharray="4 4"/>
<g id="point" transform="translate(221 74)" fill="white"><circle r="14" opacity=".2"/><circle r="6"/></g>
</svg>
<input type="range" id="share" min="0" max="100" value="50" aria-describedby="explanation">
<label for="share">Share previously exposed <output id="percent" for="share">50%</output></label>
</div>
</div>

<div class="columns" markdown="1">
<div markdown="1">

## What does preate estimate?

This package implements the method proposed in

{{ paper }}

[Copy BibTeX (.bib)](citation.md#bibtex){ #copy-bib } <span id="copy-result" role="status"></span>

In an information experiment, some participants see the message for the first time. Others have seen it before. **preate** is a Python package that estimates these two effects separately using an experiment and an independent survey.

<p id="explanation">In the interactive example, first exposure raises support by 18 percentage points (pp) and repeated exposure adds 6. Move the slider to see how the mix of participants changes the average.</p>

[How the method works](methods.md)

</div>
<div markdown="1">

## Installation

Install from [PyPI](https://pypi.org/project/preate/) with Python 3.10 or newer.

```bash
pip install preate
```

[Other installation options](installation.md)

</div>
</div>

## Quick start

Simulate both samples, estimate the effects, and print the results.

```python
from preate import simulate, estimate

sim = simulate.data(n_exp=4000, n_pre=2000, seed=1)
fit = estimate.ate(
    sim.data, Z=['interest', 'education'],
    V=['partisanship', 'ideology'], boot=1000, seed=1
)
fit.summary()
```

[Interpret the estimates](quick-start.md#reading-the-estimates) · [Check the fit](diagnostics.md) · [Plan a study](planning.md) · [Cite the method](citation.md)
