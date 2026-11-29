# Reservoir Triplets: three coupled Ag₂S networks that steer toward food without a trained readout

**Three small reservoirs, wired only to each other, to two chemical sensors and to two wheels, with no trained readout.**

This repository is a **perspective**, not a result. It's a formal snapshot of two days of research (November 21–22, 2026), taken at the last milestone before a pause to rethink the approach. At that point the reservoir triplets were foraging and learning a little, and the Ag₂S junction model had just been updated to a level-driven version (`Ag2SNWNv2`). It contains the models and agents, all fourteen experiments with their pre-registrations and verdicts, a browser simulation, a short paper and a brief for AI agents. Start with [`AGENTS.md`](AGENTS.md).

- **Project site:** https://corellialab.github.io/triplets_v1/
- **Paper:** [`paper/triplets-perspective.pdf`](paper/triplets-perspective.pdf)
- **Video:** [`media/triplets.mp4`](media/triplets.mp4) (about 100 s). One section per experiment, each with three panels: reset, trained (real reward) and trained (shuffled reward). There is one GIF per section in [`media/gifs/`](media/gifs/).
- **Browser simulation:** [`sims/triplet-forager.html`](sims/triplet-forager.html). Open it in any browser.

![A reservoir triplet](paper/figures/fig_teaser.png)

![Confirmatory run: reset, trained and shuffled-reward agents on the same trial](media/gifs/4-confirmatory-run-v1.gif)

## The findings in one breath

ESN triplets can steer with no readout once their six coupling gains are right, but they forget within about a second. Ag₂S triplets hold lasting, history-dependent states. Driven near the junctions' 10 mV threshold rather than at 1 V, they forage and learn from reward through node perturbation on the links alone. A pre-registered confirmatory run on fresh wirings gave 0.49 with real reward vs 0.33 with shuffled reward: H1 passed and H2 failed. A closed-loop test bench predicts which wirings work (ρ = +0.70, pre-registered). The inherited Ag₂S model then turned out to grow bridges only on *rising* voltage. **`Ag2SNWNv2` replaces it, and the next phase should start from v2.** The v1-tuned findings do not carry over to v2 at the old settings.

## What's here

| Path | What it is |
| --- | --- |
| `rc_lab/` | Snapshot of the models and agents from `CorelliaLab/rc_lab` at commit `5d8678d` (main, 2026-11-22): `models/` (ESN, `Ag2SNWN` v1, `Ag2SNWNv2`), `agents/` (body, world, triplets, kick test, link learning), `training/`, `metrics.py`. |
| `tests/` | Unit tests for v2, the triplets and the learning rules (`python3 -m pytest -q`, about 10 s). |
| `experiments/<name>/` | One folder per experiment: `PREREGISTRATION.md` or `PREDICTIONS.md`, scripts, `RESULTS.md`, and `results/` (figures and JSON). Bulky `.npz` run files are left in `rc_lab`; the scripts regenerate them. |
| `experiments/perspective/` | Scripts for this perspective: figures, paper numbers, sim data export, and the sim-vs-Python checks. |
| `sims/triplet-forager.html` | Single-file browser simulation of the confirmatory agents, with a v1/v2 junction-model switch. |
| `paper/` | The perspective paper, bibliography and reference checker. |
| `notes/DEV_NOTES.md` | The research log from `rc_lab`, verbatim, up to the cutoff. |
| `media/` | The video (`triplets.mp4`), its poster frame, one GIF per section (`gifs/`), and `video_segments.json` (section times and the trial each section shows). |
| `site/` | GitHub Pages project page. |
| `AGENTS.md` | Brief for AI agents (and humans): models, house rules, open questions, first tasks. |
| `HOW_TO_REVIEW.md` | Optional review guide: claim-to-source map, soft spots. |

## Reproduce

```bash
python3 -m pytest -q                                   # unit tests (~10 s)
python3 experiments/kick_test/run.py                   # any experiment: see its RESULTS.md for the command and runtime
python3 experiments/perspective/export_sim_data.py     # wirings + gains -> sims/triplet-forager.html
python3 experiments/perspective/parity_reference.py && node experiments/perspective/parity.mjs   # sim vs Python, step by step
node experiments/perspective/sim_rates.mjs v1          # sim vs Python, success rates (~8 min); then: ... v2
python3 experiments/perspective/figures.py             # paper/figures/*.png
python3 experiments/perspective/paper_numbers.py       # paper/numbers.tex
python3 experiments/link_learning/rerun_seed3_gains.py # ESN seed-3 gains for the video (~3 min)
python3 experiments/perspective/make_video.py          # media/triplets.mp4 + GIFs (~3 min, needs ffmpeg)
cd paper && pdflatex triplets && bibtex triplets && pdflatex triplets && pdflatex triplets && cp triplets.pdf triplets-perspective.pdf
```

Requirements: Python 3.10+ with numpy (and scipy and matplotlib for analysis), Node 18+ for the sim checks, and LaTeX for the paper.

## Credits

Von Simmons (independent researcher): the question, the direction, the judgments and the decisions. **Claude Fable 5.2** (Anthropic), AI collaborator: implementation, medium reasoning effort (experiments, analysis, drafting). Claude Opus 5.5 assembled this perspective. Code is MIT ([`LICENSE`](LICENSE)); text and figures are CC BY 4.0 ([`LICENSE-DOCS.md`](LICENSE-DOCS.md)). The ESN and v1 Ag₂S models were adapted from the [PRC Toolkit](https://github.com/vs65497/PRC_SysID_Toolkit) ([paper](https://doi.org/10.5281/zenodo.22165842)).
