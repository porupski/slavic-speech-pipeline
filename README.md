# slavic-speech-pipeline

<p>
  <a href="https://porupski.github.io/slavic-speech-pipeline/"><img src="docs/img/ssp_logo_v0.png" alt="SSP" height="36"></a>
  &nbsp;<a href="https://porupski.github.io/slavic-speech-pipeline/"><b>porupski.github.io/slavic-speech-pipeline</b></a>
</p>

<p>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="v0.1.0" src="https://img.shields.io/badge/release-v0.1.0-blueviolet">
</p>

The **slavic-speech-pipeline (ssp)** fine-tunes speech encoders — Wav2Vec2 and
w2v-BERT — on Slavic speech corpora. One shared codebase runs instance-level
and frame-level tasks; one config setting selects classification or
regression. The whole thing drives through one CLI: **`sspx`**.

<p align="center">
  <img src="docs/img/schema_pipeline_v2.png" alt="SSP flowchart" width="100%" style="max-width: 720px;">
</p>

The default corpus is **ParlaSpeech 4.0** (HR, RS, CZ, PL, SI). Two pre-built
**ParlaSpeech-HR benchmark** bundles (v1 and v3) give a smaller entry point.
**ROG-Art** and **ROG-Dialog** corpora are also supported. The long-term
goal is a primary-stress frame model: the model receives one word of audio
and marks the frames that carry the primary stress.

## Quick start — 5 minutes to a test-mode training run

Target: a laptop with git, a mamba/conda install, and (ideally) a CUDA GPU.

```bash
# 1. clone
git clone https://github.com/porupski/slavic-speech-pipeline.git
cd slavic-speech-pipeline

# 2. environment — pick CPU or CUDA
mamba env create -f 0_env_setup/ssp_cuda.yaml      # or ssp_cpu.yaml
mamba activate ssp

# 3. install the sspx CLI into that environment
pip install -e .

# 4. one-time per machine — point at the agent-pack (optional, dev only)
cp .local/paths.md.example .local/paths.md
# edit .local/paths.md if you work with the agent-pack; otherwise ignore

# 5. check the box is healthy
sspx doctor
# expect: PASS on the core checks; the two FAILs about .local/paths.md
# and _tools/links.py are safe to ignore for a first run.

# 6. one test-mode training run (binary gender, ~15 s on a modern GPU)
sspx train instance --mode test --gpu 1 --target hr_bench_v1_gender
# output lands in runs/test/<timestamp>_<...>/ with a confusion-matrix PNG
# and sentinel files; model shards in models/test/<same>/
```

If `sspx doctor` is green and step 6 produces a confusion matrix, the install
works. Scale up by dropping `--mode test` (or picking a real target with
`sspx list targets`).

## The sspx CLI — ten verbs

```
sspx env       show resolved paths and env state
sspx download  fetch a corpus (CLARIN) or a model/dataset (HF)
sspx prep      prep a corpus to canonical JSONL + 16 kHz WAV
sspx train     train one instance-level or frame-level model
sspx run       sweep a tasklist through the training runners
sspx list      list targets, tasklists, or recent runs
sspx infer     run one inference job on a folder of audio
sspx new       scaffold a new tasklist / config / dataset  (stub)
sspx version   print the installed sspx version
sspx doctor    health check the slavic-speech-pipeline environment
```

Full per-verb reference with examples: [docs/sspx-guide.html](https://porupski.github.io/slavic-speech-pipeline/sspx-guide.html).
`sspx <verb> --help` prints the same information locally.

## Architecture — the six chapters

Each chapter is a self-contained folder with a notebook, a paired `.py`, and
a shared engine. The `sspx` CLI wraps those engines. The flowchart above
shows the data path; the table below maps chapter → verb.

| Chapter | What it does | sspx entry |
|---------|--------------|------------|
| **`0_env_setup/`** | mamba env YAMLs (CPU + CUDA), one-time pointers | `sspx env` / `sspx doctor` |
| **`1_data_prep/`** | source corpora → canonical JSONL + 16 kHz mono WAV | `sspx download`, `sspx prep` |
| **`2_data_analysis/`** | describe a canonical JSONL (partial) | *(notebook-only)* |
| **`3_annotator/`** | mint + read Praat TextGrids | *(notebook-only)* |
| **`4_instance_models/`** | one-utterance-in / one-label-out models | `sspx train instance` |
| **`5_frame_models/`** | frame-level models (primary stress, filled pauses) | `sspx train frame` |
| **`6_inference/`** | run a trained frame model on a folder of audio | `sspx infer` |

See [`BLUEPRINT.md`](BLUEPRINT.md) for the architecture rules that govern
all chapters, and [`COMMANDS.md`](COMMANDS.md) for the full CLI example
blocks.

### Three parallel entry points per chapter

Each chapter ships three files for three audiences:

- **`.ipynb`** — notebook with rich markdown between cells. Explains *why*.
- **`.py`** — the same notebook as a plain Jupytext *percent* script. Same
  cells, diffable in any editor.
- **`run_*.py`** (chapters 4 and 5) — CLI runners around the shared engine,
  for `tmux`, long GPU runs, and batch experiments.

`.py` and `.ipynb` are paired via Jupytext. Edit the `.py` and resync with
`jupytext --to ipynb file.py`.

## Disk requirements

`data/` (gitignored) holds raw downloads, unpacked corpora, 16 kHz mono WAV
files, and the canonical JSONLs. Chapter 1 lays that out. Disk costs are
real: ParlaSpeech-HR v4 audio alone is about **207 GB** across 17 tarballs;
the full v4 audio for all five languages is about **779 GB**. The download
defaults to the **ParlaSpeech-HR benchmark v3** bundle (about **9 GB**,
ready to train). Larger downloads are opt-in.

## Where `runs/` lands

Training runs and inference jobs land under `runs/`. The CLI resolves that
folder in this order:

1. `SSPX_RUN_ROOT` (environment variable) — takes precedence when set.
   `~` and relative paths are expanded.
2. `<repo-root>/runs/` — when `sspx` runs inside a repo clone (a parent of
   `__file__` holds `0_env_setup/` or `README.md + data/`).
3. `<cwd>/runs/` — fallback. Lands here under a `pip install sspx` wheel
   install run from an arbitrary working directory.

`sspx env` and `sspx doctor` print the resolved run root and name the source
(`SSPX_RUN_ROOT` / `repo-root` / `CWD`). Setting `SSPX_RUN_ROOT=/scratch/sspx_runs`
is the common recipe for rebasing a sweep to a scratch disk.

## Datasets

- **ParlaSpeech 4.0** — Croatian, Serbian, Czech, Polish, and Slovenian
  parliamentary speech. Slovenian is new in v4. Filled-pause, silent-pause,
  and (HR, RS) primary-stress layers. See the
  [project page](https://clarinsi.github.io/parlaspeech/) and the CLARIN
  handles `http://hdl.handle.net/11356/1885` (transcripts) and
  `http://hdl.handle.net/11356/1889` (audio).
- **ParlaSpeech 3.0** — HR, RS, CZ, PL only. Still supported for
  comparability. CLARIN handle `http://hdl.handle.net/11356/1833`.
- **ParlaSpeech-HR benchmark v1 and v3** — pre-built speaker-disjoint splits
  for gender, speaker-id, power-status, age, and (v3) orientation. Hosted on
  Hugging Face: `porupski/ParlaSpeech-HR-benchmark_v1` and `_v3`.
- **ROG 1.1** — Slovenian spoken corpus with sentiment and dialogue acts.
  CLARIN handle `http://hdl.handle.net/11356/2062`.

Per-language ParlaSpeech audio handles and citations are in
[`1_data_prep/1_README.md`](1_data_prep/1_README.md).

## Legacy Colab demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/porupski/slavic-speech-pipeline/blob/main/colab_demo/ssp-colab_demo-speaker_id.ipynb)

The Colab notebook was built against the pre-`sspx` layout and has not been
updated for v0.1.0. It still trains cleanly on a free Colab T4 GPU in about
45 to 60 minutes, but the commands inside are chapter-by-chapter, not
`sspx <verb>`. A rebuild on top of the `sspx` CLI is scheduled.

## Reference

- [`BLUEPRINT.md`](BLUEPRINT.md) — stable architecture rules.
- [`COMMANDS.md`](COMMANDS.md) — current live command blocks (10 sspx verbs).
- [`LOG.md`](LOG.md) — append-only session journal.
- [`AGENTS.md`](AGENTS.md) — pointer to the agent-pack configuration.
- [`ref_files/`](ref_files/) — design docs and historical references.
- [docs/sspx-guide.html](https://porupski.github.io/slavic-speech-pipeline/sspx-guide.html) — full CLI reference.
- [docs/ssp-guide.html](https://porupski.github.io/slavic-speech-pipeline/ssp-guide.html) — chapter-by-chapter legacy guide (pre-`sspx`).

## Author

[Ivan Porupski](https://porupski.github.io/cv/) — [Jožef Stefan Institute](https://www.ijs.si/ijsw/JSI), December 2026.

## License

MIT. See [`LICENSE`](LICENSE).
