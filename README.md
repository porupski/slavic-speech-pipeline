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
mamba env create -f sspx/engines/env_setup/ssp_cuda.yaml      # or ssp_cpu.yaml
mamba activate ssp
# installed size: ssp (CPU) ≈ 4.5 GB; ssp-cuda ≈ 7.3 GB. The CUDA env pulls
# the torch cu124 wheel and the NVIDIA runtime shared libraries; the CPU env
# skips all of that.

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

### Install from PyPI / TestPyPI (CLI on top of an existing env)

`sspx` is a thin CLI on top of the `ssp` conda env — the env carries torch,
transformers, datasets, requests, and the rest of the runtime. Install the
env first (step 2 above), then:

```bash
pip install sspx                         # real PyPI (post v0.2.0)
pip install --index-url https://test.pypi.org/simple/ \
            --extra-index-url https://pypi.org/simple/ \
            sspx                         # TestPyPI (pre-release)
```

`sspx version` prints the installed version. A bare `pip install sspx` into
an empty venv is not yet supported — every verb assumes the `ssp` env is
present. The bare-venv install path lands in Chunk 15 alongside a
`sspx env new <cpu|cuda>` bootstrap verb.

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

## Architecture — the sspx engines

`sspx` wraps a lean set of engines that live under `sspx/engines/`. One
engine per stage; the CLI verb dispatches to the matching engine. The
flowchart above shows the data path; the table below maps engine → verb.

| Engine | What it does | sspx entry |
|---------|--------------|------------|
| **`sspx/engines/env_setup/`** | mamba env YAMLs (CPU + CUDA) | `sspx env` / `sspx doctor` |
| **`sspx/engines/data_prep/`** | source corpora → canonical JSONL + 16 kHz mono WAV | `sspx download`, `sspx prep` |
| **`sspx/engines/instance_models/`** | one-utterance-in / one-label-out models | `sspx train instance` |
| **`sspx/engines/frame_models/`** | frame-level models (primary stress, filled pauses) | `sspx train frame` |
| **`sspx/engines/inference/`** | run a trained frame model on a folder of audio | `sspx infer` |

See [`BLUEPRINT.md`](BLUEPRINT.md) for the architecture rules and
[`COMMANDS.md`](COMMANDS.md) for the live CLI example blocks.

### Chapter-by-chapter notebook tour

The pre-`sspx` chapter tree (notebooks, jupytext `.py` twins, and the
`.ipynb` tour for each stage) stays on the **`main`** branch as a frozen
legacy reference — see
[github.com/porupski/slavic-speech-pipeline/tree/main](https://github.com/porupski/slavic-speech-pipeline/tree/main).
On this branch (`ssp-cli`), the engines are extracted and the chapter
dirs are removed; the CLI is the single entry point.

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

Per-language ParlaSpeech audio handles, citations, and per-corpus notes
are registered in
[`sspx/engines/data_prep/dataset_registry.json`](sspx/engines/data_prep/dataset_registry.json).
`sspx download clarin <key>` resolves every handle through it.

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
