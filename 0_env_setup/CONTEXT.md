# 0_env_setup — create the mamba env

One job: install the `ssp` (CPU) or `ssp-cuda` (GPU) mamba env so every downstream stage runs against the same pinned dependencies.

## Inputs

- **Working (this run):** `../sspx/engines/env_setup/ssp_cpu.yaml` or `../sspx/engines/env_setup/ssp_cuda.yaml` (moved in Chunk 14.2).
- **Reference (every run):** `./README.md`, `./ENV_SETUP.md`.
- **Reference (every run):** `../BLUEPRINT.md` (Hard rules section, reserved GPU field).

Do NOT load archived env specs under a gitignored `backups/` scratch folder (local to the Lenovo; not present in fresh clones).

## Process

1. Pick the target: CPU for Lenovo P16s and anything without a GPU, CUDA for the GPU server.
2. Run `bash ./setup_env_cpu.sh` or `bash ./setup_env_cuda.sh` from this folder.
3. Activate the env: `mamba activate ssp` or `mamba activate ssp-cuda`.
4. (Chunk 4 onward) Install `sspx` in editable mode: `pip install -e ..` from the repo root.

## Outputs

- A named mamba env (`ssp` or `ssp-cuda`) that holds the pinned torch build and transformers version. Not tracked in git.

## Check

- **Who or what checks:** script (one-liner).
- **Pass criterion:** `python -c "import torch; print(torch.__version__)"` prints `2.6.0+cu124` for `ssp-cuda` or the CPU build string for `ssp`. `mamba env list` lists the new env name.
- **On fail:** stop here. Fix the yaml or the setup script before any other stage runs.

## Delegation prompt

Create the `ssp` or `ssp-cuda` mamba env in `0_env_setup/` for slavic-speech-pipeline. Read `0_env_setup/README.md` and `0_env_setup/ENV_SETUP.md`. Pick CPU or CUDA based on the target host. Run the matching `setup_env_*.sh`. Verify with the one-liner `python -c "import torch; print(torch.__version__)"` and `mamba env list`. Do not edit the yaml unless the user asks. Do not commit the env.
