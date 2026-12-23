# AGENTS.md — working on Matcha-TTS

Guide for AI coding agents and humans working in this repository.
It describes the codebase as it is: layout, environment, commands,
architecture, and behaviour that is easy to get wrong. Verify claims by
running the commands here before relying on them.

## Overview

Matcha-TTS is a non-autoregressive text-to-speech model using conditional
flow matching.

- `matcha/cli.py` — CLI inference, checkpoint loading, waveform output.
- `matcha/app.py` — Gradio demo app.
- `matcha/models/` — Matcha model definition.
- `matcha/hifigan/` — HiFiGAN vocoder (Generator, discriminators, config).
- `matcha/data/` — text/mel data modules.
- `matcha/train.py` + `configs/` — Hydra-based training.
- `benchmarks/` — deterministic synthesis benchmark.
- `app.py` (repo root) — thin entry point for the Gradio app
  (e.g. Hugging Face Spaces); it calls `matcha.app:main`.
- `setup.py` installs `requirements.txt` verbatim as `install_requires`
  and builds the Cython extension
  `matcha/utils/monotonic_align/core.pyx`.

## Environment

- Use `.venv/bin/python` (Python 3.11). The system `python`/`python3`
  (3.12) does not have the project installed.
- `.venv` has no `pip` module (`python -m pip` fails). `uv` is at
  `~/.local/bin/uv` and may not be on `PATH` in non-interactive shells.
- A CUDA GPU is available. `matcha.cli.get_device` selects GPU unless
  `--cpu` / `cpu=True` is given.
- `requirements.txt` declares the supported dependency versions.
  `pyproject.toml` declares build requirements (`Cython`, `numpy`,
  `setuptools`, `wheel`, `packaging`). Keep `requirements.txt`,
  `pyproject.toml`, and the Gradio `sdk_version` in the README
  frontmatter in sync when changing versions.

## Models and cache

- Checkpoints are fetched from the Hugging Face Hub repo
  `shivammehta25/Matcha-TTS-checkpoints` by
  `matcha/utils/hub.py:resolve_checkpoint` (via
  `huggingface_hub.hf_hub_download`) into the standard Hugging Face
  cache (`HF_HOME`, default `~/.cache/huggingface/hub`). Pass
  `local_dir` to `resolve_checkpoint` / `MatchaTTS.from_pretrained` to
  use a flat directory as the cache instead; an existing non-empty
  file there is reused. First use of a model downloads its checkpoint.
- `MatchaTTS.from_pretrained(name, device=...)` loads a pretrained
  model by name; `matcha.cli.load_matcha_by_name` / `load_vocoder_by_name`
  do the same for both model types. Path-based `load_matcha` /
  `load_vocoder` remain for custom checkpoints and local files.
- Two voice models are supported, each with its own vocoder:

  | Voice model | Matcha checkpoint | Vocoder |
  |---|---|---|
  | Multi Speaker (VCTK) | `matcha_vctk.ckpt` | `hifigan_univ_v1` |
  | Single Speaker (LJ Speech) | `matcha_ljspeech.ckpt` | `hifigan_T2_v1` |

- The Gradio app loads models lazily through `ModelManager` in
  `matcha/app.py` and caches each model/vocoder pair after first use.
  Model loading is triggered by synthesis or example use, not at
  import time.

## Running

```bash
# Gradio app (defaults: 0.0.0.0:7860; checkpoints download from the Hub
# into the Hugging Face cache on first use)
MATCHA_HOST=127.0.0.1 PORT=7860 .venv/bin/python app.py

# CLI synthesis — writes utterance_001.wav / .npy to --output_folder,
# and a spectrogram .png to the current directory
.venv/bin/python -m matcha.cli \
    --text "Matcha T T S is fast." --steps 10 --output_folder /tmp/matcha_out

# Hydra config sanity check only (composes the config; does not train)
.venv/bin/python -m matcha.train --cfg job

# Synthesis benchmark (requires a fresh --output path; --checkpoint and
# --vocoder default to the local .cache/matcha_tts/ files if present)
.venv/bin/python benchmarks/benchmark_synthesis.py \
    --output logs/benchmark_new.json
```

Installed entry points: `matcha-tts` (CLI), `matcha-tts-app` (Gradio),
`matcha-tts-get-durations`, `matcha-data-stats`.

## Architecture notes

- **Checkpoint loading.** `load_matcha` uses
  `MatchaTTS.load_from_checkpoint` with `weights_only=False`, because
  checkpoints contain serialized Lightning config objects; only load
  checkpoints from trusted sources. `load_hifigan` loads the HiFiGAN
  `generator` state dict with `weights_only=True` (tensor-only) and
  calls `remove_weight_norm()`; the published vocoder checkpoints use
  legacy `weight_g`/`weight_v` keys, which torch's
  `parametrizations.weight_norm` compat hook accepts on load.
- **Inference mode.** Synthesis must run under `torch.inference_mode()`
  (or `no_grad()`). `cli()`, `app.synthesise_mel`, and the benchmark
  already wrap the model + vocoder calls — preserve that when adding
  new inference entry points.
- **Mel spectrograms.** `librosa.filters.mel` is called with keyword
  arguments (`sr=`, `n_fft=`, `n_mels=`, `fmin=`, `fmax=`). There is one
  implementation, `mel_spectrogram` in `matcha/utils/audio.py`, whose
  basis/window cache is keyed on the full parameter tuple and device.
- **Figures.** `save_figure_to_numpy` in `matcha/utils/utils.py` uses
  `canvas.buffer_rgba()`.
- **diffusers.** The transformer components in
  `matcha/models/components/transformer.py` import from `diffusers`.
  Changing the diffusers version may affect those imports; verify a
  checkpoint still loads after any bump.

## Gradio app

- `create_demo()` in `matcha/app.py` builds the Blocks layout and
  `main()` launches it, reading `MATCHA_HOST`, `PORT`, and
  `MATCHA_SHARE` from the environment.
- The layout has an About panel (description + YouTube embed), a
  "Create speech" input column and an "Output" column, generation
  settings, and an Examples section. Examples use
  `cache_mode="lazy"`, so selecting one runs synthesis for that example
  (loading its model pair on first use).
- `load_model_ui` switches voice model, hides the Speaker ID slider for
  the single-speaker model, and toggles the example sets.
- When changing the app, verify in a browser at desktop and narrow
  widths, and in light and dark mode. The theme and custom CSS are in
  `create_demo()`.

## Verification

- The benchmark uses a fixed seed and synchronises CUDA around each
  measurement; it refuses to overwrite an existing `--output` file.
  See `benchmarks/README.md` for the recorded baseline.
- Hydra training requires a dataset and is not part of routine checks;
  use `--cfg job` to validate configuration only.
- When touching `matcha/cli.py`, `matcha/hifigan/`, or dependencies,
  exercise a real checkpoint end to end (CLI or app) rather than
  relying on imports alone.

## Publishing

- **Always ask before pushing anything to the internet** — GitHub
  (`git push`, PR creation) or Hugging Face (`hf upload`, Space
  updates, repo creation). Do the work locally, verify it, and report
  what is ready; do not push until the owner confirms.

## Design principles

- **Code is the source of truth.** If this file and the code disagree,
  the code wins: change the code, or update this file to match it. Do
  not encode decisions in comments or documentation that the code does
  not reflect.
- **Avoid, don't patch.** If a change needs a special case, a guard, or
  a comment explaining why one exceptional situation is handled
  differently, that is usually a sign the code can be structured better
  so the exception does not arise. Prefer fixing the root cause, moving
  the logic to the right layer, or choosing an API/default that makes
  the case impossible — over adding a one-off workaround. A patch that
  only exists for one case is a smell, not a solution.
- Comments should explain a non-obvious *why*, never restate what the
  code already says, and never be added just to justify a special case.

## Repository hygiene

- `.cache/`, `logs/`, `.gradio/`, and `.venv/` are git-ignored.
- `scripts/run_training.py` and `scripts/train_one_epoch.sh` are local
  helper scripts with a hardcoded absolute path; they are not part of
  the package.
- Clean up stray synthesis artefacts (e.g. `utterance_*.png` written to
  the current directory) before finishing.
