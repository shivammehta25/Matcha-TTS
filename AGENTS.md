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

- Checkpoint location is resolved by `get_user_data_dir()` in
  `matcha/utils/utils.py`: `$MATCHA_HOME/matcha_tts` if `MATCHA_HOME` is
  set, otherwise `~/.local/share/matcha_tts`.
- Two voice models are supported, each with its own vocoder:

  | Voice model | Matcha checkpoint | Vocoder |
  |---|---|---|
  | Multi Speaker (VCTK) | `matcha_vctk.ckpt` | `hifigan_univ_v1` |
  | Single Speaker (LJ Speech) | `matcha_ljspeech.ckpt` | `hifigan_T2_v1` |

- URLs live in `MATCHA_URLS` / `VOCODER_URLS` in `matcha/cli.py`.
  `assert_model_downloaded` downloads a checkpoint from those URLs only
  when it is missing from the cache directory.
- With `MATCHA_HOME="$PWD/.cache"`, all four checkpoints above are
  present in `.cache/matcha_tts/`, so both voice models can be exercised
  without network access. Without `MATCHA_HOME`, expect the first use of
  a model to download its checkpoint.
- The Gradio app loads models lazily through `ModelManager` in
  `matcha/app.py` and caches each model/vocoder pair after first use.
  Model loading is triggered by synthesis or example use, not at
  import time.

## Running

```bash
# Gradio app (MATCHA_HOME selects the cache; defaults: 0.0.0.0:7860)
MATCHA_HOME="$PWD/.cache" MATCHA_HOST=127.0.0.1 PORT=7860 .venv/bin/python app.py

# CLI synthesis — writes utterance_001.wav / .npy to --output_folder,
# and a spectrogram .png to the current directory
MATCHA_HOME="$PWD/.cache" .venv/bin/python -m matcha.cli \
    --text "Matcha T T S is fast." --steps 10 --output_folder /tmp/matcha_out

# Tests
.venv/bin/python -m pytest tests/test_modernization.py -q

# Hydra config sanity check only (composes the config; does not train)
.venv/bin/python -m matcha.train --cfg job

# Synthesis benchmark (requires a fresh --output path)
.venv/bin/python benchmarks/benchmark_synthesis.py \
    --checkpoint .cache/matcha_tts/matcha_ljspeech.ckpt \
    --vocoder .cache/matcha_tts/hifigan_T2_v1 \
    --output logs/benchmark_new.json
```

Installed entry points: `matcha-tts` (CLI), `matcha-tts-app` (Gradio),
`matcha-tts-get-durations`, `matcha-data-stats`.

## Architecture notes

- **Checkpoint loading.** `load_matcha` uses
  `MatchaTTS.load_from_checkpoint`; `load_hifigan` loads the HiFiGAN
  `generator` state dict and calls `remove_weight_norm()`. Both pass
  `weights_only=False` to `torch.load`, because checkpoints contain
  serialized Lightning config objects and legacy HiFiGAN state dicts.
  Only load checkpoints from trusted sources.
- **Legacy HiFiGAN normalisation.** Old checkpoints store norm parameters
  as `weight_g`, `weight_orig`, `weight_u`, and `weight_v`. The model
  code builds layers with `torch.nn.utils.parametrizations.weight_norm`
  and `spectral_norm`. `convert_legacy_norm_state_dict` and
  `remove_weight_norm` in `matcha/hifigan/xutils.py` translate between
  the two formats; keep them consistent if either side changes.
- **Inference mode.** Synthesis must run under `torch.inference_mode()`
  (or `no_grad()`). `cli()`, `app.synthesise_mel`, and the benchmark
  already wrap the model + vocoder calls — preserve that when adding
  new inference entry points.
- **Mel spectrograms.** `librosa.filters.mel` is called with keyword
  arguments (`sr=`, `n_fft=`, `n_mels=`, `fmin=`, `fmax=`). The
  `mel_basis` cache in `matcha/hifigan/meldataset.py` is keyed by
  `fmax` and device.
- **Figures.** `save_figure_to_numpy` in `matcha/utils/utils.py` uses
  `canvas.buffer_rgba()`; the `np.fromstring` path is a fallback.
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

## Testing and verification

- Run `.venv/bin/python -m pytest tests/test_modernization.py -q` after
  any change. The suite covers norm conversion, the mel spectrogram,
  lazy model loading, and demo construction. Parts of it mock model
  loading, so also exercise a real checkpoint end to end (CLI or app)
  when touching `matcha/cli.py`, `matcha/hifigan/`, or dependencies.
- The benchmark uses a fixed seed and synchronises CUDA around each
  measurement; it refuses to overwrite an existing `--output` file.
  See `benchmarks/README.md` for the recorded baseline.
- Hydra training requires a dataset and is not part of routine checks;
  use `--cfg job` to validate configuration only.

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
