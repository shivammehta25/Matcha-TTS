# Synthesis regression benchmark

## Hardware and workload

- GPU: NVIDIA GB10 (DGX Spark), driver 580.178.04
- PyTorch: 2.14.1+cu130
- Input: `Matcha T T S is fast.`
- Checkpoint: official `matcha_ljspeech.ckpt`
- Vocoder: official `hifigan_T2_v1`
- Settings: 10 ODE steps, temperature 0.667, length scale 0.95, seed 1234
- Output duration: 2.2175 seconds
- Method: one warmup followed by three baseline runs and five final runs; CUDA synchronized around each stage

## DGX Spark result

| Measurement | Before update (median) | After update (median) |
| --- | ---: | ---: |
| Matcha model | 0.03007 s | 0.02990 s |
| HiFiGAN vocoder | 0.01428 s | 0.01427 s |
| Total inference | 0.04427 s | 0.04417 s |
| Total RTF | 0.01996 | 0.01992 |

The total median changed by approximately -0.2%, with no meaningful performance regression. Both versions produced finite outputs and exactly the same deterministic hashes on every measured run:

- Mel SHA-256: `1c68faf845adabf73072b17840d54a51339f86a53fe4f057e7d49f0c158f10c4`
- Waveform SHA-256: `a90b1afa98c87c09eac15992ba5998ec029ab66c16819258b5da127639ce1c32`

The after-update run used Gradio 5.50 and Diffusers 0.43 in an isolated environment; the existing training virtualenv was not modified. This is a deterministic inference regression check, not a subjective listening test or a full speech-quality evaluation.

The later HiFiGAN parametrization rewrite also preserved the waveform SHA-256 above while loading the legacy checkpoint format. A one-batch GPU training smoke test and the normalization/Librosa regression tests pass as well.

## Reproducing a run

From the repository root, with the checkpoint and vocoder available:

```bash
python benchmarks/benchmark_synthesis.py \
  --checkpoint /path/to/matcha_ljspeech.ckpt \
  --vocoder /path/to/hifigan_T2_v1 \
  --device cuda \
  --repeats 5 \
  --output logs/benchmark_new.json
```

Use a new output path for each run; the script refuses to overwrite an existing result file.
