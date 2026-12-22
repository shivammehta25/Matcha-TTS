"""Reproducible Matcha-TTS synthesis benchmark.

Run from the repository root, for example:
    .venv/bin/python benchmarks/benchmark_synthesis.py \
        --checkpoint .cache/matcha_ljspeech.ckpt \
        --vocoder .cache/hifigan_T2_v1 \
        --device cuda --output logs/benchmark_baseline_gpu.json

The output file is never overwritten implicitly. Use a new path for each run.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from matcha.cli import load_matcha, load_vocoder, process_text, to_waveform

SAMPLE_RATE = 22050
HOP_LENGTH = 256


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=".cache/matcha_ljspeech.ckpt")
    parser.add_argument("--vocoder", default=".cache/hifigan_T2_v1")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--text", default="Matcha T T S is fast.")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.667)
    parser.add_argument("--length-scale", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1:
        parser.error("--steps and --repeats must be positive")
    if args.output.exists():
        parser.error(f"refusing to overwrite existing output: {args.output}")
    return args


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def sha256(tensor):
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def run_once(model, vocoder, denoiser, processed, device, args):
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    synchronize(device)

    start = time.perf_counter()
    output = model.synthesise(
        processed["x"],
        processed["x_lengths"],
        n_timesteps=args.steps,
        temperature=args.temperature,
        spks=None,
        length_scale=args.length_scale,
    )
    synchronize(device)
    model_seconds = time.perf_counter() - start

    start = time.perf_counter()
    output["waveform"] = to_waveform(output["mel"], vocoder, denoiser)
    synchronize(device)
    vocoder_seconds = time.perf_counter() - start

    mel = output["mel"]
    waveform = output["waveform"]
    audio_seconds = mel.shape[-1] * HOP_LENGTH / SAMPLE_RATE
    total_seconds = model_seconds + vocoder_seconds
    return {
        "steps": args.steps,
        "model_seconds": model_seconds,
        "vocoder_seconds": vocoder_seconds,
        "total_seconds": total_seconds,
        "audio_seconds": audio_seconds,
        "model_rtf": model_seconds / audio_seconds,
        "total_rtf": total_seconds / audio_seconds,
        "mel_shape": list(mel.shape),
        "waveform_shape": list(waveform.shape),
        "finite": bool(torch.isfinite(mel).all() and torch.isfinite(waveform).all()),
        "mel_sha256": sha256(mel),
        "waveform_sha256": sha256(waveform),
    }


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    model = load_matcha("benchmark", args.checkpoint, device)
    vocoder, denoiser = load_vocoder("hifigan_T2_v1", args.vocoder, device)
    processed = process_text(1, args.text, device)

    # Warm up kernels and the vocoder before collecting measurements.
    run_once(model, vocoder, denoiser, processed, device, args)
    runs = [
        run_once(model, vocoder, denoiser, processed, device, args)
        for _ in range(args.repeats)
    ]

    result = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "checkpoint": args.checkpoint,
        "vocoder": args.vocoder,
        "text": args.text,
        "temperature": args.temperature,
        "length_scale": args.length_scale,
        "seed": args.seed,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
