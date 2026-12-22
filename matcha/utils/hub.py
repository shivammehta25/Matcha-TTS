"""Checkpoint resolution via the Hugging Face Hub.

Checkpoints are fetched with ``huggingface_hub.hf_hub_download`` and
cached in the standard Hugging Face cache (``HF_HOME``, default
``~/.cache/huggingface/hub``), with ETag/resume handling included.
Pass ``local_dir`` to use a flat directory as the cache instead; a file
already present there is used as-is, which keeps the old
``MATCHA_HOME/matcha_tts`` layout working for existing installs.
"""

from pathlib import Path

from huggingface_hub import hf_hub_download

CHECKPOINT_REPO = "shivammehta25/Matcha-TTS-checkpoints"

CHECKPOINT_FILES = {
    "matcha_ljspeech": "matcha_ljspeech.ckpt",
    "matcha_vctk": "matcha_vctk.ckpt",
    "hifigan_T2_v1": "hifigan_T2_v1",
    "hifigan_univ_v1": "hifigan_univ_v1",
}


def resolve_checkpoint(name, *, repo_id=CHECKPOINT_REPO, revision=None, cache_dir=None, local_dir=None):
    """Return a local path to the named checkpoint, downloading it if needed.

    ``name`` is a key of ``CHECKPOINT_FILES`` (e.g. ``"matcha_ljspeech"``
    or ``"hifigan_T2_v1"``). With ``local_dir``, files are downloaded flat
    into that directory and a non-empty file already there is reused;
    otherwise the Hugging Face Hub cache (``cache_dir`` or ``HF_HOME``) is
    used.
    """
    try:
        filename = CHECKPOINT_FILES[name]
    except KeyError:
        raise ValueError(f"Unknown checkpoint {name!r}; expected one of {sorted(CHECKPOINT_FILES)}") from None
    if local_dir is not None:
        candidate = Path(local_dir) / filename
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="model",
            revision=revision,
            cache_dir=cache_dir,
            local_dir=local_dir,
        )
    )
