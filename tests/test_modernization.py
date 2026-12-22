import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.utils.parametrizations import weight_norm

from matcha.hifigan.meldataset import mel_spectrogram
from matcha.hifigan.xutils import convert_legacy_norm_state_dict, remove_weight_norm
from matcha.utils.utils import save_figure_to_numpy


def test_save_figure_to_numpy_supports_modern_matplotlib():
    fig, ax = plt.subplots(figsize=(2, 1), dpi=50)
    ax.imshow(np.zeros((4, 5, 3), dtype=np.uint8))

    data = save_figure_to_numpy(fig)
    width, height = fig.canvas.get_width_height()

    assert data.shape == (height, width, 3)
    assert data.dtype == np.uint8
    plt.close(fig)


def test_model_manager_loads_and_caches_on_demand(monkeypatch, tmp_path):
    monkeypatch.setenv("MATCHA_HOME", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from matcha import app

    downloads = []
    loads = []
    monkeypatch.setattr(
        app,
        "assert_model_downloaded",
        lambda path, url: downloads.append((path, url)),
    )
    monkeypatch.setattr(
        app,
        "load_matcha",
        lambda name, path, device: loads.append((name, path, device)) or object(),
    )
    monkeypatch.setattr(
        app,
        "load_vocoder",
        lambda name, path, device: loads.append((name, path, device)) or (object(), object()),
    )

    manager = app.ModelManager(tmp_path, torch.device("cpu"))
    assert manager._cache == {}

    first = manager.get("matcha_ljspeech", "hifigan_T2_v1")
    second = manager.get("matcha_ljspeech", "hifigan_T2_v1")

    assert first is second
    assert len(downloads) == 2
    assert len(loads) == 2
    assert downloads[0][0] == tmp_path / "matcha_ljspeech.ckpt"
    assert downloads[1][0] == tmp_path / "hifigan_T2_v1"

    single_speaker_update = app.load_model_ui("Single Speaker (LJ Speech)", "text")
    assert single_speaker_update[2]["value"] == 0
    assert single_speaker_update[2]["visible"] is False


def test_legacy_normalization_keys_convert_and_remove():
    state = {
        "conv.weight_g": torch.ones(1),
        "conv.weight_v": torch.ones(1),
        "spec.weight_orig": torch.ones(1),
        "spec.weight_u": torch.ones(1),
        "spec.weight_v": torch.ones(1),
    }
    converted = convert_legacy_norm_state_dict(state)

    assert set(converted) == {
        "conv.parametrizations.weight.original0",
        "conv.parametrizations.weight.original1",
        "spec.parametrizations.weight.original",
        "spec.parametrizations.weight.0._u",
        "spec.parametrizations.weight.0._v",
    }

    module = weight_norm(torch.nn.Conv1d(2, 3, 3))
    remove_weight_norm(module)
    assert "weight" in module.state_dict()
    assert not hasattr(module, "parametrizations")


def test_hifigan_mel_uses_current_librosa_api():
    torch.manual_seed(0)
    mel = mel_spectrogram(torch.randn(1, 1024), 256, 8, 22050, 64, 256, 0, 8000)

    assert mel.shape == (1, 8, 16)
    assert torch.isfinite(mel).all()


def test_demo_constructs_without_loading_models(monkeypatch, tmp_path):
    monkeypatch.setenv("MATCHA_HOME", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from matcha import app

    demo = app.create_demo()

    assert demo is not None
    assert not app.MODEL_MANAGER._cache


def test_demo_layout_keeps_input_and_output_side_by_side(monkeypatch, tmp_path):
    """Regression test: the main/output grids must be rows on desktop.

    They previously forced ``flex-direction: column`` at every viewport,
    stacking the input and output panels full-width despite the 7/5
    column scales. Columns are only allowed inside the narrow-viewport
    media query.
    """
    monkeypatch.setenv("MATCHA_HOME", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from matcha import app

    demo = app.create_demo()
    base_css = demo.config["css"].split("@media (max-width", 1)[0]

    assert ".matcha-main-grid { flex-direction: row" in base_css
    # The audio and mel spectrogram stack inside the narrower output column.
    assert ".matcha-output-grid { flex-direction: column" in base_css
    assert ".matcha-main-grid { flex-direction: column" not in base_css

    accordions = {
        c["props"].get("label"): c["props"].get("open")
        for c in demo.config["components"]
        if c.get("type") == "accordion"
    }
    assert accordions == {"Generation settings": True, "Examples": True}
