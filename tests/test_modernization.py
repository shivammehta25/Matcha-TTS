import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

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
