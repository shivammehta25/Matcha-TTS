""" from https://github.com/jik876/hifi-gan """

import glob
import os

import matplotlib
import torch
from torch.nn.utils import remove_weight_norm as _legacy_remove_weight_norm
from torch.nn.utils.parametrize import remove_parametrizations
from torch.nn.utils.parametrizations import spectral_norm, weight_norm

matplotlib.use("Agg")
import matplotlib.pylab as plt


def plot_spectrogram(spectrogram):
    fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower", interpolation="none")
    plt.colorbar(im, ax=ax)

    fig.canvas.draw()
    plt.close()

    return fig


def init_weights(m, mean=0.0, std=0.01):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(mean, std)


def apply_weight_norm(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        weight_norm(m)


def remove_weight_norm(module, name="weight"):
    """Remove either legacy or parametrized weight normalization."""
    if hasattr(module, "parametrizations") and name in module.parametrizations:
        remove_parametrizations(module, name)
    else:
        _legacy_remove_weight_norm(module, name)


def convert_legacy_norm_state_dict(state_dict):
    """Convert old HiFiGAN normalization keys to parametrization keys."""
    converted = {}
    for key, value in state_dict.items():
        if key.endswith("weight_g"):
            key = key[: -len("weight_g")] + "parametrizations.weight.original0"
        elif key.endswith("weight_orig"):
            key = key[: -len("weight_orig")] + "parametrizations.weight.original"
        elif key.endswith("weight_u"):
            key = key[: -len("weight_u")] + "parametrizations.weight.0._u"
        elif key.endswith("weight_v"):
            prefix = key[: -len("weight_v")]
            if f"{prefix}weight_orig" in state_dict:
                key = prefix + "parametrizations.weight.0._v"
            else:
                key = prefix + "parametrizations.weight.original1"
        converted[key] = value
    return converted


def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


def load_checkpoint(filepath, device):
    assert os.path.isfile(filepath)
    print(f"Loading '{filepath}'")
    checkpoint_dict = torch.load(filepath, map_location=device, weights_only=False)
    print("Complete.")
    return checkpoint_dict


def save_checkpoint(filepath, obj):
    print(f"Saving checkpoint to {filepath}")
    torch.save(obj, filepath)
    print("Complete.")


def scan_checkpoint(cp_dir, prefix):
    pattern = os.path.join(cp_dir, prefix + "????????")
    cp_list = glob.glob(pattern)
    if len(cp_list) == 0:
        return None
    return sorted(cp_list)[-1]
