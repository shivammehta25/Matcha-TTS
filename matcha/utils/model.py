""" from https://github.com/jaywalnut310/glow-tts """

import numpy as np
import torch


def sequence_mask(length, max_length=None):
    if max_length is None:
        max_length = length.max()
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


def fix_len_compatibility(length, num_downsamplings_in_unet=2):
    factor = torch.scalar_tensor(2).pow(num_downsamplings_in_unet)
    length = (length / factor).ceil() * factor
    if not torch.onnx.is_in_onnx_export():
        return length.int().item()
    else:
        return length


def convert_pad_shape(pad_shape):
    inverted_shape = pad_shape[::-1]
    pad_shape = [item for sublist in inverted_shape for item in sublist]
    return pad_shape


def generate_path(duration, mask):
    device = duration.device

    b, t_x, t_y = mask.shape
    cum_duration = torch.cumsum(duration, 1)
    path = torch.zeros(b, t_x, t_y, dtype=mask.dtype).to(device=device)

    cum_duration_flat = cum_duration.view(b * t_x)
    path = sequence_mask(cum_duration_flat, t_y).to(mask.dtype)
    path = path.view(b, t_x, t_y)
    path = path - torch.nn.functional.pad(path, convert_pad_shape([[0, 0], [1, 0], [0, 0]]))[:, :-1]
    path = path * mask
    return path


def duration_loss(logw, logw_, lengths):
    loss = torch.sum((logw - logw_) ** 2) / torch.sum(lengths)
    return loss


def _to_vector(value, ref_tensor):
    if isinstance(value, (int, float)):
        return torch.tensor(value, dtype=ref_tensor.dtype, device=ref_tensor.device).unsqueeze(-1)
    if isinstance(value, torch.Tensor):
        vector = value.to(device=ref_tensor.device, dtype=ref_tensor.dtype)
    elif isinstance(value, np.ndarray):
        vector = torch.from_numpy(value).to(device=ref_tensor.device, dtype=ref_tensor.dtype)
    elif isinstance(value, list):
        vector = torch.tensor(value, dtype=ref_tensor.dtype, device=ref_tensor.device)
    else:
        raise TypeError(
            f"Unsupported type for mu/std: {type(value).__name__!r}. "
            "Expected int, float, list, numpy.ndarray, or torch.Tensor."
        )
    if vector.ndim <= 1:
        vector = vector.unsqueeze(-1)
    return vector


def normalize(data, mu, std):
    return (data - _to_vector(mu, data)) / _to_vector(std, data)


def denormalize(data, mu, std):
    return data * _to_vector(std, data) + _to_vector(mu, data)
