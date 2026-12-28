"""Checkpoint loading, aligned input handling and luminance reconstruction."""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_device(value='auto'):
    if value != 'auto':
        return torch.device(value)
    # Some Windows CUDA builds report availability even when all GPUs are hidden.
    use_cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
    return torch.device('cuda' if use_cuda else 'cpu')


def load_model(checkpoint, device):
    from config import cfg
    from model import DualFractionalDUN
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if isinstance(state, dict) and 'checkpoint_format_version' in state:
        raise ValueError('Expected a plain FDU-fBM state_dict.')
    if not isinstance(state, dict) or not state or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError('Expected a tensor-only fusion state_dict')
    net = DualFractionalDUN(num_stages=cfg.num_stages, hurst_index=cfg.hurst_index,
                           init_alpha=cfg.init_alpha, init_kappa=cfg.init_kappa).to(device)
    net.load_state_dict(state, strict=True)
    net.eval()
    return net


def read_pair(ir_path, vi_path, device):
    with Image.open(ir_path) as im:
        ir = np.asarray(im.convert('RGB').convert('YCbCr'), dtype=np.float32) / 255.0
    with Image.open(vi_path) as im:
        vi = np.asarray(im.convert('RGB').convert('YCbCr'), dtype=np.float32) / 255.0
    if ir.shape != vi.shape:
        raise ValueError('Aligned inputs must have the same dimensions; no resizing is applied')
    height, width = ir.shape[:2]
    ph, pw = (-height) % 8, (-width) % 8
    padding = (pw//2, pw-pw//2, ph//2, ph-ph//2)
    def tensor(a):
        value = torch.from_numpy(a.copy())[None, None].to(device)
        return F.pad(value, padding, mode='reflect') if ph or pw else value
    return tensor(ir[:, :, 0]), tensor(vi[:, :, 0]), tensor(vi[:, :, 1]), tensor(vi[:, :, 2]), (height, width, padding)


def crop(tensor, info):
    height, width, padding = info
    return tensor[..., padding[2]:padding[2]+height, padding[0]:padding[0]+width]


def output_u8(y, cb, cr, color=True):
    # BT.601 color conversion and round-to-nearest uint8 output.
    if color:
        cb, cr = cb - 128.0/255.0, cr - 128.0/255.0
        rgb = torch.cat([y + 1.402*cr, y - 0.344136*cb - 0.714136*cr, y + 1.772*cb], dim=1)
    else:
        rgb = y.repeat(1, 3, 1, 1)
    return rgb.clamp(0, 1).mul(255).add(0.5).clamp(0, 255)[0].permute(1, 2, 0).to('cpu', torch.uint8).numpy()


def empty_output(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'Use a new empty output directory: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path
