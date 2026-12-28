"""Default MSRS configuration for FDU-fBM."""
from dataclasses import dataclass, asdict
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent


@dataclass
class Config:
    dataset_dir: str = os.environ.get('FDU_FBM_DATASET', str(ROOT / 'data' / 'MSRS_Split'))
    dataset_type: str = 'MSRS'
    seed: int = 42
    num_workers: int = 4
    device: str = 'auto'
    patch_size: int = 256
    num_stages: int = 3
    hurst_index: float = 0.75
    init_alpha: float = 0.1
    init_kappa: float = 5.0
    # False selects the bounded mapping (0.1 -> 0.1019), with gradients stopped.
    is_alpha_fixed: bool = False
    use_dwe: bool = True
    use_fractional: bool = True
    use_txy: bool = True
    use_diffusion: bool = True
    unet_base_channels: int = 32
    lambda_int: float = 1.0
    lambda_ssim: float = 0.5
    lambda_isic: float = 0.2
    stage1_epochs: int = 50
    stage1_batch_size: int = 16
    stage1_lr: float = 1e-4
    noise_time_horizon: float = 1.0
    noise_K_approximation: int = 5
    stage2_epochs: int = 100
    stage2_batch_size: int = 8
    lr_physics_base: float = 1e-4
    lr_unet_prior: float = 1e-6
    checkpoint: str = str(ROOT / 'fusion_K3_H075.pth')

    def data_path(self, split, modality):
        if split not in ('train', 'val', 'test') or modality not in ('ir', 'vi'):
            raise ValueError('Use train/val/test and ir/vi explicitly')
        return str(Path(self.dataset_dir) / split / modality)

    def snapshot(self):
        return asdict(self)


cfg = Config()
