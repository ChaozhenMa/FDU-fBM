"""Quick CPU checks for both phases. No data, checkpoints or optimizer steps required."""
import torch
from config import cfg
from loss import OverallFusionLoss
from model import DualFractionalDUN
from noise_generator import MA_fBM_NoiseGenerator


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = DualFractionalDUN(cfg.num_stages, cfg.hurst_index, cfg.init_alpha, cfg.init_kappa)
    ir = torch.rand(1, 1, 40, 56)
    vi = torch.rand_like(ir)
    generator = MA_fBM_NoiseGenerator(cfg.hurst_index, cfg.noise_K_approximation,
                                      cfg.noise_time_horizon, device="cpu")
    noisy, noise = generator.add_noise(ir, 0.5)
    with torch.no_grad():
        clean_feature, alpha, _ = model.frac_operator(ir, ir)
        noisy_feature, _, _ = model.frac_operator(noisy, noisy)
    hurst = torch.full((ir.size(0),), cfg.hurst_index)
    predicted = model.proximal_block.unet(torch.cat([noisy, noisy_feature - clean_feature], 1), hurst)
    pre = torch.nn.functional.mse_loss(predicted, noise)
    assert torch.isfinite(pre)
    states, wir, wvi = model(ir, vi)
    assert len(states) == len(wir) == len(wvi) == cfg.num_stages
    assert all(frame.shape == ir.shape for frame in states)
    for a, b in zip(wir, wvi):
        torch.testing.assert_close(a + b, torch.ones_like(ir))
    criterion = OverallFusionLoss(lambda_int=cfg.lambda_int, lambda_isic=cfg.lambda_isic,
                                  lambda_ssim=cfg.lambda_ssim)
    total = criterion(states, ir, vi)[0]
    assert torch.isfinite(total)
    total.backward()
    for parameter in model.frac_operator.parameters():
        assert parameter.grad is None
    for block in (model.weight_evolver, model.proximal_block.unet):
        assert any(p.grad is not None for p in block.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print(f"OK: K={cfg.num_stages}, H={cfg.hurst_index}, alpha={alpha.item():.4f}, "
          f"pretraining MSE={pre.item():.6f}, fusion loss={total.item():.6f}")


if __name__ == "__main__":
    main()
