"""Train the conditional U-Net and jointly optimize the unfolding network."""

import torch
import torch.optim as optim
from tqdm import tqdm
import os

from model import DualFractionalDUN, LightweightConditionalUNet
from loss import OverallFusionLoss
from config import cfg
from dataset import MultiModalFusionDataset
from utils import build_dataloader
from model import TwoTierAdaptiveFractionalOperator
from noise_generator import MA_fBM_NoiseGenerator


def validate_stage1(unet_model, dataloader, noise_generator, frac_operator, device):
    unet_model.eval()
    criterion = torch.nn.MSELoss()
    val_loss = 0.0
    with torch.no_grad():
        for batch in dataloader:
            x_clean = batch['ir'].to(device)
            t = torch.rand(1).item() * noise_generator.time_horizon
            x_noisy, added_noise = noise_generator.add_noise(x_clean, t)
            frac_clean, _, _ = frac_operator(x_clean, guide_image=x_clean)
            frac_noisy, _, _ = frac_operator(x_noisy, guide_image=x_noisy)
            frac_res_cond = (frac_noisy - frac_clean).detach()
            b_size = x_clean.size(0)
            hurst_tensor = torch.full((b_size,), noise_generator.hurst, device=device)
            x_input = torch.cat([x_noisy, frac_res_cond], dim=1)
            predicted_noise = unet_model(x_input, hurst_tensor)
            loss = criterion(predicted_noise, added_noise)
            val_loss += loss.item()
    return val_loss / len(dataloader)


def validate_stage2(model, dataloader, overall_criterion, device):
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in dataloader:
            I_1 = batch['ir'].to(device)
            I_2 = batch['vi'].to(device)
            outputs_F, _, _ = model(I_1, I_2)

            total_loss, _, _, _ = overall_criterion(outputs_F, I_1, I_2)
            val_loss += total_loss.item()
    return val_loss / len(dataloader)


def train_stage1_pretrain(unet_model, train_loader, val_loader, noise_generator, frac_operator, epochs, device,
                          save_path):
    optimizer = optim.AdamW(unet_model.parameters(), lr=cfg.stage1_lr, weight_decay=1e-4)
    criterion = torch.nn.MSELoss()
    best_val_loss = float('inf')

    for epoch in range(epochs):
        unet_model.train()
        frac_operator.eval()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Stage 1 Train [Epoch {epoch + 1}/{epochs}]")

        for batch in pbar:
            x_clean = batch['ir'].to(device)
            t = torch.rand(1).item() * noise_generator.time_horizon
            x_noisy, added_noise = noise_generator.add_noise(x_clean, t)
            with torch.no_grad():
                frac_clean, _, _ = frac_operator(x_clean, guide_image=x_clean)
                frac_noisy, _, _ = frac_operator(x_noisy, guide_image=x_noisy)
                frac_res_cond = (frac_noisy - frac_clean).detach()
            b_size = x_clean.size(0)
            hurst_tensor = torch.full((b_size,), noise_generator.hurst, device=device)
            x_input = torch.cat([x_noisy, frac_res_cond], dim=1)
            predicted_noise = unet_model(x_input, hurst_tensor)
            loss = criterion(predicted_noise, added_noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix({'Train MSE': f"{loss.item():.4f}"})

        val_loss = validate_stage1(unet_model, val_loader, noise_generator, frac_operator, device)
        print(
            f"Stage 1 Epoch {epoch + 1} | Train Loss: {train_loss / len(train_loader):.4f} | Val Loss: {val_loss:.4f}")
        torch.save(unet_model.state_dict(), os.path.join(save_path, "unet_pretrain_latest.pth"))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(unet_model.state_dict(), os.path.join(save_path, "unet_pretrain_best.pth"))
            print(f"--> Best model saved with Val Loss: {best_val_loss:.4f}")


def train_stage2_joint(model, train_loader, val_loader, epochs, device, save_path, pretrained_unet_path=None):
    if cfg.use_diffusion:
        if not pretrained_unet_path or not os.path.isfile(pretrained_unet_path):
            raise FileNotFoundError('Joint training requires a pretrained U-Net.')
        model.proximal_block.unet.load_state_dict(
            torch.load(pretrained_unet_path, map_location=device, weights_only=True))
        print("Loaded pretrained U-Net weights.")

    unet_params, physics_params = [], []
    for name, param in model.named_parameters():
        if "unet" in name:
            unet_params.append(param)
        else:
            physics_params.append(param)

    opt_params = [{'params': physics_params, 'lr': cfg.lr_physics_base}]
    if cfg.use_diffusion:
        opt_params.append({'params': unet_params, 'lr': cfg.lr_unet_prior})

    optimizer = optim.AdamW(opt_params, weight_decay=1e-4)

    overall_criterion = OverallFusionLoss(
        lambda_isic=cfg.lambda_isic,
        lambda_ssim=cfg.lambda_ssim,
        lambda_int=cfg.lambda_int
    ).to(device)

    best_val_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Stage 2 Train [Epoch {epoch + 1}/{epochs}]")

        for batch in pbar:
            I_1 = batch['ir'].to(device)
            I_2 = batch['vi'].to(device)
            outputs_F, _, _ = model(I_1, I_2)

            total_loss, loss_int, loss_isic, loss_ssim = overall_criterion(
                outputs_F, I_1, I_2
            )

            if not torch.isfinite(total_loss):
                raise FloatingPointError(f"Nonfinite fusion loss at epoch {epoch + 1}")

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += total_loss.item()
            pbar.set_postfix({
                'Total': f"{total_loss.item():.3f}",
                'Int': f"{loss_int.item():.3f}",
                'ISIC': f"{loss_isic.item():.3f}",
                'SSIM': f"{loss_ssim.item():.3f}"
            })

        val_loss = validate_stage2(model, val_loader, overall_criterion, device)
        print(
            f"Stage 2 Epoch {epoch + 1} | Train Loss: {train_loss / len(train_loader):.4f} | Val Loss: {val_loss:.4f}")
        torch.save(model.state_dict(), os.path.join(save_path, "dual_frac_dun_latest.pth"))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(save_path, "dual_frac_dun_best.pth"))
            print(f"--> Best model saved with Val Total Loss: {best_val_loss:.4f}")



def main():
    import argparse
    from pathlib import Path
    import json
    import random
    import numpy as np
    from runtime_io import select_device, empty_output
    from config import ROOT

    ap = argparse.ArgumentParser(description='Train FDU-fBM on paired infrared and visible images.')
    ap.add_argument('--dataset-root', type=Path, default=Path(cfg.dataset_dir))
    ap.add_argument('--out', type=Path, default=ROOT/'runs/new_training')
    ap.add_argument('--phase', choices=['both','pretrain','joint'], default='both')
    ap.add_argument('--pretrained', type=Path, help='Phase I state_dict, required for --phase joint')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--workers', type=int, default=cfg.num_workers)
    ap.add_argument('--seed', type=int, default=cfg.seed)
    ap.add_argument('--dry-run', action='store_true', help='Inspect settings and dataset counts; no forward, training or output writes')
    args = ap.parse_args()
    cfg.dataset_dir = str(args.dataset_root.resolve())
    cfg.device = str(select_device(args.device))
    cfg.num_workers, cfg.seed = args.workers, args.seed
    for split in ['train','val']:
        for modality in ['ir','vi']:
            if not Path(cfg.data_path(split,modality)).is_dir():
                ap.error(f'Missing dataset directory: {cfg.data_path(split,modality)}')
    if args.phase == 'joint' and (args.pretrained is None or not args.pretrained.is_file()):
        ap.error('Joint training requires an existing pretraining checkpoint')
    datasets = {
        split: MultiModalFusionDataset(cfg.data_path(split,'ir'),cfg.data_path(split,'vi'),
                                       dataset_type=cfg.dataset_type,patch_size=cfg.patch_size,is_train=split=='train')
        for split in ['train','val']
    }
    if args.dry_run:
        print(json.dumps({'phase':args.phase,'config':cfg.snapshot(),'pairs':{k:len(v) for k,v in datasets.items()},
                          'action':'read-only dry run; no training or forward executed'},ensure_ascii=False,indent=2))
        return
    if args.phase in ('both', 'pretrain') and len(datasets['train']) < cfg.stage1_batch_size:
        ap.error('Insufficient training pairs for one Phase I batch')
    if args.phase in ('both', 'joint') and len(datasets['train']) < cfg.stage2_batch_size:
        ap.error('Insufficient training pairs for one Phase II batch')
    protected = (ROOT/'weights').resolve()
    requested = args.out.resolve()
    if requested == protected or protected in requested.parents:
        ap.error('Training output must be outside the packaged weights directory')
    out = empty_output(args.out)
    cfg.stage1_save_dir = str(out/'stage1_pretrain')
    cfg.stage2_save_dir = str(out/'stage2_joint')
    Path(cfg.stage1_save_dir).mkdir()
    Path(cfg.stage2_save_dir).mkdir()
    (out/'run_config.json').write_text(json.dumps({'phase':args.phase,'config':cfg.snapshot(),
                                                'note':'The seed controls this run. Hardware and library versions can affect results.'},
                                               ensure_ascii=False,indent=2),encoding='utf-8')

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    train_s1 = build_dataloader(datasets['train'],cfg.stage1_batch_size,True,cfg.num_workers,cfg.seed)
    val_s1 = build_dataloader(datasets['val'],max(1,cfg.stage1_batch_size//2),False,cfg.num_workers,cfg.seed)
    train_s2 = build_dataloader(datasets['train'],cfg.stage2_batch_size,True,cfg.num_workers,cfg.seed)
    val_s2 = build_dataloader(datasets['val'],max(1,cfg.stage2_batch_size//2),False,cfg.num_workers,cfg.seed)
    if args.phase in ['both','pretrain']:
        unet = LightweightConditionalUNet(in_channels=2,out_channels=1,base_channels=cfg.unet_base_channels).to(cfg.device)
        noise = MA_fBM_NoiseGenerator(hurst=cfg.hurst_index,K=cfg.noise_K_approximation,
                                     time_horizon=cfg.noise_time_horizon,device=cfg.device)
        operator = TwoTierAdaptiveFractionalOperator(init_alpha=cfg.init_alpha,init_kappa=cfg.init_kappa).to(cfg.device)
        train_stage1_pretrain(unet,train_s1,val_s1,noise,operator,cfg.stage1_epochs,cfg.device,cfg.stage1_save_dir)
        pretrained = Path(cfg.stage1_save_dir)/'unet_pretrain_best.pth'
    else:
        pretrained = args.pretrained
    if args.phase in ['both','joint']:
        model = DualFractionalDUN(num_stages=cfg.num_stages,hurst_index=cfg.hurst_index,
                                  init_alpha=cfg.init_alpha,init_kappa=cfg.init_kappa).to(cfg.device)
        train_stage2_joint(model,train_s2,val_s2,cfg.stage2_epochs,cfg.device,cfg.stage2_save_dir,str(pretrained))


if __name__ == '__main__':
    main()
