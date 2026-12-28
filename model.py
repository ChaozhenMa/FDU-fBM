import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from config import cfg


class TwoTierAdaptiveFractionalOperator(nn.Module):
    """Finite GL features with gradient-dependent spatial attenuation."""

    def __init__(self, init_alpha=0.1, init_kappa=5.0):
        super(TwoTierAdaptiveFractionalOperator, self).__init__()

        # Preserve checkpoint keys. Detaching the structural condition blocks gradients
        # to both raw parameters in the fusion objective.
        self.raw_alpha = nn.Parameter(torch.tensor(self._inv_sigmoid(init_alpha, min_v=0.1, max_v=2.0)))

        self.raw_kappa = nn.Parameter(torch.tensor(math.log(init_kappa)))

        self.register_buffer("sobel_x", self._get_sobel_kernel(direction='x'))
        self.register_buffer("sobel_y", self._get_sobel_kernel(direction='y'))

    def _inv_sigmoid(self, val, min_v, max_v):
        norm_val = (val - min_v) / (max_v - min_v)

        norm_val = max(min(norm_val, 0.999), 0.001)
        return math.log(norm_val / (1.0 - norm_val))

    def _get_sobel_kernel(self, direction='x'):
        if direction == 'x':
            kernel = torch.tensor([[-1.0, 0.0, 1.0],
                                   [-2.0, 0.0, 2.0],
                                   [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        else:
            kernel = torch.tensor([[-1.0, -2.0, -1.0],
                                   [0.0, 0.0, 0.0],
                                   [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        return kernel

    def _generate_dynamic_gl_kernel(self, alpha):
        """Build four centered 5 x 5 stencils, each with three finite GL coefficients."""
        zero = torch.zeros_like(alpha)

        w_0 = torch.ones_like(alpha)
        w_1 = -alpha
        w_2 = alpha * (alpha - 1.0) / 2.0

        row_zeros = torch.stack([zero, zero, zero, zero, zero])

        row_left = torch.stack([w_2, w_1, w_0, zero, zero])
        kernel_left = torch.stack([row_zeros, row_zeros, row_left, row_zeros, row_zeros])

        row_right = torch.stack([zero, zero, w_0, w_1, w_2])
        kernel_right = torch.stack([row_zeros, row_zeros, row_right, row_zeros, row_zeros])

        kernel_up = kernel_left.transpose(0, 1)
        kernel_down = kernel_right.transpose(0, 1)

        dynamic_kernel = torch.stack([kernel_left, kernel_right, kernel_up, kernel_down]).unsqueeze(1)
        return dynamic_kernel

    def _compute_T_matrix(self, F_prev, kappa):
        """Attenuate responses using local Sobel energy normalized by the per-image mean."""
        grad_x = F.conv2d(F_prev, self.sobel_x, padding=1)
        grad_y = F.conv2d(F_prev, self.sobel_y, padding=1)
        grad_mag_sq = grad_x ** 2 + grad_y ** 2

        # Eqs. (4a) and (4b): normalize separately for each image.
        mean_grad = torch.mean(grad_mag_sq, dim=[1, 2, 3], keepdim=True)
        E_norm = grad_mag_sq / (mean_grad * 5.0 + 1e-6)

        T_xy = 1.0 / (1.0 + kappa * E_norm)
        return T_xy

    def forward(self, X, guide_image):

        alpha_k = torch.sigmoid(self.raw_alpha) * 1.9 + 0.1

        if not getattr(cfg, 'use_fractional', True):
            alpha_k = torch.tensor(1.0, device=X.device, dtype=X.dtype)
        elif getattr(cfg, 'is_alpha_fixed', False):
            fixed_alpha = torch.tensor(cfg.init_alpha, device=X.device, dtype=X.dtype)
            alpha_k = fixed_alpha.detach()

        kappa_k = torch.exp(self.raw_kappa)
        frac_kernel = self._generate_dynamic_gl_kernel(alpha_k)
        frac_out = F.conv2d(X, frac_kernel, padding=2)
        frac_grad_mag = torch.sqrt(torch.sum(frac_out ** 2, dim=1, keepdim=True) + 1e-6)

        if getattr(cfg, 'use_txy', True):
            T_xy = self._compute_T_matrix(guide_image, kappa_k)
        else:
            T_xy = torch.ones_like(frac_grad_mag)

        adaptive_frac_grad = T_xy * frac_grad_mag
        return adaptive_frac_grad, alpha_k, T_xy


class DynamicWeightEvolver(nn.Module):
    """Estimate complementary pixelwise weights from IR, visible and previous fused luminance."""

    def __init__(self, in_channels=3, mid_channels=32):
        super(DynamicWeightEvolver, self).__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.PReLU(),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, groups=4),
            nn.PReLU()
        )

        self.weight_predictor = nn.Sequential(
            nn.Conv2d(mid_channels, 2, kernel_size=1),
            nn.Softmax(dim=1)
        )

    def forward(self, I_1, I_2, F_prev):

        concat_inputs = torch.cat([I_1, I_2, F_prev], dim=1)
        features = self.feature_extractor(concat_inputs)
        weights = self.weight_predictor(features)

        W_1 = weights[:, 0:1, :, :]
        W_2 = weights[:, 1:2, :, :]
        return W_1, W_2


class ContinuousSinusoidalEmbedding(nn.Module):
    """Encode the Hurst index as a vector of sine and cosine features."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, h):

        h_scaled = h * 1000.0
        device = h.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = h_scaled[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class ConditionedResBlock(nn.Module):
    """Apply H-dependent channelwise scale and shift between two convolutions."""

    def __init__(self, in_channels, out_channels, emb_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.act = nn.SiLU()

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)

        self.emb_proj = nn.Linear(emb_channels, out_channels * 2)

        self.shortcut = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x, emb):
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.act(h)

        emb_out = self.emb_proj(emb)
        scale, shift = torch.chunk(emb_out, 2, dim=-1)

        scale = scale.unsqueeze(-1).unsqueeze(-1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)

        h = h * (1.0 + scale) + shift

        h = self.conv2(h)
        h = self.norm2(h)

        return h + self.shortcut(x)


class LightweightConditionalUNet(nn.Module):
    """Shared conditional U-Net for noise prediction and deterministic residual correction."""

    def __init__(self, in_channels=2, out_channels=1, base_channels=32):
        super().__init__()

        emb_dim = base_channels * 4
        self.hurst_mlp = nn.Sequential(
            ContinuousSinusoidalEmbedding(base_channels),
            nn.Linear(base_channels, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim)
        )

        self.init_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        self.down1 = ConditionedResBlock(base_channels, base_channels * 2, emb_dim)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = ConditionedResBlock(base_channels * 2, base_channels * 2, emb_dim)
        self.pool2 = nn.MaxPool2d(2)

        self.mid = ConditionedResBlock(base_channels * 2, base_channels * 2, emb_dim)

        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.up_conv1 = ConditionedResBlock(base_channels * 4, base_channels * 2, emb_dim)

        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.up_conv2 = ConditionedResBlock(base_channels * 4, base_channels, emb_dim)

        self.out_conv = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x, hurst_index):
        """Process two input channels and a batch of Hurst indices."""
        emb = self.hurst_mlp(hurst_index)

        x0 = self.init_conv(x)

        x1 = self.down1(x0, emb)
        x1_pool = self.pool1(x1)

        x2 = self.down2(x1_pool, emb)
        x2_pool = self.pool2(x2)

        x_mid = self.mid(x2_pool, emb)

        x_up1 = self.up1(x_mid)

        if x_up1.shape != x2.shape:
            x_up1 = F.interpolate(x_up1, size=x2.shape[2:], mode='bilinear', align_corners=False)
        x_up1 = torch.cat([x_up1, x2], dim=1)
        x_up1 = self.up_conv1(x_up1, emb)

        x_up2 = self.up2(x_up1)
        if x_up2.shape != x1.shape:
            x_up2 = F.interpolate(x_up2, size=x1.shape[2:], mode='bilinear', align_corners=False)
        x_up2 = torch.cat([x_up2, x1], dim=1)
        x_up2 = self.up_conv2(x_up2, emb)

        out = self.out_conv(x_up2)

        return out


class MA_fBM_ProximalBlock(nn.Module):
    """Residual correction, Eq. (9). The historical name is kept for checkpoint compatibility."""

    def __init__(self, in_channels=1, cond_channels=1, base_channels=32):
        super(MA_fBM_ProximalBlock, self).__init__()

        self.lambda_2 = nn.Parameter(torch.tensor(0.1))

        self.unet = LightweightConditionalUNet(
            in_channels=in_channels + cond_channels,
            out_channels=in_channels,
            base_channels=base_channels
        )

    def forward(self, F_gd, frac_res_cond, hurst_index):
        """Subtract the scaled U-Net residual from the intermediate estimate."""
        x_input = torch.cat([F_gd, frac_res_cond], dim=1)

        score_update = self.unet(x_input, hurst_index)

        F_prox = F_gd - self.lambda_2 * score_update
        return F_prox


class DualFractionalDUN(nn.Module):
    """Unroll the source-fidelity update and residual correction for K stages."""

    def __init__(self, num_stages=3, hurst_index=0.75, init_alpha=0.1, init_kappa=5.0):
        super(DualFractionalDUN, self).__init__()
        self.K = num_stages
        self.hurst_index = hurst_index
        self.init_alpha = float(init_alpha)
        self.init_kappa = float(init_kappa)

        self.weight_evolver = DynamicWeightEvolver(in_channels=3)
        self.frac_operator = TwoTierAdaptiveFractionalOperator(
            init_alpha=self.init_alpha,
            init_kappa=self.init_kappa
        )
        self.proximal_block = MA_fBM_ProximalBlock(in_channels=1, cond_channels=1)

        self.etas = nn.ParameterList([nn.Parameter(torch.tensor(0.05)) for _ in range(self.K)])
        self.betas = nn.ParameterList([nn.Parameter(torch.tensor(0.01)) for _ in range(self.K)])

    def forward(self, I_1, I_2, return_T=False):
        F_k = (I_1 + I_2) / 2.0

        with torch.no_grad():

            frac_I_1, _, T_ir = self.frac_operator(I_1, guide_image=I_1)
            frac_I_2, _, T_vi = self.frac_operator(I_2, guide_image=I_2)
            # Reuse this source reference at every stage.
            frac_target = torch.max(frac_I_1, frac_I_2)

        outputs_F, outputs_W1, outputs_W2 = [], [], []

        for k in range(self.K):

            if getattr(cfg, 'use_dwe', True):
                W_1_k, W_2_k = self.weight_evolver(I_1, I_2, F_k)
            else:
                W_1_k = torch.full_like(I_1, 0.5)
                W_2_k = torch.full_like(I_2, 0.5)

            outputs_W1.append(W_1_k)
            outputs_W2.append(W_2_k)

            # Eq. (3): explicit source-fidelity update.
            data_grad = W_1_k * (F_k - I_1) + W_2_k * (F_k - I_2)
            F_gd = F_k - self.etas[k] * (data_grad - self.betas[k] * F_k)

            if getattr(cfg, 'use_diffusion', True):
                frac_F_gd, alpha_k, T_xy = self.frac_operator(F_gd, guide_image=F_k)
                # Eq. (6): detach only the condition. F_gd also enters the U-Net directly.
                frac_res_cond = (frac_F_gd - frac_target).detach()

                b_size = I_1.size(0)
                hurst_tensor = torch.full((b_size,), self.hurst_index, device=I_1.device)
                F_k = self.proximal_block(F_gd, frac_res_cond, hurst_tensor)
            else:
                F_k = F_gd

            outputs_F.append(F_k)

        if return_T:
            return outputs_F, outputs_W1, outputs_W2, T_ir, T_vi

        return outputs_F, outputs_W1, outputs_W2
