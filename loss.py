import torch
import torch.nn as nn
import torch.nn.functional as F
class ISICLoss(nn.Module):
    """Penalize the last luminance change and its horizontal and vertical Sobel responses."""

    def __init__(self):
        super().__init__()

    def forward(self, outputs_F):

        if len(outputs_F) < 2:
            return outputs_F[-1].new_zeros(())

        F_K = outputs_F[-1]
        F_K_minus_1 = outputs_F[-2]

        intensity_consistency = F.l1_loss(F_K, F_K_minus_1)

        kernel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=F_K.device).view(1, 1, 3, 3)
        kernel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=F_K.device).view(1, 1, 3, 3)

        grad_K_x = F.conv2d(F_K, kernel_x, padding=1)
        grad_K_y = F.conv2d(F_K, kernel_y, padding=1)
        grad_K_m1_x = F.conv2d(F_K_minus_1, kernel_x, padding=1)
        grad_K_m1_y = F.conv2d(F_K_minus_1, kernel_y, padding=1)

        grad_consistency = F.l1_loss(grad_K_x, grad_K_m1_x) + F.l1_loss(grad_K_y, grad_K_m1_y)

        return intensity_consistency + grad_consistency


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.channel = 1

        coords = torch.arange(window_size, dtype=torch.float32)
        coords -= window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
        g /= g.sum()

        self.window = (g.unsqueeze(1) @ g.unsqueeze(0)).view(1, 1, window_size, window_size)

    def forward(self, img1, img2):
        window = self.window.to(img1.device)
        mu1 = F.conv2d(img1, window, padding=self.window_size // 2)
        mu2 = F.conv2d(img2, window, padding=self.window_size // 2)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, window, padding=self.window_size // 2) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=self.window_size // 2) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=self.window_size // 2) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return 1.0 - ssim_map.mean()


class OverallFusionLoss(nn.Module):
    """Fusion objective in Eqs. (11)-(14), evaluated on luminance."""

    def __init__(self, lambda_isic=0.2, lambda_ssim=0.5, lambda_int=1.0):
        super().__init__()
        self.isic_loss_fn = ISICLoss()
        self.ssim_loss_fn = SSIMLoss()
        self.lambda_int = lambda_int
        self.lambda_isic = lambda_isic
        self.lambda_ssim = lambda_ssim

    def forward(self, outputs_F, ir, vi):
        final = outputs_F[-1]
        isic = self.isic_loss_fn(outputs_F)
        target = torch.max(ir, vi)
        intensity = F.l1_loss(final, target)
        ssim = self.ssim_loss_fn(final, target)
        total = self.lambda_int * intensity + self.lambda_isic * isic + self.lambda_ssim * ssim
        return total, intensity, isic, ssim
