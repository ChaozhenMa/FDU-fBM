"""MA-fBM marginal scales for pretraining. See the FDBM weight construction in optimal_weights.py."""
import torch
import torch.special as ts


class MA_fBM_NoiseGenerator:
    """Compute marginal noise scales for infrared denoising pretraining."""

    def __init__(self, hurst=0.7, K=5, time_horizon=1.0, device='cuda'):
        self.device = device
        self.hurst = hurst
        self.K = K
        self.time_horizon = time_horizon

        self.gamma = self._gamma_by_r(K, r=2.5)

        self.omega = self._omega_optimized()

    def _gamma_by_r(self, num_k, r=2.5):

        n = torch.arange(1, num_k + 1, device=self.device)
        return r ** (n - num_k / 2.0)

    def _omega_optimized(self):
        """Compute the finite approximation weights following FDBM (optimal_weights.py)."""
        gamma = self.gamma.double()
        time_h = torch.tensor(self.time_horizon, device=self.device).double()
        hurst_val = torch.tensor(self.hurst, device=self.device).double()

        gamma_i, gamma_j = gamma[None, :], gamma[:, None]

        A = (time_h + (torch.exp(- (gamma_i + gamma_j) * time_h) - 1) / (gamma_i + gamma_j)) / (gamma_i + gamma_j)

        term1 = time_h / (gamma ** (hurst_val + 0.5)) * ts.gammainc(hurst_val + 0.5, gamma * time_h)
        term2 = (hurst_val + 0.5) / (gamma ** (hurst_val + 1.5)) * ts.gammainc(hurst_val + 1.5, gamma * time_h)
        b = term1 - term2

        omega = torch.linalg.solve(A, b)
        return omega.float()

    def get_marginal_variance(self, t):
        """Evaluate the variance of the weighted OU sum at a single time."""
        t_tensor = torch.tensor(t, device=self.device).float()
        gamma = self.gamma.float()
        omega = self.omega.float()

        gamma_i, gamma_j = gamma[None, :], gamma[:, None]
        cov_ou = (1.0 - torch.exp(-(gamma_i + gamma_j) * t_tensor)) / (gamma_i + gamma_j)

        variance_t = torch.dot(omega, torch.mv(cov_ou, omega))
        return variance_t

    def add_noise(self, x_clean, t):
        """Scale independent Gaussian samples by the marginal standard deviation."""
        variance_t = self.get_marginal_variance(t)
        std_t = torch.sqrt(variance_t)

        # One time per batch, independent noise per pixel. No stochastic path is sampled.
        noise = torch.randn_like(x_clean) * std_t
        x_noisy = x_clean + noise

        return x_noisy, noise
