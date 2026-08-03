import torch
import math

class NoiseSchedule:
    def __init__(self, schedule: str, timesteps: int, device: str = "cpu"):
        self.schedule = schedule
        self.timesteps = timesteps
        self.device = device
        
        if schedule == "linear":
            # Classic linear schedule from DDPM
            scale = 1000 / timesteps
            beta_start = scale * 0.0001
            beta_end = scale * 0.02
            self.betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)
        elif schedule == "cosine":
            # Cosine schedule (improved DDPM)
            self.betas = self._cosine_betas(timesteps)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
            
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64), self.alphas_cumprod[:-1]], dim=0)
        
        # Calculations for diffusion q(x_t | x_0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        # Log calculation clipped because posterior variance is 0 at the beginning of the chain
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1:2], self.posterior_variance[1:]], dim=0)
        )
        
        # Coefficients for posterior mean:
        # \tilde\mu_t = posterior_mean_coef1 * x_0 + posterior_mean_coef2 * x_t
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )
        
        # Convert all to float32 and move to target device
        self.betas = self.betas.float().to(device)
        self.alphas = self.alphas.float().to(device)
        self.alphas_cumprod = self.alphas_cumprod.float().to(device)
        self.alphas_cumprod_prev = self.alphas_cumprod_prev.float().to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.float().to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.float().to(device)
        self.posterior_variance = self.posterior_variance.float().to(device)
        self.posterior_log_variance_clipped = self.posterior_log_variance_clipped.float().to(device)
        self.posterior_mean_coef1 = self.posterior_mean_coef1.float().to(device)
        self.posterior_mean_coef2 = self.posterior_mean_coef2.float().to(device)

    def _cosine_betas(self, timesteps: int, s: float = 0.008) -> torch.Tensor:
        r"""
        Create a beta schedule that is discrete beta_t = 1 - \alpha_t / \alpha_{t-1}
        where \alpha_t = f(t)/f(0) and f(t) = cos((t/T + s)/(1+s) * \pi/2)^2.
        """
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
