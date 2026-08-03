import torch
import torch.nn as nn
from typing import Optional, Tuple
from src.noise_schedule import NoiseSchedule

class GaussianDiffusion:
    def __init__(self, schedule: NoiseSchedule, prediction: str = "x0", self_conditioning: bool = True):
        self.schedule = schedule
        self.prediction = prediction
        self.self_conditioning = self_conditioning
        self.timesteps = schedule.timesteps

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        """Extract coefficients at specified timesteps t."""
        b, *_ = t.shape
        out = a.gather(-1, t)
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward diffusion process (noise generation).
        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
        """
        if noise is None:
            noise = torch.randn_like(x_0)
            
        sqrt_alphas_cumprod_t = self._extract(self.schedule.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.schedule.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        
        x_t = sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
        return x_t, noise

    def training_loss(
        self,
        model: nn.Module,
        batch: torch.Tensor,
        t: torch.Tensor,
        unwrapped_model: nn.Module
    ) -> torch.Tensor:
        """Compute training loss (MSE of predicting x_0 directly).
        
        The target x_0_emb is computed outside the DDP model and detached.
        The DDP model only produces pred_x_0, ensuring ALL parameters
        participate in a single output and receive gradients properly.
        """
        # 1. Obtain clean embeddings x_0 as the TARGET (no gradient needed)
        with torch.no_grad():
            x_0_target = unwrapped_model.embeddings.token_embeddings(batch).detach()
            
        # 2. Forward noising process
        noise = torch.randn_like(x_0_target)
        x_t, _ = self.q_sample(x_0_target, t, noise)
        
        # 3. Self-conditioning setup
        x_self_cond = None
        if self.self_conditioning:
            # During training, with 50% probability, we generate self-conditioning inputs
            if torch.rand([]) < 0.5:
                with torch.no_grad():
                    # Use unwrapped_model to avoid DDP forward hooks under no_grad
                    pred_x_0_sc = unwrapped_model(x_t, t, x_self_cond=None)
                    x_self_cond = pred_x_0_sc.detach()
                    
        # 4. Predict x_0 through DDP model (ALL params contribute to this single output)
        pred_x_0 = model(x_t, t, x_self_cond=x_self_cond)
        
        # Loss: MSE between predicted and target embeddings
        loss = nn.functional.mse_loss(pred_x_0, x_0_target)
        return loss

    def p_mean_variance(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        x_self_cond: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute posterior mean and variance of the reverse step p(x_{t-1} | x_t)."""
        pred_x_0 = model(x_t, t, x_self_cond=x_self_cond)
        
        # Coefficients at timestep t
        posterior_mean_coef1_t = self._extract(self.schedule.posterior_mean_coef1, t, x_t.shape)
        posterior_mean_coef2_t = self._extract(self.schedule.posterior_mean_coef2, t, x_t.shape)
        posterior_variance_t = self._extract(self.schedule.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped_t = self._extract(self.schedule.posterior_log_variance_clipped, t, x_t.shape)
        
        # Compute mean: \tilde\mu_t = coef1 * pred_x_0 + coef2 * x_t
        model_mean = posterior_mean_coef1_t * pred_x_0 + posterior_mean_coef2_t * x_t
        
        return model_mean, posterior_variance_t, posterior_log_variance_clipped_t, pred_x_0

    def p_sample(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        x_self_cond: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample from the reverse distribution p(x_{t-1} | x_t)."""
        model_mean, _, model_log_variance, pred_x_0 = self.p_mean_variance(
            model, x_t, t, x_self_cond=x_self_cond
        )
        
        # Add noise if not at step 0
        noise = torch.randn_like(x_t)
        # Mask where t == 0
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1)))
        
        sample = model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
        return sample, pred_x_0

    @torch.no_grad()
    def p_sample_loop(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        device: str
    ) -> torch.Tensor:
        """Run the full reverse sampling process from x_T to x_0."""
        model.eval()
        
        # Start from Gaussian noise
        x = torch.randn(shape, device=device)
        x_self_cond = None
        
        # Loop backwards through time steps
        for i in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            
            # Predict step
            x, pred_x_0 = self.p_sample(model, x, t, x_self_cond=x_self_cond)
            
            if self.self_conditioning:
                x_self_cond = pred_x_0
                
        model.train()
        return x

    def round_to_tokens(self, x_0: torch.Tensor, token_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Map continuous embeddings x_0 back to discrete token IDs using nearest-neighbor search.
        x_0 shape: (B, L, hidden_dim)
        token_embeddings shape: (vocab_size, hidden_dim)
        """
        # Calculate L2 distance: (B, L, vocab_size) using torch.cdist
        # torch.cdist takes inputs of shape (B, P, R) and (B, R, R) or similar.
        # We can format:
        # x_0: (B, L, D)
        # token_embeddings: (1, V, D)
        emb_unsqueezed = token_embeddings.unsqueeze(0)  # (1, V, D)
        
        # cdist uses efficient matrix multiplication under the hood
        distances = torch.cdist(x_0, emb_unsqueezed.expand(x_0.shape[0], -1, -1)) # (B, L, V)
        
        # Argmin to get the index of the nearest embedding for each position
        token_ids = torch.argmin(distances, dim=-1)
        return token_ids
