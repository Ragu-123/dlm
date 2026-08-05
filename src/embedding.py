import torch
import torch.nn as nn
import math

class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        # We project sinusoidal embeddings to hidden_dim
        # half_dim is used for the sinusoidal part (sin + cos gives 2*half_dim)
        half_dim = hidden_dim // 8  # This gives us hidden_dim//4 total after sin+cos
        emb_dim = half_dim * 2  # sin + cos
        
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        # timesteps shape: (B,)
        half_dim = self.hidden_dim // 8
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
        emb = timesteps.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)  # shape: (B, hidden_dim // 4)
        
        return self.mlp(emb)  # shape: (B, hidden_dim)


class AdaLN(nn.Module):
    """Adaptive Layer Normalization for time conditioning."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.ln = nn.LayerNorm(hidden_dim)
        self.ada_lin = nn.Linear(hidden_dim, 6 * hidden_dim)  # scale, shift, gate for attn and ffn
        
    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> tuple:
        # x: (B, L, D), time_emb: (B, D)
        B, L, D = x.shape
        
        # Get modulation parameters
        mod = self.ada_lin(time_emb)  # (B, 6D)
        mod = mod.view(B, 1, 6, D)  # (B, 1, 6, D)
        
        # Split into components
        gamma_1, beta_1, alpha_1 = mod[:, :, 0], mod[:, :, 1], mod[:, :, 2]  # for attention
        gamma_2, beta_2, alpha_2 = mod[:, :, 3], mod[:, :, 4], mod[:, :, 5]  # for FFN
        
        # Apply adaLN to input
        x_norm = self.ln(x)  # (B, L, D)
        
        return x_norm, gamma_1, beta_1, alpha_1, gamma_2, beta_2, alpha_2

class DLMEmbedding(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int, max_seq_len: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        
        # Token embeddings
        self.token_embeddings = nn.Embedding(vocab_size, hidden_dim)
        # Position embeddings (learned)
        self.position_embeddings = nn.Embedding(max_seq_len, hidden_dim)
        # Timestep embeddings
        self.time_embeddings = TimestepEmbedding(hidden_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: (B, L)
        seq_len = input_ids.shape[1]
        device = input_ids.device
        
        # Token embeddings
        x = self.token_embeddings(input_ids)
        
        # Position embeddings
        positions = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
        pos_emb = self.position_embeddings(positions)
        
        return x + pos_emb
