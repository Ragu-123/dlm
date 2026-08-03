import torch
import torch.nn as nn
import math

class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        # We project sinusoidal embeddings to hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim // 4, hidden_dim),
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
        
        # If dimension mismatch due to odd dimension, pad
        if emb.shape[1] < self.hidden_dim // 4:
            emb = nn.functional.pad(emb, (0, self.hidden_dim // 4 - emb.shape[1]))
            
        return self.mlp(emb)  # shape: (B, hidden_dim)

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
