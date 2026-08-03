import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from typing import Optional
from src.embedding import DLMEmbedding

class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        # x: (B, L, hidden_dim), time_emb: (B, hidden_dim)
        t_unsqueezed = time_emb.unsqueeze(1)
        
        # Self attention block
        x_norm = self.ln1(x)
        # Inject time embedding to norm query/key/value or add to hidden states
        attn_out, _ = self.attn(x_norm + t_unsqueezed, x_norm + t_unsqueezed, x_norm)
        x = x + self.dropout(attn_out)
        
        # FFN block
        ffn_out = self.ffn(self.ln2(x) + t_unsqueezed)
        x = x + self.dropout(ffn_out)
        
        return x

class DiffusionTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        ffn_dim: int,
        dropout: float,
        max_seq_len: int,
        self_conditioning: bool = True,
        gradient_checkpointing: bool = False
    ):
        super().__init__()
        self.self_conditioning = self_conditioning
        self.gradient_checkpointing = gradient_checkpointing
        self.hidden_dim = hidden_dim
        
        # Embeddings
        self.embeddings = DLMEmbedding(vocab_size, hidden_dim, max_seq_len)
        
        # If self-conditioning is enabled, we project [x_t, x_self_cond] back to hidden_dim
        if self.self_conditioning:
            self.self_cond_proj = nn.Linear(2 * hidden_dim, hidden_dim)
            
        # Transformer Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])
        
        self.ln_f = nn.LayerNorm(hidden_dim)
        # Linear layer to predict x_0
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def get_token_embeddings(self) -> nn.Parameter:
        return self.embeddings.token_embeddings.weight

    def forward(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        x_self_cond: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None
    ):
        """
        x_t: (B, L, hidden_dim) - current noisy representations in embedding space
        timesteps: (B,) - current time step index
        x_self_cond: (B, L, hidden_dim) - optional self-conditioning representation
        input_ids: (B, L) - optional token IDs to track embedding weights gradients in DDP
        """
        # Embed input_ids inside DDP forward pass if provided
        x_0_emb = None
        if input_ids is not None:
            x_0_emb = self.embeddings.token_embeddings(input_ids)

        # 1. Handle self-conditioning if active
        if self.self_conditioning:
            if x_self_cond is None:
                x_self_cond = torch.zeros_like(x_t)
            # Concatenate along hidden dimension and project
            x = torch.cat([x_t, x_self_cond], dim=-1)
            x = self.self_cond_proj(x)
        else:
            x = x_t
            
        # Add positional embeddings to the hidden states
        seq_len = x.shape[1]
        positions = torch.arange(seq_len, dtype=torch.long, device=x.device).unsqueeze(0)
        pos_emb = self.embeddings.position_embeddings(positions)
        x = x + pos_emb

        # 2. Get sinusoidal time embedding
        time_emb = self.embeddings.time_embeddings(timesteps)
        
        # 3. Pass through Transformer Blocks (with gradient checkpointing if active)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                # We need to set use_reentrant=False for modern PyTorch
                x = checkpoint(block, x, time_emb, use_reentrant=False)
            else:
                x = block(x, time_emb)
                
        # 4. Final projection to output predicted x_0
        x = self.ln_f(x)
        pred_x_0 = self.out_proj(x)
        
        if input_ids is not None:
            return pred_x_0, x_0_emb
            
        return pred_x_0
