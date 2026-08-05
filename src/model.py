import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from typing import Optional, Tuple
from src.embedding import DLMEmbedding, AdaLN

class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Adaptive LayerNorm for time conditioning (replaces separate ln1, ln2)
        self.adaLN = AdaLN(hidden_dim)
        
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        # x: (B, L, hidden_dim), time_emb: (B, hidden_dim)
        
        # Get normalized input and modulation parameters
        x_norm, gamma_1, beta_1, alpha_1, gamma_2, beta_2, alpha_2 = self.adaLN(x, time_emb)
        
        # Apply attention with adaptive modulation
        # x_mod = (1 + gamma_1) * x_norm + beta_1
        x_attn = (1 + gamma_1) * x_norm + beta_1
        attn_out, _ = self.attn(x_attn, x_attn, x_attn)
        
        # Apply gating and residual
        x = x + alpha_1 * self.dropout(attn_out)
        
        # Apply FFN with adaptive modulation
        x_norm2, _, _, _, gamma_2, beta_2, alpha_2 = self.adaLN(x, time_emb)
        x_ffn = (1 + gamma_2) * x_norm2 + beta_2
        ffn_out = self.ffn(x_ffn)
        
        # Apply gating and residual
        x = x + alpha_2 * self.dropout(ffn_out)
        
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
        gradient_checkpointing: bool = False,
        cfg_dropout_prob: float = 0.1  # Classifier-free guidance dropout
    ):
        super().__init__()
        self.self_conditioning = self_conditioning
        self.gradient_checkpointing = gradient_checkpointing
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.cfg_dropout_prob = cfg_dropout_prob
        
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
        # Linear layer to predict logits over vocabulary (not just hidden dim)
        self.out_proj = nn.Linear(hidden_dim, vocab_size)
        
    def get_token_embeddings(self) -> nn.Parameter:
        return self.embeddings.token_embeddings.weight
    
    def forward(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        x_self_cond: Optional[torch.Tensor] = None,
        cfg_drop: bool = False,  # For classifier-free guidance
    ) -> torch.Tensor:
        """
        Predict x_0 from noisy x_t at given timesteps.
        
        x_t: (B, L, hidden_dim) - current noisy representations in embedding space
        timesteps: (B,) - current time step index
        x_self_cond: (B, L, hidden_dim) - optional self-conditioning representation
        cfg_drop: bool - if True, apply CFG dropout (null condition)
        
        Returns: pred_logits (B, L, vocab_size) - logits over vocabulary
        """
        # Apply CFG dropout: randomly drop time conditioning
        if cfg_drop and self.training:
            # Set timesteps to -1 (special "null" timestep) for CFG
            timesteps = torch.full_like(timesteps, -1)
        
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
                
        # 4. Final projection to output vocabulary logits
        x = self.ln_f(x)
        pred_logits = self.out_proj(x)
        
        return pred_logits
