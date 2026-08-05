import os
import argparse
import torch
import tiktoken

from src.config import load_config
from src.noise_schedule import NoiseSchedule
from src.diffusion import GaussianDiffusion
from src.model import DiffusionTransformer
from src.utils import seed_everything, load_checkpoint

def sample(args):
    # 1. Setup device and config
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Sampling on device: {device}")
    
    cfg = load_config(args.config)
    seed_everything(args.seed)

    # 2. Build model, noise schedule and diffusion wrappers
    schedule = NoiseSchedule(
        schedule=cfg.diffusion.schedule,
        timesteps=cfg.diffusion.timesteps,
        device=device
    )
    
    diffusion = GaussianDiffusion(
        schedule=schedule,
        prediction=cfg.diffusion.prediction,
        self_conditioning=cfg.diffusion.self_conditioning,
        cfg_scale=getattr(args, 'cfg_scale', getattr(cfg.diffusion, 'cfg_scale', 1.0))
    )
    
    model = DiffusionTransformer(
        vocab_size=cfg.model.vocab_size,
        hidden_dim=cfg.model.hidden_dim,
        num_heads=cfg.model.num_heads,
        num_layers=cfg.model.num_layers,
        ffn_dim=cfg.model.ffn_dim,
        dropout=cfg.model.dropout,
        max_seq_len=cfg.model.max_seq_len,
        self_conditioning=cfg.diffusion.self_conditioning,
        gradient_checkpointing=False,  # No grad checkpointing during inference
        cfg_dropout_prob=getattr(cfg.diffusion, 'cfg_dropout_prob', 0.1)
    ).to(device)

    # Load weights
    load_checkpoint(args.checkpoint, model, device=device)
    model.eval()

    # 3. Ancestral sampling loop with CFG
    # Shape of generation: (num_samples, max_seq_len, hidden_dim)
    shape = (args.num_samples, cfg.model.max_seq_len, cfg.model.hidden_dim)
    print(f"Generating {args.num_samples} samples of length {cfg.model.max_seq_len}...")
    print(f"Using CFG scale: {diffusion.cfg_scale}")
    
    with torch.no_grad():
        x_0_emb = diffusion.p_sample_loop(model, shape, device, cfg_scale=diffusion.cfg_scale, progress_bar=True)
        
        # Convert logits to tokens directly (better than nearest-neighbor)
        # Get final logits from the model
        pred_logits = model(x_0_emb, torch.zeros(args.num_samples, dtype=torch.long, device=device), x_self_cond=None, cfg_drop=False)
        probs = torch.softmax(pred_logits, dim=-1)
        
        # Sample from the distribution (or take argmax for deterministic output)
        if args.temperature > 0:
            probs = probs / args.temperature
            token_ids = torch.multinomial(probs.view(-1, cfg.model.vocab_size), num_samples=1).view(args.num_samples, cfg.model.max_seq_len)
        else:
            token_ids = torch.argmax(probs, dim=-1)

    # 4. Decode token IDs to text using tiktoken
    try:
        enc = tiktoken.get_encoding("gpt2")
        print("\n--- Generated Samples ---")
        for idx in range(args.num_samples):
            ids = token_ids[idx].cpu().tolist()
            # Clean up token IDs in case we produced special tokens outside range
            ids = [i for i in ids if 0 <= i < cfg.model.vocab_size]
            text = enc.decode(ids)
            print(f"\nSample {idx + 1}:\n{text}")
            print("-" * 50)
    except Exception as e:
        print(f"Error loading tiktoken or decoding: {e}")
        print("Raw token IDs:")
        print(token_ids)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text from continuous Diffusion Language Model")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint .pt file")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of sequences to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (0 = argmax)")
    parser.add_argument("--cfg_scale", type=float, default=None, help="Classifier-free guidance scale (overrides config)")
    
    args = parser.parse_args()
    sample(args)
