import os
import random
import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Dict, Any

def seed_everything(seed: int):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class RankLogger:
    """A logger helper that only prints if rank is 0, avoiding clutter in DDP."""
    def __init__(self, rank: int = 0):
        self.rank = rank

    def log(self, message: str):
        if self.rank == 0:
            print(message, flush=True)

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    step: int,
    loss: float,
    checkpoint_dir: str,
    is_best: bool = False,
    rank: int = 0
):
    if rank != 0:
        return
        
    os.makedirs(checkpoint_dir, exist_ok=True)
    latest_path = os.path.join(checkpoint_dir, "latest.pt")
    
    # Extract underlying module if model is wrapped in DDP
    unwrapped_model = model.module if hasattr(model, "module") else model
    
    state = {
        "step": step,
        "model_state_dict": unwrapped_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "loss": loss
    }
    
    # Save the latest checkpoint
    torch.save(state, latest_path)
    print(f"Latest checkpoint saved to {latest_path} (step {step}, loss {loss:.4f})")
    
    # If this is the best checkpoint so far, save to best.pt
    if is_best:
        best_path = os.path.join(checkpoint_dir, "best.pt")
        torch.save(state, best_path)
        print(f"Best checkpoint saved to {best_path} (step {step}, loss {loss:.4f})")

def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: str = "cpu"
) -> int:
    """Load states from checkpoint. Returns the current training step."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle DDP wrapped models if needed
    unwrapped_model = model.module if hasattr(model, "module") else model
    unwrapped_model.load_state_dict(checkpoint["model_state_dict"])
    
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
    if scheduler is not None and "scheduler_state_dict" in checkpoint and checkpoint["scheduler_state_dict"] is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
    step = checkpoint.get("step", 0)
    print(f"Loaded checkpoint from '{checkpoint_path}' at step {step}")
    return step

def get_parameter_count(model: nn.Module) -> str:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    def format_num(num: int) -> str:
        if num >= 1e9:
            return f"{num / 1e9:.2f}B"
        elif num >= 1e6:
            return f"{num / 1e6:.2f}M"
        elif num >= 1e3:
            return f"{num / 1e3:.2f}K"
        return str(num)
        
    return f"Total params: {format_num(total_params)} (Trainable: {format_num(trainable_params)})"
