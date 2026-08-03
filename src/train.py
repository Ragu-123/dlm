import os
import argparse
import math
import time
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from tqdm import tqdm
from src.config import load_config
from src.noise_schedule import NoiseSchedule
from src.diffusion import GaussianDiffusion
from src.model import DiffusionTransformer
from src.dataset import get_dataloader
from src.utils import seed_everything, RankLogger, save_checkpoint, load_checkpoint, get_parameter_count

def get_lr_scheduler(optimizer, warmup_steps, max_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def train(args):
    # 1. Setup Distributed Data Parallel (DDP) if run via torchrun
    ddp = "WORLD_SIZE" in os.environ
    if ddp:
        init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            torch.cuda.set_device(device)
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger = RankLogger(rank)
    logger.log(f"Starting training on device: {device} (DDP={ddp}, World Size={world_size})")

    # Load configuration
    cfg = load_config(args.config)
    seed_everything(args.seed + rank)

    # 2. Build model, noise schedule and diffusion wrappers
    logger.log("Building model and diffusion wrapper...")
    schedule = NoiseSchedule(
        schedule=cfg.diffusion.schedule,
        timesteps=cfg.diffusion.timesteps,
        device=device
    )
    
    diffusion = GaussianDiffusion(
        schedule=schedule,
        prediction=cfg.diffusion.prediction,
        self_conditioning=cfg.diffusion.self_conditioning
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
        gradient_checkpointing=cfg.training.gradient_checkpointing
    ).to(device)

    logger.log(get_parameter_count(model))

    # Wrap model with DDP
    # find_unused_parameters=True because token_embeddings.weight is intentionally
    # used outside DDP (to compute the detached x_0 target), not inside forward().
    if ddp:
        model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None,
                    find_unused_parameters=True)

    # 3. Create datasets and dataloaders
    logger.log("Initializing dataloaders...")
    train_loader = get_dataloader(
        data_path=cfg.data.train_dir,
        seq_len=cfg.data.seq_len,
        batch_size=cfg.training.batch_size,
        is_dir=True,
        shuffle=True,
        num_workers=args.num_workers,
        use_ddp=ddp
    )
    
    val_loader = None
    if cfg.data.val_file:
        val_loader = get_dataloader(
            data_path=cfg.data.val_file,
            seq_len=cfg.data.seq_len,
            batch_size=cfg.training.batch_size,
            is_dir=False,
            shuffle=False,
            num_workers=args.num_workers,
            use_ddp=ddp
        )

    # 4. Setup Optimizer, LR scheduler, and Mixed Precision scaler
    # Filter weight decay for biases and normalization layers
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": cfg.training.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0}
    ]
    
    optimizer = torch.optim.AdamW(optim_groups, lr=cfg.training.learning_rate)
    scheduler = get_lr_scheduler(optimizer, cfg.training.warmup_steps, cfg.training.max_steps)
    
    use_amp = cfg.training.mixed_precision and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 5. Handle checkpoint loading if resuming
    step = 0
    if args.resume:
        step = load_checkpoint(args.resume, model, optimizer, scheduler, device=device)
        logger.log(f"Resumed training from step {step}")

    # 6. Main Training loop
    model.train()
    step_loss = 0.0
    best_loss = float('inf')
    start_time = time.time()
    
    progress_bar = None
    if rank == 0:
        progress_bar = tqdm(total=cfg.training.max_steps, initial=step, desc="Training")
    
    # We iterate indefinitely (cycling the loader) until max_steps
    epoch = 0
    while step < cfg.training.max_steps:
        # Set epoch seed for DistributedSampler to shuffle correctly
        if ddp and hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
            
        for batch in train_loader:
            if step >= cfg.training.max_steps:
                break
                
            optimizer.zero_grad(set_to_none=True)
            
            # Map batch to target device (token IDs)
            batch = batch.to(device)
            
            unwrapped_model = model.module if ddp else model
            with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=use_amp):
                # Sample random diffusion timesteps t ~ U(0, T-1)
                t = torch.randint(0, diffusion.timesteps, (batch.shape[0],), device=device, dtype=torch.long)
                
                # Calculate training loss (x0 prediction MSE inside DDP forward pass)
                loss = diffusion.training_loss(model, batch, t, unwrapped_model)

            # Backward pass with scaler
            scaler.scale(loss).backward()
            
            # Unscale for gradient clipping
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
            
            # Optimizer step
            scaler.step(optimizer)
            scaler.update()
            
            scheduler.step()

            # Logging & checkpoints
            step_loss += loss.item()
            step += 1
            
            if progress_bar is not None:
                progress_bar.update(1)
                progress_bar.set_postfix({"loss": f"{loss.item():.4f}", "best": f"{best_loss:.4f}"})
            
            if step % cfg.training.log_every == 0:
                avg_loss = step_loss / cfg.training.log_every
                steps_per_sec = cfg.training.log_every / (time.time() - start_time)
                lr = scheduler.get_last_lr()[0]
                logger.log(
                    f"Step {step}/{cfg.training.max_steps} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"LR: {lr:.2e} | "
                    f"Speed: {steps_per_sec:.2f} steps/s"
                )
                
                # If validation is not available, track training loss for best model
                if val_loader is None:
                    if avg_loss < best_loss:
                        best_loss = avg_loss
                        save_checkpoint(
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=step,
                            loss=avg_loss,
                            checkpoint_dir=args.checkpoint_dir,
                            is_best=True,
                            rank=rank
                        )
                step_loss = 0.0
                start_time = time.time()

            # periodic validation
            if step % cfg.training.val_every == 0 and val_loader is not None:
                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for val_batch in val_loader:
                        val_batch = val_batch.to(device)
                        with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=use_amp):
                            t_val = torch.randint(0, diffusion.timesteps, (val_batch.shape[0],), device=device, dtype=torch.long)
                            # Use unwrapped_model for validation to avoid DDP forward hooks under no_grad
                            loss_val = diffusion.training_loss(unwrapped_model, val_batch, t_val, unwrapped_model)
                            val_loss += loss_val.item()
                val_loss /= len(val_loader)
                logger.log(f"--- Validation Loss at step {step}: {val_loss:.4f} ---")
                
                # Track best validation loss
                if val_loss < best_loss:
                    best_loss = val_loss
                    save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        step=step,
                        loss=val_loss,
                        checkpoint_dir=args.checkpoint_dir,
                        is_best=True,
                        rank=rank
                    )
                model.train()

            # Checkpoint saving (always overrides latest.pt)
            if step % cfg.training.checkpoint_every == 0:
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    loss=loss.item(),
                    checkpoint_dir=args.checkpoint_dir,
                    is_best=False,
                    rank=rank
                )
                
        epoch += 1

    if progress_bar is not None:
        progress_bar.close()

    logger.log("Training complete!")
    if ddp:
        destroy_process_group()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Continuous Diffusion Language Model")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of dataloader workers")
    
    args = parser.parse_args()
    train(args)
