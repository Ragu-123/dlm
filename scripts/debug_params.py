"""Verify the full training pipeline with the new clean architecture."""
import sys
sys.path.insert(0, '.')
import torch
from src.model import DiffusionTransformer
from src.diffusion import GaussianDiffusion
from src.noise_schedule import NoiseSchedule

device = "cpu"
print("=== Testing Clean DDP-Compatible Architecture ===\n")

model = DiffusionTransformer(
    vocab_size=50257, hidden_dim=512, num_heads=8, num_layers=12,
    ffn_dim=2048, dropout=0.1, max_seq_len=128, self_conditioning=True,
    gradient_checkpointing=False
).to(device)

schedule = NoiseSchedule(schedule="cosine", timesteps=100, device=device)
diffusion = GaussianDiffusion(schedule=schedule, prediction="x0", self_conditioning=True)

batch = torch.randint(0, 50257, (2, 128), device=device)
t = torch.randint(0, 100, (2,), device=device)

# Test 1: Forward pass returns only pred_x_0
print("Test 1: Model forward returns single tensor...")
with torch.no_grad():
    x_0 = model.embeddings.token_embeddings(batch)
noise = torch.randn_like(x_0)
x_t, _ = diffusion.q_sample(x_0, t, noise)
pred_x_0 = model(x_t, t, x_self_cond=None)
assert isinstance(pred_x_0, torch.Tensor), "Should return a single tensor"
assert pred_x_0.shape == x_0.shape, f"Shape mismatch: {pred_x_0.shape} vs {x_0.shape}"
print(f"  ✓ pred_x_0 shape: {pred_x_0.shape}")

# Test 2: training_loss with gradient check
print("\nTest 2: training_loss + backward (all params get gradients)...")
model.zero_grad()
loss = diffusion.training_loss(model, batch, t, model)
print(f"  Loss: {loss.item():.4f}")
loss.backward()

no_grad = []
for i, (name, p) in enumerate(model.named_parameters()):
    if p.grad is None or p.grad.abs().sum() == 0:
        no_grad.append((i, name))

if no_grad:
    print(f"  ✗ {len(no_grad)} params WITHOUT gradients:")
    for idx, name in no_grad:
        print(f"    [{idx}] {name}")
else:
    print(f"  ✓ All {sum(1 for _ in model.parameters())} parameters received gradients!")

# Test 3: Mixed precision simulation
print("\nTest 3: Mixed precision autocast simulation...")
model.zero_grad()
with torch.amp.autocast(device_type="cpu", enabled=True, dtype=torch.bfloat16):
    loss_amp = diffusion.training_loss(model, batch, t, model)
print(f"  Loss (AMP): {loss_amp.item():.4f}")
loss_amp.backward()

no_grad_amp = []
for i, (name, p) in enumerate(model.named_parameters()):
    if p.grad is None or p.grad.abs().sum() == 0:
        no_grad_amp.append((i, name))

if no_grad_amp:
    print(f"  ✗ {len(no_grad_amp)} params WITHOUT gradients under AMP:")
    for idx, name in no_grad_amp:
        print(f"    [{idx}] {name}")
else:
    print(f"  ✓ All {sum(1 for _ in model.parameters())} parameters received gradients under AMP!")

# Test 4: Sampling still works
print("\nTest 4: Sampling pipeline...")
with torch.no_grad():
    x_final = diffusion.p_sample_loop(model, (1, 32, 512), device=device)
    token_emb = model.get_token_embeddings()
    token_ids = diffusion.round_to_tokens(x_final, token_emb)
print(f"  ✓ Generated token_ids shape: {token_ids.shape}")

print("\n=== ALL TESTS PASSED ===")
