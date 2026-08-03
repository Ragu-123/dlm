# Continuous Diffusion Language Model (DLM)

This is a clean, modular implementation of a **continuous/latent diffusion language model** designed for unconditional text generation.

## Features
- **Continuous Latent Spaces**: Diffuses discrete tokens in their corresponding continuous embedding space.
- **x₀ Parameterization**: Predicts the clean embedding directly rather than the noise $\epsilon$, matching recent successes in text diffusion.
- **DDP & AMP Ready**: Standard PyTorch Distributed Data Parallel (DDP) for multi-GPU training and FP16 automatic mixed precision (AMP).
- **Self-Conditioning**: Incorporates SSD-LM style self-conditioning (feeding predicted $x_0$ back as inputs during training/inference) for enhanced stability and generation quality.
- **Efficient Sharded Loading**: Reads pre-tokenized `.npy` shards directly using memory mapping (`numpy.memmap`) for zero RAM overhead.

---

## Installation

Install the required packages:
```bash
pip install -r requirements.txt
```

---

## Configuration

All model architecture and training hyperparameters are managed through clean YAML configs under `configs/`.

- [configs/default.yaml](configs/default.yaml): Standard configuration for a ~130M parameter model (d=768, 12 layers, 12 heads).
- [configs/small.yaml](configs/small.yaml): Compact configuration for testing (~50M params).

---

## Data Structure

The dataset loader expects tokenized NumPy arrays (`.npy`) containing sequence token IDs (e.g. tokenized by GPT-2 tokenizer).

Organize your data directory as:
```
data/
├── train/
│   ├── fineweb_0000.npy
│   ├── fineweb_0001.npy
│   └── ...
└── test/
    └── fineweb_0051.npy
```

*Note: If data paths are missing, the loader automatically enters **Dummy Mode** to run tests out-of-the-box.*

---

## Usage

### 1. Training (Single-GPU or CPU)
```bash
python src/train.py --config configs/small.yaml
```

### 2. Multi-GPU Distributed Training (4 GPUs)
```bash
# On Linux/WSL/Git Bash:
./scripts/train.sh

# On PowerShell:
.\scripts\train.ps1
```

### 3. Text Generation (Inference)
```bash
# On Linux/WSL/Git Bash:
./scripts/sample.sh

# On PowerShell:
.\scripts\sample.ps1
```
