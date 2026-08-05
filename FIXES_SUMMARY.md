# DLM Code Fixes Summary

## Problems Fixed

### 1. **Incorrect Time Conditioning** (CRITICAL)
**Problem:** Time embeddings were being added directly to token embeddings, corrupting semantic representations.

**Fix:** Implemented proper **Adaptive Layer Normalization (AdaLN)** for time conditioning:
- Added `AdaLN` class in `embedding.py`
- Modified `TransformerBlock` to use AdaLN instead of direct addition
- Time now modulates layer normalization parameters (scale, shift, gate) rather than corrupting embeddings

### 2. **Missing Classifier-Free Guidance (CFG)** (CRITICAL)
**Problem:** No CFG support, which is essential for high-quality diffusion sampling.

**Fix:** 
- Added `cfg_drop` parameter to model forward pass
- Added `cfg_dropout_prob` to randomly drop conditioning during training
- Implemented CFG in sampling: `logit_cfg = logit_uncond + cfg_scale * (logit_cond - logit_uncond)`
- Default CFG scale: 3.0

### 3. **Too Few Timesteps** (MAJOR)
**Problem:** Only 100 timesteps - too coarse for text generation.

**Fix:** Increased to **1000 timesteps** in config for finer-grained denoising.

### 4. **Wrong Output Head** (MAJOR)
**Problem:** Model predicted hidden_dim embeddings, then used lossy nearest-neighbor decoding.

**Fix:** 
- Changed output projection from `(hidden_dim → hidden_dim)` to `(hidden_dim → vocab_size)`
- Training now uses **cross-entropy loss** on logits instead of MSE on embeddings
- Sampling uses **softmax + multinomial sampling** or argmax instead of nearest-neighbor

### 5. **Timestep Embedding Bug** (MINOR)
**Problem:** Dimension mismatch in sinusoidal embedding calculation.

**Fix:** Corrected `half_dim` calculation in `TimestepEmbedding`.

## Files Modified

### `/workspace/src/embedding.py`
- Fixed `TimestepEmbedding` dimension calculation
- Added `AdaLN` class for proper time conditioning

### `/workspace/src/model.py`
- Replaced direct time embedding addition with AdaLN in `TransformerBlock`
- Changed output head to predict vocabulary logits
- Added `cfg_drop` parameter for classifier-free guidance
- Added `cfg_dropout_prob` parameter

### `/workspace/src/diffusion.py`
- Changed loss from MSE to cross-entropy
- Added CFG support in `p_mean_variance` and `p_sample`
- Updated `p_sample_loop` to support CFG scale
- Improved self-conditioning to work with logits→embeddings conversion

### `/workspace/src/train.py`
- Pass `cfg_scale` and `cfg_dropout_prob` to model/diffusion
- Updated loss computation call

### `/workspace/src/sample.py`
- Use softmax + sampling/argmax instead of nearest-neighbor
- Support temperature scaling
- Support CFG scale override via command line
- Add progress bar for sampling

### `/workspace/configs/default.yaml`
- Increased `timesteps: 100 → 1000`
- Added `cfg_scale: 3.0`
- Added `cfg_dropout_prob: 0.1`

## Usage

### Training
```bash
python src/train.py --config configs/default.yaml
```

### Sampling
```bash
python src/sample.py \
  --config configs/default.yaml \
  --checkpoint checkpoints/best.pt \
  --num_samples 5 \
  --temperature 1.0 \
  --cfg_scale 3.0
```

## Expected Improvements

1. **Much better sample quality** due to proper time conditioning
2. **Sharper, more coherent text** from CFG (scale 2-4 recommended)
3. **Better token prediction** from cross-entropy vs MSE
4. **Smoother generation** from 1000 timesteps vs 100

## Recommended Next Steps

1. **Retrain from scratch** with these fixes (old checkpoints incompatible)
2. **Tune CFG scale**: Try 2.0, 3.0, 4.0 for your use case
3. **Consider longer training**: 200k+ steps for best results
4. **Experiment with temperature**: 0.7-1.0 for diversity vs coherence tradeoff
