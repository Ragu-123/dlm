#!/bin/bash
# Train the model using torchrun (DDP on 4 GPUs)
PYTHONPATH=. torchrun --nproc_per_node=4 src/train.py --config configs/default.yaml --checkpoint_dir checkpoints --num_workers 4
