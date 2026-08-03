#!/bin/bash
# Sample text from the model checkpoint
PYTHONPATH=. python src/sample.py --config configs/default.yaml --checkpoint checkpoints/latest.pt --num_samples 10
