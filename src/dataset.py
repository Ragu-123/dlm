import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from typing import Optional, List

class NpyShardDataset(Dataset):
    def __init__(self, data_path: str, seq_len: int, is_dir: bool = True):
        """
        data_path: Either a directory containing train shards or a single file for validation.
        seq_len: Sequence length for each training example.
        is_dir: True if data_path points to a directory of shards, False if single file.
        """
        self.seq_len = seq_len
        self.shards: List[str] = []
        self.mmap_shards = []
        self.shard_num_sequences = []
        self.cumulative_sequences = [0]
        self.total_sequences = 0
        self.dummy_mode = False

        if not data_path or not os.path.exists(data_path):
            print(f"Warning: Path '{data_path}' not found. Initializing in Dummy Mode for out-of-the-box testing.")
            self.dummy_mode = True
            self.total_sequences = 10000  # 10k dummy sequences
            return

        if is_dir:
            # Find all .npy files in the directory
            pattern = os.path.join(data_path, "*.npy")
            self.shards = sorted(glob.glob(pattern))
        else:
            if os.path.isfile(data_path):
                self.shards = [data_path]

        if not self.shards:
            print(f"Warning: No .npy files found in path '{data_path}'. Initializing in Dummy Mode.")
            self.dummy_mode = True
            self.total_sequences = 10000
            return

        print(f"Found {len(self.shards)} shards. Initializing memmaps...")
        for shard_path in self.shards:
            try:
                # Load with memmap mode 'r' (read-only, zero-copy)
                mmap_arr = np.load(shard_path, mmap_mode='r')
                num_tokens = len(mmap_arr)
                # Number of non-overlapping sequences we can extract
                num_seq = (num_tokens - 1) // seq_len
                
                if num_seq > 0:
                    self.mmap_shards.append(mmap_arr)
                    self.shard_num_sequences.append(num_seq)
                    self.total_sequences += num_seq
                    self.cumulative_sequences.append(self.total_sequences)
            except Exception as e:
                print(f"Error loading shard {shard_path}: {e}")

        if self.total_sequences == 0:
            print("Warning: All shards were empty or failed to load. Initializing in Dummy Mode.")
            self.dummy_mode = True
            self.total_sequences = 10000

    def __len__(self) -> int:
        return self.total_sequences

    def __getitem__(self, idx: int) -> torch.Tensor:
        if self.dummy_mode:
            # Return random token IDs (excluding vocab_size - 1 for safety)
            # GPT-2 vocab is 50257
            dummy_tokens = np.random.randint(0, 50257, size=(self.seq_len,), dtype=np.int64)
            return torch.from_numpy(dummy_tokens)

        # 1. Find which shard contains the index
        shard_idx = np.searchsorted(self.cumulative_sequences, idx + 1) - 1
        
        # 2. Get local index within that shard
        local_idx = idx - self.cumulative_sequences[shard_idx]
        
        # 3. Read slice from the memmap array
        start_token_idx = local_idx * self.seq_len
        end_token_idx = start_token_idx + self.seq_len
        
        tokens = self.mmap_shards[shard_idx][start_token_idx:end_token_idx]
        
        # In case the slice is shorter due to boundary errors
        if len(tokens) < self.seq_len:
            # Pad with 0
            padded = np.zeros(self.seq_len, dtype=np.int64)
            padded[:len(tokens)] = tokens
            tokens = padded

        return torch.from_numpy(tokens.astype(np.int64))

def get_dataloader(
    data_path: str,
    seq_len: int,
    batch_size: int,
    is_dir: bool = True,
    shuffle: bool = True,
    num_workers: int = 4,
    use_ddp: bool = False
) -> DataLoader:
    """Helper to create PyTorch DataLoader with optional DDP DistributedSampler."""
    dataset = NpyShardDataset(data_path, seq_len, is_dir=is_dir)
    
    sampler = None
    if use_ddp and torch.distributed.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=shuffle)
        # When using DistributedSampler, we disable shuffle in DataLoader constructor
        shuffle = False
        
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    return dataloader
