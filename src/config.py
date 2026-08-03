import yaml
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class ModelConfig:
    hidden_dim: int
    num_heads: int
    num_layers: int
    ffn_dim: int
    dropout: float
    max_seq_len: int
    vocab_size: int

@dataclass
class DiffusionConfig:
    timesteps: int
    schedule: str
    prediction: str
    self_conditioning: bool

@dataclass
class TrainingConfig:
    batch_size: int
    learning_rate: float
    weight_decay: float
    warmup_steps: int
    max_steps: int
    grad_clip: float
    gradient_checkpointing: bool
    mixed_precision: bool
    checkpoint_every: int
    log_every: int
    val_every: int

@dataclass
class DataConfig:
    train_dir: Optional[str]
    val_file: Optional[str]
    seq_len: int

@dataclass
class SamplingConfig:
    num_samples: int
    temperature: float

@dataclass
class Config:
    model: ModelConfig
    diffusion: DiffusionConfig
    training: TrainingConfig
    data: DataConfig
    sampling: SamplingConfig

def load_config(config_path: str) -> Config:
    with open(config_path, "r") as f:
        cfg_dict = yaml.safe_load(f)
    
    return Config(
        model=ModelConfig(**cfg_dict["model"]),
        diffusion=DiffusionConfig(**cfg_dict["diffusion"]),
        training=TrainingConfig(**cfg_dict["training"]),
        data=DataConfig(**cfg_dict["data"]),
        sampling=SamplingConfig(**cfg_dict["sampling"]),
    )
