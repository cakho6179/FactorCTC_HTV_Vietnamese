import os
from dataclasses import dataclass

@dataclass
class Config:
    # Project Paths
    exp_name: str = "factorctc_gsf_vnondb"
    output_dir: str = "./outputs"
    
    # Dataset Config
    train_csv: str = ""
    val_csv: str = ""
    test_csv: str = ""
    img_dir: str = ""
    
    # Image Input Specs
    img_h: int = 64
    img_w_max: int = 1024
    
    # Model Specs
    d_model: int = 512
    n_conformer: int = 4
    n_heads: int = 8
    conv_kernel: int = 31
    d_embed: int = 128
    
    # Loss Weights
    lambda_aux: float = 0.3
    mu_align: float = 0.1
    
    # Optimization Hyperparameters
    batch_size: int = 32
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_pct: float = 0.1
    grad_clip: float = 5.0
    ema_decay: float = 0.9999
    
    # System Specs
    num_workers: int = 4
    device: str = "cuda"

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
