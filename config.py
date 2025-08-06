import os
from dataclasses import dataclass
from typing import Dict, List, Optional

@dataclass
class ModelConfig:
    text_model_name: str = "Qwen/Qwen2-7B"
    image_model_name: str = "llava-hf/llava-v1.6-mistral-7b-hf"
    unified_dim: int = 1024
    num_classes: int = 3
    
    # MoE Configuration
    text_experts: int = 4
    image_experts: int = 4
    fusion_experts: int = 8
    top_k_experts: int = 2
    fusion_top_k: int = 3
    
    # Ring Attention Configuration
    num_attention_heads: int = 8
    attention_layers: int = 4
    dropout_rate: float = 0.1

@dataclass
class TrainingConfig:
    batch_size: int = 1
    learning_rate: float = 5e-5
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    
    # Data Configuration
    max_text_length: int = 512
    max_context_captions: int = 5
    image_size: int = 224
    
    # Paths
    data_root: str = "./queries_dataset_merge"
    checkpoint_dir: str = "checkpoint"
    best_model_dir: str = "best_model"
    output_file: str = "result.csv"

@dataclass
class DataConfig:
    train_split: str = "train"
    val_split: str = "val"
    test_split: str = "test"
    
    # Image preprocessing
    image_mean: List[float] = None
    image_std: List[float] = None
    
    def __post_init__(self):
        if self.image_mean is None:
            self.image_mean = [0.485, 0.456, 0.406]
        if self.image_std is None:
            self.image_std = [0.229, 0.224, 0.225]

class Config:
    def __init__(self):
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.data = DataConfig()
        
    def update_from_dict(self, config_dict: Dict):
        for section, values in config_dict.items():
            if hasattr(self, section):
                section_config = getattr(self, section)
                for key, value in values.items():
                    if hasattr(section_config, key):
                        setattr(section_config, key, value)

def get_config() -> Config:
    return Config() 