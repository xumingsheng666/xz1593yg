import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Any
from transformers import AutoModel, AutoTokenizer, AutoConfig
import numpy as np

class BaseEncoder(nn.Module):
    def __init__(self, model_name: str, hidden_size: int, dropout_rate: float = 0.1):
        super().__init__()
        self.model_name = model_name
        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(dropout_rate)
        
    def encode(self, inputs: Any) -> torch.Tensor:
        raise NotImplementedError
        
    def get_feature_dim(self) -> int:
        return self.hidden_size

class QwenTextEncoder(BaseEncoder):
    def __init__(self, model_name: str = "Qwen/Qwen2-7B", max_length: int = 512,
                 use_pooling: str = "cls", freeze_layers: int = 0):
        super().__init__(model_name, 3584)
        
        self.max_length = max_length
        self.use_pooling = use_pooling
        self.freeze_layers = freeze_layers
        
        try:
            self.config = AutoConfig.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            self.hidden_size = self.config.hidden_size
            
            # Freeze specified layers
            if freeze_layers > 0:
                self._freeze_layers(freeze_layers)
                
        except Exception:
            self.model = None
            self.tokenizer = None
            
        # Additional processing layers
        self.layer_norm = nn.LayerNorm(self.hidden_size)
        self.feature_projection = nn.Linear(self.hidden_size, self.hidden_size)
        
    def _freeze_layers(self, num_layers: int):
        if hasattr(self.model, 'embeddings'):
            for param in self.model.embeddings.parameters():
                param.requires_grad = False
                
        if hasattr(self.model, 'encoder') and hasattr(self.model.encoder, 'layer'):
            for i in range(min(num_layers, len(self.model.encoder.layer))):
                for param in self.model.encoder.layer[i].parameters():
                    param.requires_grad = False
    
    def encode(self, texts: List[str]) -> torch.Tensor:
        if self.model is None or self.tokenizer is None:
            batch_size = len(texts)
            return torch.zeros(batch_size, self.hidden_size)
            
        encoded = self.tokenizer(
            texts,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        device = next(self.parameters()).device
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        try:
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                
            if self.use_pooling == "cls":
                features = outputs.last_hidden_state[:, 0, :]
            elif self.use_pooling == "mean":
                features = outputs.last_hidden_state.mean(dim=1)
            elif self.use_pooling == "max":
                features = outputs.last_hidden_state.max(dim=1)[0]
            else:
                features = outputs.last_hidden_state[:, 0, :]
                
            features = self.layer_norm(features)
            features = self.feature_projection(features)
            
            return features
            
        except Exception:
            batch_size = len(texts)
            return torch.zeros(batch_size, self.hidden_size, device=device)

class LLaVAVisionEncoder(BaseEncoder):
    def __init__(self, model_name: str = "llava-hf/llava-v1.6-mistral-7b-hf",
                 use_projection: bool = True, feature_dim: int = 4096):
        super().__init__(model_name, feature_dim)
        
        self.use_projection = use_projection
        
        try:
            from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
            
            self.processor = LlavaNextProcessor.from_pretrained(model_name)
            self.model = LlavaNextForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True
            )
            
            self.vision_tower = self.model.vision_tower
            self.multi_modal_projector = self.model.multi_modal_projector
            
        except Exception:
            # Fallback to ViT
            from transformers import ViTModel, ViTProcessor
            self.processor = ViTProcessor.from_pretrained('google/vit-base-patch16-224')
            self.model = ViTModel.from_pretrained('google/vit-base-patch16-224')
            self.vision_tower = self.model
            self.multi_modal_projector = None
            self.hidden_size = 768
            
        # Additional processing
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_norm = nn.LayerNorm(self.hidden_size)
        
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        try:
            with torch.no_grad():
                if hasattr(self.vision_tower, 'forward'):
                    features = self.vision_tower(images)
                    
                    if hasattr(features, 'last_hidden_state'):
                        features = features.last_hidden_state
                        
                    if len(features.shape) > 2:
                        features = features.mean(dim=1)
                        
                    if self.use_projection and hasattr(self, 'multi_modal_projector') and self.multi_modal_projector is not None:
                        features = self.multi_modal_projector(features)
                        
                    features = self.feature_norm(features)
                    return features
                    
        except Exception:
            batch_size = images.shape[0]
            return torch.zeros(batch_size, self.hidden_size, device=images.device)

class HybridEncoder(nn.Module):
    def __init__(self, text_encoder: BaseEncoder, image_encoder: BaseEncoder,
                 fusion_dim: int = 1024, fusion_type: str = "concat"):
        super().__init__()
        
        self.text_encoder = text_encoder
        self.image_encoder = image_encoder
        self.fusion_type = fusion_type
        self.fusion_dim = fusion_dim
        
        text_dim = text_encoder.get_feature_dim()
        image_dim = image_encoder.get_feature_dim()
        
        if fusion_type == "concat":
            input_dim = text_dim + image_dim
        elif fusion_type == "add":
            input_dim = max(text_dim, image_dim)
            if text_dim != image_dim:
                self.text_projection = nn.Linear(text_dim, input_dim)
                self.image_projection = nn.Linear(image_dim, input_dim)
        else:
            input_dim = fusion_dim
            
        self.fusion_layer = nn.Sequential(
            nn.Linear(input_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(fusion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim)
        )
        
    def forward(self, texts: List[str], images: torch.Tensor) -> torch.Tensor:
        text_features = self.text_encoder.encode(texts)
        image_features = self.image_encoder.encode(images)
        
        if self.fusion_type == "concat":
            fused_features = torch.cat([text_features, image_features], dim=-1)
        elif self.fusion_type == "add":
            if hasattr(self, 'text_projection'):
                text_features = self.text_projection(text_features)
            if hasattr(self, 'image_projection'):
                image_features = self.image_projection(image_features)
            fused_features = text_features + image_features
        elif self.fusion_type == "multiply":
            if hasattr(self, 'text_projection'):
                text_features = self.text_projection(text_features)
            if hasattr(self, 'image_projection'):
                image_features = self.image_projection(image_features)
            fused_features = text_features * image_features
        else:
            fused_features = torch.cat([text_features, image_features], dim=-1)
            
        return self.fusion_layer(fused_features)

class PretrainedEncoderWrapper(nn.Module):
    def __init__(self, encoder_name: str, config_override: Optional[Dict] = None):
        super().__init__()
        self.encoder_name = encoder_name
        self.config_override = config_override or {}
        
        self._load_encoder()
        
    def _load_encoder(self):
        try:
            config = AutoConfig.from_pretrained(self.encoder_name)
            
            # Apply config overrides
            for key, value in self.config_override.items():
                setattr(config, key, value)
                
            self.model = AutoModel.from_pretrained(self.encoder_name, config=config)
            self.tokenizer = AutoTokenizer.from_pretrained(self.encoder_name)
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            self.hidden_size = config.hidden_size
            
        except Exception as e:
            self.model = None
            self.tokenizer = None
            self.hidden_size = 768
            
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            return torch.zeros(input_ids.shape[0], self.hidden_size, device=input_ids.device)
            
        try:
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            return outputs.last_hidden_state
        except:
            return torch.zeros(input_ids.shape[0], input_ids.shape[1], self.hidden_size, device=input_ids.device)

class FeatureExtractor(nn.Module):
    def __init__(self, encoders: Dict[str, BaseEncoder], aggregation: str = "concat"):
        super().__init__()
        
        self.encoders = nn.ModuleDict(encoders)
        self.aggregation = aggregation
        
        if aggregation == "concat":
            total_dim = sum(encoder.get_feature_dim() for encoder in encoders.values())
        elif aggregation == "attention":
            total_dim = list(encoders.values())[0].get_feature_dim()
            self.attention_weights = nn.Parameter(torch.ones(len(encoders)) / len(encoders))
        else:
            total_dim = max(encoder.get_feature_dim() for encoder in encoders.values())
            
        self.output_dim = total_dim
        self.final_projection = nn.Linear(total_dim, total_dim)
        
    def forward(self, inputs: Dict[str, Any]) -> torch.Tensor:
        features = {}
        
        for name, encoder in self.encoders.items():
            if name in inputs:
                features[name] = encoder.encode(inputs[name])
                
        if not features:
            return torch.zeros(1, self.output_dim)
            
        if self.aggregation == "concat":
            combined = torch.cat(list(features.values()), dim=-1)
        elif self.aggregation == "attention":
            weighted_features = []
            weights = F.softmax(self.attention_weights, dim=0)
            
            for i, (name, feat) in enumerate(features.items()):
                weighted_features.append(weights[i] * feat)
                
            combined = sum(weighted_features)
        elif self.aggregation == "mean":
            combined = torch.stack(list(features.values())).mean(dim=0)
        else:
            combined = torch.cat(list(features.values()), dim=-1)
            
        return self.final_projection(combined)

class CachedEncoder(nn.Module):
    def __init__(self, base_encoder: BaseEncoder, cache_size: int = 1000):
        super().__init__()
        self.base_encoder = base_encoder
        self.cache_size = cache_size
        self.cache = {}
        self.cache_keys = []
        
    def _get_cache_key(self, inputs: Any) -> str:
        if isinstance(inputs, (list, tuple)):
            return str(hash(tuple(str(x) for x in inputs)))
        return str(hash(str(inputs)))
        
    def encode(self, inputs: Any) -> torch.Tensor:
        cache_key = self._get_cache_key(inputs)
        
        if cache_key in self.cache:
            return self.cache[cache_key].clone()
            
        # Compute new features
        features = self.base_encoder.encode(inputs)
        
        # Update cache
        if len(self.cache) >= self.cache_size:
            # Remove oldest entry
            oldest_key = self.cache_keys.pop(0)
            del self.cache[oldest_key]
            
        self.cache[cache_key] = features.detach().clone()
        self.cache_keys.append(cache_key)
        
        return features
        
    def clear_cache(self):
        self.cache.clear()
        self.cache_keys.clear()

def create_encoder_from_config(config: Dict[str, Any]) -> BaseEncoder:
    encoder_type = config.get('type', 'qwen')
    
    if encoder_type == 'qwen':
        return QwenTextEncoder(
            model_name=config.get('model_name', 'Qwen/Qwen2-7B'),
            max_length=config.get('max_length', 512),
            use_pooling=config.get('pooling', 'cls'),
            freeze_layers=config.get('freeze_layers', 0)
        )
    elif encoder_type == 'llava':
        return LLaVAVisionEncoder(
            model_name=config.get('model_name', 'llava-hf/llava-v1.6-mistral-7b-hf'),
            use_projection=config.get('use_projection', True),
            feature_dim=config.get('feature_dim', 4096)
        )
    elif encoder_type == 'pretrained':
        return PretrainedEncoderWrapper(
            encoder_name=config.get('model_name'),
            config_override=config.get('config_override', {})
        )
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}") 