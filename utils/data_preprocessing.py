import os
import json
import re
import numpy as np
from typing import List, Dict, Tuple, Optional
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class TextProcessor:
    def __init__(self, max_length: int = 512):
        self.max_length = max_length
        self.html_pattern = re.compile(r'<[^>]+>')
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        
    def clean_text(self, text: str) -> str:
        if not text:
            return ""
        
        # Remove HTML tags
        text = self.html_pattern.sub(' ', text)
        # Remove URLs
        text = self.url_pattern.sub(' ', text)
        # Remove special characters
        text = text.replace('&#39;', "'").replace('&quot;', '"')
        text = text.replace('<b>', '').replace('</b>', '')
        # Normalize whitespace
        text = ' '.join(text.split())
        
        return text.strip()
    
    def truncate_text(self, text: str, max_length: Optional[int] = None) -> str:
        max_len = max_length or self.max_length
        if len(text) <= max_len:
            return text
        return text[:max_len-3] + "..."
    
    def process_captions_list(self, captions: List[str]) -> List[str]:
        processed = []
        for caption in captions:
            cleaned = self.clean_text(caption)
            if cleaned and cleaned not in processed:
                processed.append(self.truncate_text(cleaned))
        return processed

class ImageProcessor:
    def __init__(self, size: int = 224):
        self.size = size
        self.transform = transforms.Compose([
            transforms.Resize(int(size * 1.143)),  # 256 for 224
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        self.augment_transform = transforms.Compose([
            transforms.Resize(int(size * 1.143)),
            transforms.RandomCrop(size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def load_image(self, image_path: str, augment: bool = False) -> Optional[torch.Tensor]:
        try:
            with open(image_path, 'rb') as f:
                image = Image.open(f).convert('RGB')
                
            transform = self.augment_transform if augment else self.transform
            return transform(image)
            
        except Exception:
            return None
    
    def create_dummy_image(self) -> torch.Tensor:
        return torch.zeros(3, self.size, self.size)

class DataValidator:
    @staticmethod
    def validate_annotation_file(file_path: str) -> bool:
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            required_keys = ['images_with_captions', 'images_with_no_captions']
            return all(key in data for key in required_keys)
            
        except (json.JSONDecodeError, FileNotFoundError):
            return False
    
    @staticmethod
    def validate_dataset_structure(data_root: str) -> Dict[str, bool]:
        validation_results = {}
        
        required_files = [
            'dataset_items_train.json',
            'dataset_items_val.json', 
            'dataset_items_test.json'
        ]
        
        for file_name in required_files:
            file_path = os.path.join(data_root, file_name)
            validation_results[file_name] = os.path.exists(file_path)
            
        return validation_results

class FeatureCache:
    def __init__(self, cache_dir: str = "./cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
    def get_cache_path(self, key: str, feature_type: str) -> str:
        return os.path.join(self.cache_dir, f"{key}_{feature_type}.npz")
    
    def save_features(self, key: str, feature_type: str, features: np.ndarray):
        cache_path = self.get_cache_path(key, feature_type)
        np.savez_compressed(cache_path, features=features)
    
    def load_features(self, key: str, feature_type: str) -> Optional[np.ndarray]:
        cache_path = self.get_cache_path(key, feature_type)
        if os.path.exists(cache_path):
            try:
                data = np.load(cache_path)
                return data['features']
            except:
                return None
        return None

def preprocess_dataset_batch(data_items: Dict, data_root: str, split: str) -> Dict:
    text_processor = TextProcessor()
    image_processor = ImageProcessor()
    
    processed_items = {}
    
    for key, item in data_items.items():
        try:
            # Process text data
            caption = text_processor.clean_text(item.get('caption', ''))
            
            # Validate paths
            direct_path = os.path.join(data_root, item.get('direct_path', ''))
            inverse_path = os.path.join(data_root, item.get('inv_path', ''))
            
            if os.path.exists(direct_path) and os.path.exists(inverse_path):
                processed_items[key] = {
                    'caption': caption,
                    'direct_path': item['direct_path'],
                    'inv_path': item['inv_path'],
                    'image_path': item.get('image_path', ''),
                    'split': split
                }
                
                if split in ['train', 'val']:
                    processed_items[key]['label'] = int(item.get('label', 0))
                    
        except Exception:
            continue
            
    return processed_items 