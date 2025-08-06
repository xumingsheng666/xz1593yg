import os
import json
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.nn.utils.rnn import pad_sequence
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import random
from collections import defaultdict

class CustomBatchSampler(Sampler):
    def __init__(self, dataset, batch_size: int, shuffle: bool = True, 
                 drop_last: bool = False, seed: int = 42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        
        self.epoch = 0
        self._prepare_batches()
        
    def _prepare_batches(self):
        indices = list(range(len(self.dataset)))
        
        if self.shuffle:
            # Use epoch-based seeding for reproducibility
            random.seed(self.seed + self.epoch)
            random.shuffle(indices)
        
        self.batches = []
        for i in range(0, len(indices), self.batch_size):
            batch = indices[i:i + self.batch_size]
            if len(batch) == self.batch_size or not self.drop_last:
                self.batches.append(batch)
    
    def __iter__(self):
        return iter(self.batches)
    
    def __len__(self):
        return len(self.batches)
    
    def set_epoch(self, epoch: int):
        self.epoch = epoch
        self._prepare_batches()

class BalancedBatchSampler(Sampler):
    def __init__(self, dataset, batch_size: int, num_classes: int = 3):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_classes = num_classes
        
        # Group indices by class
        self.class_indices = defaultdict(list)
        for idx in range(len(dataset)):
            try:
                sample, _, _ = dataset[idx]
                if 'label' in sample:
                    label = sample['label']
                    self.class_indices[label].append(idx)
            except:
                continue
        
        self.min_class_size = min(len(indices) for indices in self.class_indices.values())
        
    def __iter__(self):
        # Balance classes in each batch
        batches = []
        samples_per_class = self.batch_size // self.num_classes
        remainder = self.batch_size % self.num_classes
        
        # Create balanced batches
        max_batches = self.min_class_size // samples_per_class
        
        for batch_idx in range(max_batches):
            batch = []
            
            for class_id in range(self.num_classes):
                if class_id in self.class_indices:
                    start_idx = batch_idx * samples_per_class
                    end_idx = start_idx + samples_per_class
                    
                    if class_id < remainder:
                        end_idx += 1
                        
                    class_samples = self.class_indices[class_id][start_idx:end_idx]
                    batch.extend(class_samples)
            
            if batch:
                batches.append(batch)
        
        # Shuffle batches
        random.shuffle(batches)
        return iter(batches)
    
    def __len__(self):
        if not self.class_indices:
            return 0
        samples_per_class = self.batch_size // self.num_classes
        return self.min_class_size // samples_per_class

class DynamicBatchSampler(Sampler):
    def __init__(self, dataset, max_tokens: int = 512, max_images: int = 10):
        self.dataset = dataset
        self.max_tokens = max_tokens
        self.max_images = max_images
        
        # Pre-compute sizes for all samples
        self.sample_sizes = []
        for idx in range(len(dataset)):
            try:
                sample, caption_len, image_count = dataset[idx]
                self.sample_sizes.append((idx, caption_len, image_count))
            except:
                self.sample_sizes.append((idx, 1, 1))
    
    def __iter__(self):
        # Sort by size for efficient batching
        sorted_samples = sorted(self.sample_sizes, key=lambda x: (x[1], x[2]))
        
        batches = []
        current_batch = []
        current_tokens = 0
        current_images = 0
        
        for idx, caption_len, image_count in sorted_samples:
            # Check if adding this sample would exceed limits
            new_tokens = max(current_tokens, caption_len)
            new_images = max(current_images, image_count)
            
            if (current_batch and 
                (new_tokens > self.max_tokens or new_images > self.max_images)):
                # Start new batch
                batches.append(current_batch)
                current_batch = [idx]
                current_tokens = caption_len
                current_images = image_count
            else:
                current_batch.append(idx)
                current_tokens = new_tokens
                current_images = new_images
        
        if current_batch:
            batches.append(current_batch)
        
        random.shuffle(batches)
        return iter(batches)
    
    def __len__(self):
        # Estimate number of batches
        return max(1, len(self.sample_sizes) // 4)

class MultiModalCollator:
    def __init__(self, pad_token_id: int = 0, max_length: int = 512):
        self.pad_token_id = pad_token_id
        self.max_length = max_length
    
    def __call__(self, batch) -> Tuple:
        return self.collate_batch(batch)
    
    def collate_batch(self, batch):
        # Extract components from batch
        samples = [item[0] for item in batch]
        caption_lens = [item[1] for item in batch]
        image_counts = [item[2] for item in batch]
        
        # Separate components
        labels = []
        captions = []
        images = []
        q_captions = []
        q_images = []
        
        max_caption_len = max(caption_lens) if caption_lens else 1
        max_image_count = max(image_counts) if image_counts else 1
        
        for sample in samples:
            # Handle labels
            if 'label' in sample:
                labels.append(sample['label'])
            
            # Handle captions
            sample_captions = sample.get('caption', [''])
            # Pad to max length
            while len(sample_captions) < max_caption_len:
                sample_captions.append('')
            captions.append(sample_captions[:max_caption_len])
            
            # Handle images
            sample_images = sample.get('imgs', torch.zeros(1, 3, 224, 224))
            if len(sample_images.shape) == 3:
                sample_images = sample_images.unsqueeze(0)
            
            # Pad images to max count
            current_count = sample_images.shape[0]
            if current_count < max_image_count:
                padding_shape = (max_image_count - current_count,) + sample_images.shape[1:]
                padding = torch.zeros(padding_shape)
                sample_images = torch.cat([sample_images, padding], dim=0)
            
            images.append(sample_images[:max_image_count])
            
            # Handle query components
            q_captions.append(sample.get('qCap', ''))
            q_images.append(sample.get('qImg', torch.zeros(3, 224, 224)))
        
        # Stack tensors
        if images:
            images = torch.stack(images, dim=0)
        else:
            images = torch.zeros(len(samples), max_image_count, 3, 224, 224)
            
        if q_images:
            q_images = torch.stack(q_images, dim=0)
        else:
            q_images = torch.zeros(len(samples), 3, 224, 224)
        
        # Return appropriate format
        if labels:
            labels_tensor = torch.tensor(labels, dtype=torch.long)
            return labels_tensor, captions, images, q_captions, q_images
        else:
            return captions, images, q_captions, q_images

class AdaptiveCollator(MultiModalCollator):
    def __init__(self, pad_token_id: int = 0, max_length: int = 512, 
                 adaptive_padding: bool = True):
        super().__init__(pad_token_id, max_length)
        self.adaptive_padding = adaptive_padding
    
    def collate_batch(self, batch):
        if not self.adaptive_padding:
            return super().collate_batch(batch)
        
        # Use only the actual maximum sizes in this batch
        samples = [item[0] for item in batch]
        
        # Find actual maximums
        max_captions = max(len(sample.get('caption', [''])) for sample in samples)
        max_images = 1
        
        for sample in samples:
            imgs = sample.get('imgs', torch.zeros(1, 3, 224, 224))
            if len(imgs.shape) >= 3:
                current_max = imgs.shape[0] if len(imgs.shape) == 4 else 1
                max_images = max(max_images, current_max)
        
        # Temporarily override maximums
        original_batch = [(item[0], max_captions, max_images) for item in batch]
        
        return super().collate_batch(original_batch)

class DataLoaderFactory:
    @staticmethod
    def create_dataloader(dataset, batch_size: int = 1, shuffle: bool = True,
                         num_workers: int = 0, collate_fn=None, 
                         sampler_type: str = 'default', **kwargs):
        
        if collate_fn is None:
            collate_fn = MultiModalCollator()
        
        # Create appropriate sampler
        if sampler_type == 'balanced':
            sampler = BalancedBatchSampler(dataset, batch_size, **kwargs)
            return DataLoader(dataset, batch_sampler=sampler, 
                            collate_fn=collate_fn, num_workers=num_workers)
        
        elif sampler_type == 'dynamic':
            sampler = DynamicBatchSampler(dataset, **kwargs)
            return DataLoader(dataset, batch_sampler=sampler,
                            collate_fn=collate_fn, num_workers=num_workers)
        
        elif sampler_type == 'custom':
            sampler = CustomBatchSampler(dataset, batch_size, shuffle, **kwargs)
            return DataLoader(dataset, batch_sampler=sampler,
                            collate_fn=collate_fn, num_workers=num_workers)
        
        else:  # default
            return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                            collate_fn=collate_fn, num_workers=num_workers, **kwargs)

class CachedDataLoader:
    def __init__(self, dataloader, cache_size: int = 100):
        self.dataloader = dataloader
        self.cache_size = cache_size
        self.cache = {}
        self.cache_order = []
        
    def __iter__(self):
        for batch_idx, batch in enumerate(self.dataloader):
            if batch_idx in self.cache:
                yield self.cache[batch_idx]
            else:
                # Add to cache
                if len(self.cache) >= self.cache_size:
                    # Remove oldest
                    oldest_idx = self.cache_order.pop(0)
                    del self.cache[oldest_idx]
                
                self.cache[batch_idx] = batch
                self.cache_order.append(batch_idx)
                yield batch
    
    def __len__(self):
        return len(self.dataloader)

class PrefetchDataLoader:
    def __init__(self, dataloader, device: torch.device, prefetch_factor: int = 2):
        self.dataloader = dataloader
        self.device = device
        self.prefetch_factor = prefetch_factor
        
    def __iter__(self):
        stream = torch.cuda.Stream() if self.device.type == 'cuda' else None
        
        def preload_batch(batch):
            if stream is not None:
                with torch.cuda.stream(stream):
                    return self._move_to_device(batch)
            else:
                return self._move_to_device(batch)
        
        # Preload first batch
        dataloader_iter = iter(self.dataloader)
        try:
            next_batch = next(dataloader_iter)
            next_batch = preload_batch(next_batch)
        except StopIteration:
            return
        
        for batch in dataloader_iter:
            # Yield current batch
            if stream is not None:
                torch.cuda.current_stream().wait_stream(stream)
            yield next_batch
            
            # Preload next batch
            next_batch = preload_batch(batch)
        
        # Yield last batch
        if stream is not None:
            torch.cuda.current_stream().wait_stream(stream)
        yield next_batch
    
    def _move_to_device(self, batch):
        if isinstance(batch, (list, tuple)):
            return [self._move_to_device(item) for item in batch]
        elif isinstance(batch, dict):
            return {k: self._move_to_device(v) for k, v in batch.items()}
        elif isinstance(batch, torch.Tensor):
            return batch.to(self.device, non_blocking=True)
        else:
            return batch
    
    def __len__(self):
        return len(self.dataloader)

def create_stratified_split(dataset, train_ratio: float = 0.7, 
                          val_ratio: float = 0.15, test_ratio: float = 0.15,
                          random_state: int = 42):
    
    # Group samples by label
    label_groups = defaultdict(list)
    for idx in range(len(dataset)):
        try:
            sample, _, _ = dataset[idx]
            if 'label' in sample:
                label_groups[sample['label']].append(idx)
        except:
            continue
    
    train_indices = []
    val_indices = []
    test_indices = []
    
    random.seed(random_state)
    
    for label, indices in label_groups.items():
        random.shuffle(indices)
        
        n_train = int(len(indices) * train_ratio)
        n_val = int(len(indices) * val_ratio)
        
        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train:n_train + n_val])
        test_indices.extend(indices[n_train + n_val:])
    
    return train_indices, val_indices, test_indices 