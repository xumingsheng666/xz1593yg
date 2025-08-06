import os
import json
import time
import random
import numpy as np
from tqdm import tqdm
from PIL import Image
import imghdr
from functools import partial
from urllib.parse import urlparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR
import torchvision.transforms as transforms
import torchvision.models as models

from transformers import (
    AutoModel, AutoTokenizer,
    get_linear_schedule_with_warmup,
    LlavaNextProcessor, LlavaNextForConditionalGeneration
)

import einops
from einops import rearrange, reduce, repeat
import math
try:
    import flash_attn
    from flash_attn import flash_attn_func
    FLASH_ATTN_AVAILABLE = True
except:
    FLASH_ATTN_AVAILABLE = False
import pandas as pd


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def process_string(input_str):
    input_str = input_str.replace('&#39;', ' ')
    input_str = input_str.replace('<b>', '')
    input_str = input_str.replace('</b>', '')
    return input_str


class NewsContextDataset(Dataset):
    
    def __init__(self, context_data_items_dict, queries_root_dir, split='train'):
        self.context_data_items_dict = context_data_items_dict
        self.queries_root_dir = queries_root_dir
        self.idx_to_keys = list(context_data_items_dict.keys())
        self.split = split
        
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.context_data_items_dict)

    def load_img_pil(self, image_path):
        try:
            if imghdr.what(image_path) == 'gif':
                with open(image_path, 'rb') as f:
                    img = Image.open(f)
                    return img.convert('RGB')
            
            with open(image_path, 'rb') as f:
                img = Image.open(f)
                return img.convert('RGB')
        except:
            return None

    def load_imgs_direct_search(self, item_folder_path, direct_dict):
        list_imgs_tensors = []
        keys_to_check = ['images_with_captions', 'images_with_no_captions', 
                        'images_with_caption_matched_tags']
        
        for key1 in keys_to_check:
            if key1 in direct_dict.keys():
                for page in direct_dict[key1]:
                    image_path = os.path.join(item_folder_path, 
                                            page['image_path'].split('/')[-1])
                    pil_img = self.load_img_pil(image_path)
                    if pil_img is None:
                        continue
                    transform_img = self.transform(pil_img)
                    list_imgs_tensors.append(transform_img)
        
        if not list_imgs_tensors:
            return torch.zeros(1, 3, 224, 224)
            
        return torch.stack(list_imgs_tensors, dim=0)

    def load_captions(self, inv_dict):
        captions = ['']
        pages_with_captions_keys = ['all_fully_matched_captions', 
                                   'all_partially_matched_captions']
        
        for key1 in pages_with_captions_keys:
            if key1 in inv_dict.keys():
                for page in inv_dict[key1]:
                    if 'title' in page.keys():
                        item = page['title']
                        item = process_string(item)
                        captions.append(item)
                    
                    if 'caption' in page.keys():
                        sub_captions_list = []
                        unfiltered_captions = []
                        for key2 in page['caption']:
                            sub_caption = page['caption'][key2]
                            sub_caption_filter = process_string(sub_caption)
                            if sub_caption in unfiltered_captions:
                                continue
                            sub_captions_list.append(sub_caption_filter)
                            unfiltered_captions.append(sub_caption)
                        captions = captions + sub_captions_list

        pages_with_title_only_keys = ['partially_matched_no_text', 
                                     'fully_matched_no_text']
        for key1 in pages_with_title_only_keys:
            if key1 in inv_dict.keys():
                for page in inv_dict[key1]:
                    if 'title' in page.keys():
                        title = process_string(page['title'])
                        captions.append(title)
        
        return captions

    def load_captions_weibo(self, direct_dict):
        captions = ['']
        keys = ['images_with_captions', 'images_with_no_captions', 
               'images_with_caption_matched_tags']
        
        for key1 in keys:
            if key1 in direct_dict.keys():
                for page in direct_dict[key1]:
                    if 'page_title' in page.keys():
                        item = page['page_title']
                        item = process_string(item)
                        captions.append(item)
                    
                    if 'caption' in page.keys():
                        sub_captions_list = []
                        unfiltered_captions = []
                        for key2 in page['caption']:
                            sub_caption = page['caption'][key2]
                            sub_caption_filter = process_string(sub_caption)
                            if sub_caption in unfiltered_captions:
                                continue
                            sub_captions_list.append(sub_caption_filter)
                            unfiltered_captions.append(sub_caption)
                        captions = captions + sub_captions_list
        
        return captions

    def load_queries(self, key):
        caption = self.context_data_items_dict[key]['caption']
        image_path = os.path.join(self.queries_root_dir, 
                                 self.context_data_items_dict[key]['image_path'])
        pil_img = self.load_img_pil(image_path)
        if pil_img is None:
            transform_img = torch.zeros(3, 224, 224)
        else:
            transform_img = self.transform(pil_img)
        return transform_img, caption

    def __getitem__(self, idx):
        key = self.idx_to_keys[idx]
        item = self.context_data_items_dict.get(str(key))
        
        direct_path_item = os.path.join(self.queries_root_dir, item['direct_path'])
        inverse_path_item = os.path.join(self.queries_root_dir, item['inv_path'])
        
        inv_ann_dict = json.load(open(os.path.join(inverse_path_item, 
                                                  'inverse_annotation.json')))
        direct_dict = json.load(open(os.path.join(direct_path_item, 
                                                 'direct_annotation.json')))
        
        captions = self.load_captions(inv_ann_dict)
        captions += self.load_captions_weibo(direct_dict)
        imgs = self.load_imgs_direct_search(direct_path_item, direct_dict)
        qImg, qCap = self.load_queries(key)
        
        sample = {
            'caption': captions,
            'imgs': imgs,
            'qImg': qImg,
            'qCap': qCap
        }
        
        if self.split in ['train', 'val']:
            label = int(item['label'])
            sample['label'] = label
        
        return sample, len(captions), imgs.shape[0]


class MixtureOfExperts(nn.Module):
    
    def __init__(self, input_dim, hidden_dim, num_experts=4, top_k=2):
        super(MixtureOfExperts, self).__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        self.gate = nn.Linear(input_dim, num_experts)
        
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, input_dim),
                nn.LayerNorm(input_dim)
            ) for _ in range(num_experts)
        ])
        
        self.load_balance_loss_weight = 0.01
        
    def forward(self, x):
        batch_size, seq_len, dim = x.shape
        x_flat = x.view(-1, dim)
        
        gate_logits = self.gate(x_flat)
        gate_weights = F.softmax(gate_logits, dim=-1)
        
        top_k_weights, top_k_indices = torch.topk(gate_weights, self.top_k, dim=-1)
        top_k_weights = F.softmax(top_k_weights, dim=-1)
        
        expert_outputs = []
        for i, expert in enumerate(self.experts):
            expert_output = expert(x_flat)
            expert_outputs.append(expert_output)
        expert_outputs = torch.stack(expert_outputs, dim=1)
        
        final_output = torch.zeros_like(x_flat)
        for i in range(self.top_k):
            expert_idx = top_k_indices[:, i]
            weight = top_k_weights[:, i].unsqueeze(-1)
            expert_out = expert_outputs[torch.arange(x_flat.size(0)), expert_idx]
            final_output += weight * expert_out
        
        return final_output.view(batch_size, seq_len, dim)


class RingAttention(nn.Module):
    
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super(RingAttention, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
        
    def forward(self, x):
        B, N, C = x.shape
        
        x_norm = self.norm(x)
        
        if FLASH_ATTN_AVAILABLE and x.is_cuda:
            try:
                qkv = self.qkv(x_norm).reshape(B, N, 3, self.num_heads, self.head_dim)
                q, k, v = qkv.permute(2, 0, 1, 3, 4)
                
                out = flash_attn_func(q, k, v, dropout_p=0.1 if self.training else 0.0)
                out = out.reshape(B, N, C)
            except:
                out = self._standard_attention(x_norm, B, N, C)
        else:
            out = self._standard_attention(x_norm, B, N, C)
        
        out = self.proj(out)
        return x + self.dropout(out)
    
    def _standard_attention(self, x, B, N, C):
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return out


class LLaVAImageEncoder(nn.Module):
    
    def __init__(self, model_name='llava-hf/llava-v1.6-mistral-7b-hf'):
        super(LLaVAImageEncoder, self).__init__()
        try:
            self.processor = LlavaNextProcessor.from_pretrained(model_name)
            self.model = LlavaNextForConditionalGeneration.from_pretrained(
                model_name, 
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True
            )
            
            self.vision_tower = self.model.vision_tower
            self.multi_modal_projector = self.model.multi_modal_projector
            self.feature_dim = 4096
            
        except:
            from transformers import ViTModel, ViTProcessor
            self.processor = ViTProcessor.from_pretrained('google/vit-base-patch16-224')
            self.model = ViTModel.from_pretrained('google/vit-base-patch16-224')
            self.feature_dim = 768
        
    def forward(self, images):
        try:
            if hasattr(self, 'vision_tower'):
                with torch.no_grad():
                    image_features = self.vision_tower(images)
                    if hasattr(image_features, 'last_hidden_state'):
                        image_features = image_features.last_hidden_state
                    pooled_features = image_features.mean(dim=1)
                    if hasattr(self, 'multi_modal_projector'):
                        pooled_features = self.multi_modal_projector(pooled_features)
                    return pooled_features
            else:
                with torch.no_grad():
                    outputs = self.model(images)
                    return outputs.last_hidden_state[:, 0]
        except:
            batch_size = images.shape[0]
            return torch.zeros(batch_size, self.feature_dim, device=images.device)


class MultimodalNetwork(nn.Module):
    
    def __init__(self, mode='multimodal', num_classes=3):
        super(MultimodalNetwork, self).__init__()
        self.mode = mode
        self.num_classes = num_classes
        
        try:
            self.text_encoder = AutoModel.from_pretrained('Qwen/Qwen2-7B')
            self.tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2-7B')
            text_hidden_size = 3584
        except:
            self.text_encoder = AutoModel.from_pretrained('microsoft/deberta-v3-large')
            self.tokenizer = AutoTokenizer.from_pretrained('microsoft/deberta-v3-large')
            text_hidden_size = 1024
        
        self.image_encoder = LLaVAImageEncoder()
        
        self.unified_dim = 1024
        self.text_projection = nn.Linear(text_hidden_size, self.unified_dim)
        self.image_projection = nn.Linear(self.image_encoder.feature_dim, self.unified_dim)
        
        self.ring_attention_layers = nn.ModuleList([
            RingAttention(self.unified_dim, num_heads=8) for _ in range(4)
        ])
        
        self.text_moe = MixtureOfExperts(self.unified_dim, self.unified_dim * 2, num_experts=4, top_k=2)
        self.image_moe = MixtureOfExperts(self.unified_dim, self.unified_dim * 2, num_experts=4, top_k=2)
        self.fusion_moe = MixtureOfExperts(self.unified_dim, self.unified_dim * 4, num_experts=8, top_k=3)
        
        if self.mode == 'text':
            self.classifier = nn.Linear(self.unified_dim, num_classes)
        else:
            self.classifier = nn.Linear(self.unified_dim, num_classes)
        
        self.layer_norm = nn.LayerNorm(self.unified_dim)

    def encode_text_batch(self, texts, max_length=512):
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        encoded = self.tokenizer(
            texts, 
            max_length=max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        device = next(self.parameters()).device
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        try:
            with torch.no_grad():
                outputs = self.text_encoder(input_ids=input_ids, 
                                          attention_mask=attention_mask)
            
            if hasattr(outputs, 'last_hidden_state'):
                return outputs.last_hidden_state
            else:
                return outputs[0]
        except:
            batch_size = len(texts)
            return torch.zeros(batch_size, max_length, self.text_projection.in_features, device=device)

    def forward(self, qCap, qImg, caps, imgs):
        device = next(self.parameters()).device
        
        qcap_features = self.encode_text_batch(qCap)
        qcap_features = self.text_projection(qcap_features[:, 0, :])
        qcap_features = qcap_features.unsqueeze(1)
        
        if self.mode == 'text':
            logits = self.classifier(qcap_features.squeeze(1))
            return logits
        
        batch_size = len(qCap)
        
        caps_features_list = []
        for i, caption_list in enumerate(caps):
            if caption_list and any(cap.strip() for cap in caption_list):
                valid_captions = [cap for cap in caption_list[:5] if cap.strip()]
                if valid_captions:
                    try:
                        cap_features = self.encode_text_batch(valid_captions)
                        cap_feature_avg = cap_features[:, 0, :].mean(dim=0)
                        cap_feature_projected = self.text_projection(cap_feature_avg).unsqueeze(0)
                        caps_features_list.append(cap_feature_projected)
                    except:
                        caps_features_list.append(torch.zeros(1, self.unified_dim, device=device))
                else:
                    caps_features_list.append(torch.zeros(1, self.unified_dim, device=device))
            else:
                caps_features_list.append(torch.zeros(1, self.unified_dim, device=device))
        
        caps_features = torch.stack(caps_features_list, dim=0)
        
        qImg = qImg.to(device)
        imgs = imgs.to(device)
        
        qImg_features = []
        for i in range(batch_size):
            try:
                qimg_feat = self.image_encoder(qImg[i].unsqueeze(0))
                qimg_feat_projected = self.image_projection(qimg_feat.squeeze(0))
                qImg_features.append(qimg_feat_projected)
            except:
                qImg_features.append(torch.zeros(self.unified_dim, device=device))
        qImg_features = torch.stack(qImg_features, dim=0).unsqueeze(1)
        
        imgs_features = []
        for i in range(batch_size):
            try:
                img_batch = imgs[i]
                if img_batch.shape[0] > 0:
                    img_feat = self.image_encoder(img_batch)
                    img_feat = img_feat.mean(dim=0)
                    img_feat_projected = self.image_projection(img_feat)
                else:
                    img_feat_projected = torch.zeros(self.unified_dim, device=device)
                imgs_features.append(img_feat_projected)
            except:
                imgs_features.append(torch.zeros(self.unified_dim, device=device))
        imgs_features = torch.stack(imgs_features, dim=0).unsqueeze(1)
        
        text_features = torch.cat([qcap_features, caps_features], dim=1)
        text_features = self.text_moe(text_features)
        
        image_features = torch.cat([qImg_features, imgs_features], dim=1)
        image_features = self.image_moe(image_features)
        
        fused_features = torch.cat([text_features, image_features], dim=1)
        
        for ring_attn in self.ring_attention_layers:
            fused_features = ring_attn(fused_features)
        
        fused_features = self.fusion_moe(fused_features)
        
        attention_weights = F.softmax(
            torch.mean(fused_features, dim=-1, keepdim=True), dim=1
        )
        fused_features = torch.sum(fused_features * attention_weights, dim=1)
        fused_features = self.layer_norm(fused_features)
        
        logits = self.classifier(fused_features)
        return logits


def collate_fn_train(batch):
    samples = [item[0] for item in batch]
    max_captions_len = max([item[1] for item in batch])
    max_images_len = max([item[2] for item in batch])
    
    labels = []
    qCap_batch = []
    qImg_batch = []
    img_batch = []
    cap_batch = []
    
    for sample in samples:
        if 'label' in sample:
            labels.append(sample['label'])
        
        captions = sample['caption']
        cap_len = len(captions)
        for i in range(max_captions_len - cap_len):
            captions.append("")
        cap_batch.append(captions)
        
        imgs = sample['imgs']
        if len(imgs.shape) > 2:
            padding_size = (max_images_len - imgs.shape[0], 
                          imgs.shape[1], imgs.shape[2], imgs.shape[3])
            padded_imgs = torch.cat([imgs, torch.zeros(padding_size)], dim=0)
        else:
            padding_size = (max_images_len - imgs.shape[0], imgs.shape[1])
            padded_imgs = torch.cat([imgs, torch.zeros(padding_size)], dim=0)
        
        img_batch.append(padded_imgs)
        qImg_batch.append(sample['qImg'])
        qCap_batch.append(sample['qCap'])
    
    img_batch = torch.stack(img_batch, dim=0)
    qImg_batch = torch.stack(qImg_batch, dim=0)
    
    if labels:
        labels = torch.tensor(labels, dtype=torch.long)
        return labels, cap_batch, img_batch, qCap_batch, qImg_batch
    else:
        return cap_batch, img_batch, qCap_batch, qImg_batch


def collate_fn_test(batch):
    return collate_fn_train(batch)


def evaluate(model, criterion, dataloader, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            labels, cap_batch, img_batch, qCap_batch, qImg_batch = batch
            labels = labels.to(device)
            
            outputs = model(qCap=qCap_batch, qImg=qImg_batch, 
                          caps=cap_batch, imgs=img_batch)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = correct / total
    avg_loss = total_loss / len(dataloader)
    
    return avg_loss, accuracy


def train_model(model, train_loader, val_loader, num_epochs=5, 
                learning_rate=1e-4, device='cuda'):
    
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {
            'params': [p for n, p in model.named_parameters() 
                      if not any(nd in n for nd in no_decay)],
            'weight_decay': 1e-4,
        },
        {
            'params': [p for n, p in model.named_parameters() 
                      if any(nd in n for nd in no_decay)],
            'weight_decay': 0.0,
        },
    ]
    
    optimizer = AdamW(optimizer_grouped_parameters, lr=learning_rate)
    
    num_training_steps = len(train_loader) * num_epochs
    warmup_steps = int(num_training_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, 
        num_training_steps=num_training_steps
    )
    
    os.makedirs("checkpoint", exist_ok=True)
    os.makedirs("best_model", exist_ok=True)
    
    best_accuracy = 0.0
    global_step = 0
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for step, batch in enumerate(progress_bar):
            labels, cap_batch, img_batch, qCap_batch, qImg_batch = batch
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(qCap=qCap_batch, qImg=qImg_batch, 
                          caps=cap_batch, imgs=img_batch)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            epoch_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            epoch_total += labels.size(0)
            epoch_correct += (predicted == labels).sum().item()
            
            global_step += 1
            
            if step % 10 == 0:
                current_acc = epoch_correct / epoch_total
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{current_acc:.4f}'
                })
        
        val_loss, val_accuracy = evaluate(model, criterion, val_loader, device)
        
        checkpoint_path = f"checkpoint/epoch_{epoch+1}.pth"
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': epoch_loss / len(train_loader),
            'accuracy': val_accuracy,
        }, checkpoint_path)
        
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_model_path = "best_model/model_best.pth"
            torch.save(model.state_dict(), best_model_path)
    
    return model


def predict(model, test_loader, device='cuda'):
    model.eval()
    results = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Predicting"):
            if len(batch) == 4:
                cap_batch, img_batch, qCap_batch, qImg_batch = batch
            else:
                _, cap_batch, img_batch, qCap_batch, qImg_batch = batch
            
            outputs = model(qCap=qCap_batch, qImg=qImg_batch, 
                          caps=cap_batch, imgs=img_batch)
            probabilities = F.softmax(outputs, dim=-1)
            predicted = torch.argmax(probabilities, dim=1)
            results.extend(predicted.cpu().numpy().tolist())
    
    return results


def main():
    set_seed(42)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    data_root = "./queries_dataset_merge"
    
    try:
        with open(f"{data_root}/dataset_items_train.json") as f:
            data_items_train = json.load(f)
        with open(f"{data_root}/dataset_items_val.json") as f:
            data_items_val = json.load(f)
        with open(f"{data_root}/dataset_items_test.json") as f:
            data_items_test = json.load(f)
    except FileNotFoundError:
        print("请确保数据文件路径正确")
        print(f"当前查找路径: {os.path.abspath(data_root)}")
        return
    
    train_dataset = NewsContextDataset(data_items_train, data_root, 'train')
    val_dataset = NewsContextDataset(data_items_val, data_root, 'val')
    test_dataset = NewsContextDataset(data_items_test, data_root, 'test')
    
    train_loader = DataLoader(
        train_dataset, batch_size=1, shuffle=True, 
        collate_fn=collate_fn_train, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, 
        collate_fn=collate_fn_train, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False, 
        collate_fn=collate_fn_test, num_workers=0
    )
    
    model = MultimodalNetwork(mode='multimodal', num_classes=3)
    
    model = train_model(model, train_loader, val_loader, 
                       num_epochs=3, learning_rate=5e-5, device=device)
    
    best_model_path = "best_model/model_best.pth"
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))
    
    model.to(device)
    predictions = predict(model, test_loader, device)
    
    id2name = {0: "non-rumor", 1: "rumor", 2: "unverified"}
    result_labels = [id2name[pred] for pred in predictions]
    
    result_df = pd.DataFrame({
        'id': list(range(len(result_labels))),
        'label': result_labels
    })
    result_df.to_csv("result.csv", index=False)


if __name__ == "__main__":
    main()