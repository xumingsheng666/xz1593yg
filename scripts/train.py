import os
import sys
import argparse
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import logging
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import get_config
from utils.metrics import RumorDetectionMetrics
from utils.data_preprocessing import DataValidator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TrainingManager:
    def __init__(self, config, model, train_loader, val_loader, device):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        self.setup_optimizer()
        self.setup_criterion()
        self.setup_metrics()
        self.setup_checkpointing()
        
    def setup_optimizer(self):
        no_decay = ['bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                'weight_decay': self.config.training.weight_decay,
            },
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0,
            },
        ]
        
        self.optimizer = AdamW(
            optimizer_grouped_parameters, 
            lr=self.config.training.learning_rate
        )
        
        # Learning rate scheduler
        num_training_steps = len(self.train_loader) * self.config.training.num_epochs
        warmup_steps = int(num_training_steps * self.config.training.warmup_ratio)
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps
        )
        
    def setup_criterion(self):
        self.criterion = nn.CrossEntropyLoss()
        
    def setup_metrics(self):
        self.train_metrics = RumorDetectionMetrics()
        self.val_metrics = RumorDetectionMetrics()
        
    def setup_checkpointing(self):
        os.makedirs(self.config.training.checkpoint_dir, exist_ok=True)
        os.makedirs(self.config.training.best_model_dir, exist_ok=True)
        
        self.best_val_accuracy = 0.0
        self.best_val_f1 = 0.0
        
    def train_epoch(self, epoch):
        self.model.train()
        self.train_metrics.reset()
        
        total_loss = 0
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(
            self.train_loader, 
            desc=f"Training Epoch {epoch+1}/{self.config.training.num_epochs}"
        )
        
        for step, batch in enumerate(progress_bar):
            self.optimizer.zero_grad()
            
            # Move batch to device
            labels, cap_batch, img_batch, qCap_batch, qImg_batch = batch
            labels = labels.to(self.device)
            
            # Forward pass
            try:
                outputs = self.model(
                    qCap=qCap_batch, 
                    qImg=qImg_batch, 
                    caps=cap_batch, 
                    imgs=img_batch
                )
                
                loss = self.criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                if self.config.training.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config.training.max_grad_norm
                    )
                
                self.optimizer.step()
                self.scheduler.step()
                
                # Update metrics
                predictions = torch.argmax(outputs, dim=1)
                self.train_metrics.update(predictions, labels)
                
                total_loss += loss.item()
                
                # Update progress bar
                if step % 10 == 0:
                    current_lr = self.scheduler.get_last_lr()[0]
                    progress_bar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'lr': f'{current_lr:.2e}'
                    })
                    
            except Exception as e:
                logger.error(f"Error in training step {step}: {e}")
                continue
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        train_accuracy = self.train_metrics.compute_accuracy()
        
        return avg_loss, train_accuracy
    
    def validate_epoch(self, epoch):
        self.model.eval()
        self.val_metrics.reset()
        
        total_loss = 0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                labels, cap_batch, img_batch, qCap_batch, qImg_batch = batch
                labels = labels.to(self.device)
                
                try:
                    outputs = self.model(
                        qCap=qCap_batch,
                        qImg=qImg_batch,
                        caps=cap_batch,
                        imgs=img_batch
                    )
                    
                    loss = self.criterion(outputs, labels)
                    total_loss += loss.item()
                    
                    predictions = torch.argmax(outputs, dim=1)
                    self.val_metrics.update(predictions, labels)
                    
                except Exception as e:
                    logger.error(f"Error in validation: {e}")
                    continue
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        val_metrics = self.val_metrics.compute_all_metrics()
        
        return avg_loss, val_metrics
    
    def save_checkpoint(self, epoch, train_loss, val_metrics, is_best=False):
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_loss': train_loss,
            'val_metrics': val_metrics,
            'config': self.config.__dict__
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(
            self.config.training.checkpoint_dir, 
            f'epoch_{epoch+1}.pth'
        )
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(
                self.config.training.best_model_dir, 
                'model_best.pth'
            )
            torch.save(self.model.state_dict(), best_path)
            
            # Save best metrics
            metrics_path = os.path.join(
                self.config.training.best_model_dir,
                'best_metrics.json'
            )
            with open(metrics_path, 'w') as f:
                json.dump(val_metrics, f, indent=2)
    
    def train(self):
        logger.info("Starting training...")
        
        for epoch in range(self.config.training.num_epochs):
            # Training phase
            train_loss, train_accuracy = self.train_epoch(epoch)
            
            # Validation phase
            val_loss, val_metrics = self.validate_epoch(epoch)
            
            # Check if this is the best model
            val_accuracy = val_metrics.get('accuracy', 0)
            val_f1 = val_metrics.get('f1', 0)
            
            is_best = (val_accuracy > self.best_val_accuracy or 
                      (val_accuracy == self.best_val_accuracy and val_f1 > self.best_val_f1))
            
            if is_best:
                self.best_val_accuracy = val_accuracy
                self.best_val_f1 = val_f1
            
            # Save checkpoint
            self.save_checkpoint(epoch, train_loss, val_metrics, is_best)
            
            # Log results
            logger.info(f"Epoch {epoch+1}/{self.config.training.num_epochs}")
            logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}, Val F1: {val_f1:.4f}")
            
            if is_best:
                logger.info("New best model saved!")
        
        logger.info("Training completed!")
        logger.info(f"Best validation accuracy: {self.best_val_accuracy:.4f}")
        logger.info(f"Best validation F1: {self.best_val_f1:.4f}")

def parse_args():
    parser = argparse.ArgumentParser(description='Train multimodal rumor detection model')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--data_root', type=str, default='./queries_dataset_merge',
                       help='Path to dataset root directory')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=5e-5, help='Learning rate')
    parser.add_argument('--device', type=str, default='auto', 
                       choices=['auto', 'cpu', 'cuda'], help='Device to use')
    parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')
    parser.add_argument('--validate_only', action='store_true', 
                       help='Only run validation')
    
    return parser.parse_args()

def setup_device(device_arg):
    if device_arg == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_arg)
    
    logger.info(f"Using device: {device}")
    return device

def main():
    args = parse_args()
    
    # Setup device
    device = setup_device(args.device)
    
    # Load configuration
    config = get_config()
    
    # Override config with command line arguments
    if args.data_root:
        config.training.data_root = args.data_root
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.epochs:
        config.training.num_epochs = args.epochs
    if args.lr:
        config.training.learning_rate = args.lr
    
    # Validate dataset structure
    validator = DataValidator()
    validation_results = validator.validate_dataset_structure(config.training.data_root)
    
    if not all(validation_results.values()):
        logger.error("Dataset validation failed:")
        for file_name, is_valid in validation_results.items():
            if not is_valid:
                logger.error(f"  Missing or invalid: {file_name}")
        return
    
    logger.info("Dataset validation passed")
    
    # Note: In a real implementation, you would:
    # 1. Load the actual model from main.py
    # 2. Create datasets and dataloaders
    # 3. Initialize the training manager
    # 4. Start training
    
    logger.info("Training script setup completed")
    logger.info("Note: This is a template script for the actual training implementation")

if __name__ == "__main__":
    main() 