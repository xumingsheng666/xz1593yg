import os
import sys
import argparse
import json
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pandas as pd
from tqdm import tqdm
import logging
from pathlib import Path
from typing import List, Dict

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import get_config
from utils.metrics import RumorDetectionMetrics
from utils.data_preprocessing import DataValidator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class InferenceEngine:
    def __init__(self, model, device, class_names=None):
        self.model = model
        self.device = device
        self.class_names = class_names or ['non-rumor', 'rumor', 'unverified']
        
        self.model.to(device)
        self.model.eval()
        
    def predict_batch(self, batch) -> Dict:
        with torch.no_grad():
            if len(batch) == 4:  # Test data without labels
                cap_batch, img_batch, qCap_batch, qImg_batch = batch
                has_labels = False
            else:  # Data with labels
                labels, cap_batch, img_batch, qCap_batch, qImg_batch = batch
                labels = labels.to(self.device)
                has_labels = True
            
            try:
                outputs = self.model(
                    qCap=qCap_batch,
                    qImg=qImg_batch,
                    caps=cap_batch,
                    imgs=img_batch
                )
                
                # Get probabilities and predictions
                probabilities = F.softmax(outputs, dim=-1)
                predictions = torch.argmax(probabilities, dim=1)
                
                # Prepare results
                results = {
                    'predictions': predictions.cpu().numpy(),
                    'probabilities': probabilities.cpu().numpy(),
                    'logits': outputs.cpu().numpy()
                }
                
                if has_labels:
                    results['labels'] = labels.cpu().numpy()
                
                return results
                
            except Exception as e:
                logger.error(f"Error during inference: {e}")
                batch_size = len(qCap_batch)
                return {
                    'predictions': [0] * batch_size,
                    'probabilities': [[1.0, 0.0, 0.0]] * batch_size,
                    'logits': [[1.0, 0.0, 0.0]] * batch_size
                }
    
    def predict_dataset(self, dataloader, return_metrics=False):
        all_predictions = []
        all_probabilities = []
        all_logits = []
        all_labels = []
        
        metrics = RumorDetectionMetrics() if return_metrics else None
        
        logger.info("Starting inference...")
        
        for batch in tqdm(dataloader, desc="Inference"):
            batch_results = self.predict_batch(batch)
            
            all_predictions.extend(batch_results['predictions'])
            all_probabilities.extend(batch_results['probabilities'])
            all_logits.extend(batch_results['logits'])
            
            if 'labels' in batch_results:
                all_labels.extend(batch_results['labels'])
                
                if metrics:
                    metrics.update(
                        batch_results['predictions'],
                        batch_results['labels'],
                        batch_results['probabilities']
                    )
        
        results = {
            'predictions': all_predictions,
            'probabilities': all_probabilities,
            'logits': all_logits,
            'class_names': self.class_names
        }
        
        if all_labels:
            results['labels'] = all_labels
            
        if metrics:
            results['metrics'] = metrics.compute_all_metrics()
            rumor_metrics = metrics.compute_rumor_specific_metrics()
            results['rumor_metrics'] = rumor_metrics
            
        return results
    
    def predict_single(self, query_caption: str, query_image, 
                      context_captions: List[str], context_images) -> Dict:
        # Prepare single sample batch
        sample_data = {
            'qCap': [query_caption],
            'qImg': query_image.unsqueeze(0) if len(query_image.shape) == 3 else query_image,
            'caps': [context_captions],
            'imgs': context_images.unsqueeze(0) if len(context_images.shape) == 4 else context_images
        }
        
        # Create dummy batch format
        batch = (sample_data['caps'], sample_data['imgs'], 
                sample_data['qCap'], sample_data['qImg'])
        
        results = self.predict_batch(batch)
        
        # Extract single result
        prediction = results['predictions'][0]
        probability = results['probabilities'][0]
        
        return {
            'prediction': prediction,
            'prediction_label': self.class_names[prediction],
            'probability': probability,
            'confidence': float(max(probability))
        }

def load_model_from_checkpoint(checkpoint_path: str, model_class, device):
    logger.info(f"Loading model from {checkpoint_path}")
    
    if checkpoint_path.endswith('.pth'):
        if 'best_model' in checkpoint_path:
            # Load only model state dict
            state_dict = torch.load(checkpoint_path, map_location=device)
            model = model_class()
            model.load_state_dict(state_dict)
        else:
            # Load full checkpoint
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model = model_class()
            model.load_state_dict(checkpoint['model_state_dict'])
    else:
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")
    
    return model

def save_predictions(results: Dict, output_path: str, format: str = 'csv'):
    predictions = results['predictions']
    class_names = results['class_names']
    
    # Convert predictions to labels
    prediction_labels = [class_names[pred] for pred in predictions]
    
    if format.lower() == 'csv':
        df = pd.DataFrame({
            'id': list(range(len(predictions))),
            'prediction': predictions,
            'label': prediction_labels
        })
        
        # Add probability columns if available
        if 'probabilities' in results:
            probs = results['probabilities']
            for i, class_name in enumerate(class_names):
                df[f'prob_{class_name}'] = [prob[i] for prob in probs]
        
        df.to_csv(output_path, index=False)
        
    elif format.lower() == 'json':
        output_data = []
        for i, pred in enumerate(predictions):
            item = {
                'id': i,
                'prediction': int(pred),
                'label': prediction_labels[i]
            }
            
            if 'probabilities' in results:
                item['probabilities'] = {
                    class_names[j]: float(results['probabilities'][i][j])
                    for j in range(len(class_names))
                }
            
            output_data.append(item)
        
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
    
    logger.info(f"Predictions saved to {output_path}")

def save_metrics(metrics: Dict, output_path: str):
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {output_path}")

def parse_args():
    parser = argparse.ArgumentParser(description='Run inference with multimodal rumor detection model')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--data_root', type=str, default='./queries_dataset_merge',
                       help='Path to dataset root directory')
    parser.add_argument('--split', type=str, default='test', 
                       choices=['train', 'val', 'test'],
                       help='Dataset split to run inference on')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size')
    parser.add_argument('--output', type=str, default='predictions.csv',
                       help='Output file path')
    parser.add_argument('--format', type=str, default='csv',
                       choices=['csv', 'json'], help='Output format')
    parser.add_argument('--metrics_output', type=str, default='metrics.json',
                       help='Metrics output file path')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'cuda'], help='Device to use')
    parser.add_argument('--save_probabilities', action='store_true',
                       help='Save prediction probabilities')
    parser.add_argument('--confidence_threshold', type=float, default=0.5,
                       help='Confidence threshold for predictions')
    
    return parser.parse_args()

def setup_device(device_arg):
    if device_arg == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_arg)
    
    logger.info(f"Using device: {device}")
    return device

def analyze_predictions(results: Dict, confidence_threshold: float = 0.5):
    predictions = results['predictions']
    probabilities = results['probabilities']
    class_names = results['class_names']
    
    # Analyze confidence distribution
    confidences = [max(prob) for prob in probabilities]
    high_confidence = sum(1 for conf in confidences if conf >= confidence_threshold)
    
    # Class distribution
    class_counts = {}
    for pred in predictions:
        class_name = class_names[pred]
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    analysis = {
        'total_samples': len(predictions),
        'high_confidence_samples': high_confidence,
        'high_confidence_ratio': high_confidence / len(predictions),
        'average_confidence': sum(confidences) / len(confidences),
        'class_distribution': class_counts,
        'confidence_stats': {
            'min': min(confidences),
            'max': max(confidences),
            'std': float(torch.tensor(confidences).std())
        }
    }
    
    return analysis

def main():
    args = parse_args()
    
    # Setup device
    device = setup_device(args.device)
    
    # Load configuration
    config = get_config()
    
    # Validate dataset
    validator = DataValidator()
    validation_results = validator.validate_dataset_structure(args.data_root)
    
    if not all(validation_results.values()):
        logger.warning("Some dataset files are missing")
    
    logger.info("Inference script setup completed")
    logger.info("Note: This is a template script for the actual inference implementation")
    
    # Note: In a real implementation, you would:
    # 1. Load the actual model from the checkpoint
    # 2. Create the test dataset and dataloader
    # 3. Run inference
    # 4. Save results and metrics

if __name__ == "__main__":
    main() 