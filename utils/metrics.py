import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
from typing import List, Dict, Tuple, Optional, Union
import warnings

class MetricsCalculator:
    def __init__(self, num_classes: int = 3, class_names: Optional[List[str]] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self.reset()
        
    def reset(self):
        self.predictions = []
        self.targets = []
        self.scores = []
        
    def update(self, predictions: Union[torch.Tensor, np.ndarray], 
               targets: Union[torch.Tensor, np.ndarray],
               scores: Optional[Union[torch.Tensor, np.ndarray]] = None):
        
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        if scores is not None and isinstance(scores, torch.Tensor):
            scores = scores.cpu().numpy()
            
        self.predictions.extend(predictions.flatten())
        self.targets.extend(targets.flatten())
        
        if scores is not None:
            if scores.ndim == 1:
                self.scores.extend(scores)
            else:
                self.scores.extend(scores.tolist())
    
    def compute_accuracy(self) -> float:
        if not self.predictions:
            return 0.0
        return accuracy_score(self.targets, self.predictions)
    
    def compute_precision_recall_f1(self, average: str = 'weighted') -> Tuple[float, float, float]:
        if not self.predictions:
            return 0.0, 0.0, 0.0
            
        precision, recall, f1, _ = precision_recall_fscore_support(
            self.targets, self.predictions, average=average, zero_division=0
        )
        return precision, recall, f1
    
    def compute_class_wise_metrics(self) -> Dict[str, Dict[str, float]]:
        if not self.predictions:
            return {}
            
        precision, recall, f1, support = precision_recall_fscore_support(
            self.targets, self.predictions, average=None, zero_division=0
        )
        
        metrics = {}
        for i, class_name in enumerate(self.class_names):
            if i < len(precision):
                metrics[class_name] = {
                    'precision': precision[i],
                    'recall': recall[i],
                    'f1': f1[i],
                    'support': support[i]
                }
        
        return metrics
    
    def compute_confusion_matrix(self) -> np.ndarray:
        if not self.predictions:
            return np.zeros((self.num_classes, self.num_classes))
        return confusion_matrix(self.targets, self.predictions)
    
    def compute_auc_scores(self) -> Dict[str, float]:
        if not self.scores or len(self.scores) != len(self.targets):
            return {}
            
        scores_array = np.array(self.scores)
        targets_array = np.array(self.targets)
        
        if scores_array.ndim == 1:
            if self.num_classes == 2:
                try:
                    auc = roc_auc_score(targets_array, scores_array)
                    return {'binary_auc': auc}
                except:
                    return {}
            else:
                return {}
        
        try:
            # Multi-class AUC
            auc_ovr = roc_auc_score(targets_array, scores_array, 
                                   multi_class='ovr', average='weighted')
            auc_ovo = roc_auc_score(targets_array, scores_array, 
                                   multi_class='ovo', average='weighted')
            
            return {
                'auc_ovr': auc_ovr,
                'auc_ovo': auc_ovo
            }
        except:
            return {}
    
    def compute_all_metrics(self) -> Dict[str, Union[float, Dict]]:
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = self.compute_accuracy()
        
        # Precision, Recall, F1
        precision, recall, f1 = self.compute_precision_recall_f1()
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f1'] = f1
        
        # Macro averages
        macro_precision, macro_recall, macro_f1 = self.compute_precision_recall_f1('macro')
        metrics['macro_precision'] = macro_precision
        metrics['macro_recall'] = macro_recall
        metrics['macro_f1'] = macro_f1
        
        # Micro averages
        micro_precision, micro_recall, micro_f1 = self.compute_precision_recall_f1('micro')
        metrics['micro_precision'] = micro_precision
        metrics['micro_recall'] = micro_recall
        metrics['micro_f1'] = micro_f1
        
        # Class-wise metrics
        metrics['class_wise'] = self.compute_class_wise_metrics()
        
        # Confusion matrix
        metrics['confusion_matrix'] = self.compute_confusion_matrix().tolist()
        
        # AUC scores
        auc_scores = self.compute_auc_scores()
        metrics.update(auc_scores)
        
        return metrics

class RumorDetectionMetrics(MetricsCalculator):
    def __init__(self):
        super().__init__(num_classes=3, class_names=['non-rumor', 'rumor', 'unverified'])
    
    def compute_rumor_specific_metrics(self) -> Dict[str, float]:
        if not self.predictions:
            return {}
            
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        
        # Binary classification: rumor (1) vs non-rumor (0, 2)
        binary_pred = (predictions == 1).astype(int)
        binary_target = (targets == 1).astype(int)
        
        # Rumor detection metrics
        rumor_accuracy = accuracy_score(binary_target, binary_pred)
        rumor_precision, rumor_recall, rumor_f1, _ = precision_recall_fscore_support(
            binary_target, binary_pred, average='binary', zero_division=0
        )
        
        # Non-rumor vs others
        non_rumor_pred = (predictions == 0).astype(int)
        non_rumor_target = (targets == 0).astype(int)
        
        non_rumor_precision, non_rumor_recall, non_rumor_f1, _ = precision_recall_fscore_support(
            non_rumor_target, non_rumor_pred, average='binary', zero_division=0
        )
        
        return {
            'rumor_detection_accuracy': rumor_accuracy,
            'rumor_precision': rumor_precision,
            'rumor_recall': rumor_recall,
            'rumor_f1': rumor_f1,
            'non_rumor_precision': non_rumor_precision,
            'non_rumor_recall': non_rumor_recall,
            'non_rumor_f1': non_rumor_f1
        }

class OnlineMetrics:
    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self.predictions = []
        self.targets = []
        
    def update(self, prediction: int, target: int):
        self.predictions.append(prediction)
        self.targets.append(target)
        
        # Keep only the latest window_size items
        if len(self.predictions) > self.window_size:
            self.predictions = self.predictions[-self.window_size:]
            self.targets = self.targets[-self.window_size:]
    
    def get_current_accuracy(self) -> float:
        if not self.predictions:
            return 0.0
        return accuracy_score(self.targets, self.predictions)
    
    def get_trend(self, step_size: int = 100) -> List[float]:
        if len(self.predictions) < step_size:
            return []
            
        trends = []
        for i in range(step_size, len(self.predictions) + 1, step_size):
            window_pred = self.predictions[i-step_size:i]
            window_target = self.targets[i-step_size:i]
            acc = accuracy_score(window_target, window_pred)
            trends.append(acc)
            
        return trends

class EnsembleMetrics:
    def __init__(self, num_models: int, num_classes: int = 3):
        self.num_models = num_models
        self.num_classes = num_classes
        self.model_predictions = [[] for _ in range(num_models)]
        self.targets = []
        
    def update(self, model_predictions: List[int], target: int):
        for i, pred in enumerate(model_predictions):
            if i < self.num_models:
                self.model_predictions[i].append(pred)
        self.targets.append(target)
    
    def compute_individual_accuracies(self) -> List[float]:
        accuracies = []
        for i in range(self.num_models):
            if self.model_predictions[i]:
                acc = accuracy_score(self.targets, self.model_predictions[i])
                accuracies.append(acc)
            else:
                accuracies.append(0.0)
        return accuracies
    
    def compute_majority_vote_accuracy(self) -> float:
        if not self.targets:
            return 0.0
            
        ensemble_predictions = []
        for j in range(len(self.targets)):
            votes = [self.model_predictions[i][j] for i in range(self.num_models) 
                    if j < len(self.model_predictions[i])]
            if votes:
                ensemble_pred = max(set(votes), key=votes.count)
                ensemble_predictions.append(ensemble_pred)
        
        if ensemble_predictions:
            return accuracy_score(self.targets[:len(ensemble_predictions)], ensemble_predictions)
        return 0.0

def compute_calibration_metrics(predictions: np.ndarray, targets: np.ndarray, 
                              scores: np.ndarray, n_bins: int = 10) -> Dict[str, float]:
    
    if len(predictions) == 0:
        return {'ece': 0.0, 'mce': 0.0, 'ace': 0.0}
    
    # Expected Calibration Error (ECE)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0
    mce = 0
    ace = 0
    
    max_scores = np.max(scores, axis=1) if scores.ndim > 1 else scores
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (max_scores > bin_lower) & (max_scores <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = (predictions[in_bin] == targets[in_bin]).mean()
            avg_confidence_in_bin = max_scores[in_bin].mean()
            
            calibration_error = abs(avg_confidence_in_bin - accuracy_in_bin)
            ece += prop_in_bin * calibration_error
            mce = max(mce, calibration_error)
            ace += calibration_error
    
    ace = ace / n_bins
    
    return {
        'ece': ece,
        'mce': mce, 
        'ace': ace
    }

def bootstrap_confidence_interval(predictions: np.ndarray, targets: np.ndarray,
                                metric_fn, n_bootstrap: int = 1000, 
                                confidence: float = 0.95) -> Tuple[float, float, float]:
    
    n_samples = len(predictions)
    bootstrap_scores = []
    
    for _ in range(n_bootstrap):
        # Sample with replacement
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        bootstrap_pred = predictions[indices]
        bootstrap_target = targets[indices]
        
        score = metric_fn(bootstrap_target, bootstrap_pred)
        bootstrap_scores.append(score)
    
    bootstrap_scores = np.array(bootstrap_scores)
    
    # Compute confidence interval
    alpha = 1 - confidence
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100
    
    ci_lower = np.percentile(bootstrap_scores, lower_percentile)
    ci_upper = np.percentile(bootstrap_scores, upper_percentile)
    mean_score = np.mean(bootstrap_scores)
    
    return mean_score, ci_lower, ci_upper 