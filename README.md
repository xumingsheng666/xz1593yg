

## 🛠️ Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Optional: Install Flash Attention for enhanced performance
pip install flash-attn --no-build-isolation
```

## 📁 Project Structure

```
├── main.py                    # Main training and inference pipeline
├── config.py                  # Configuration management
├── requirements.txt           # Project dependencies
├── models/
│   ├── attention.py          # Advanced attention mechanisms
│   ├── experts.py            # Mixture of Experts implementations
│   └── encoders.py           # Text and vision encoders
├── utils/
│   ├── data_preprocessing.py # Data processing utilities
│   └── metrics.py            # Evaluation metrics
├── data/
│   └── dataloader.py         # Advanced data loading strategies
├── scripts/
│   ├── train.py              # Training script
│   └── inference.py          # Inference script
└── queries_dataset_merge/    # Dataset directory
```

## 🎯 Usage

### Quick Start

```bash
# Run complete pipeline
python main.py
```

### Advanced Training

```bash
# Custom training configuration
python scripts/train.py \
    --data_root ./queries_dataset_merge \
    --batch_size 2 \
    --epochs 5 \
    --lr 1e-4 \
    --device cuda
```

### Inference

```bash
# Run inference on test set
python scripts/inference.py \
    --checkpoint best_model/model_best.pth \
    --split test \
    --output predictions.csv \
    --save_probabilities
```

### Data Format

```json
{
  "item_id": {
    "caption": "Query caption text",
    "image_path": "path/to/query/image.jpg",
    "direct_path": "path/to/direct/search/results",
    "inv_path": "path/to/inverse/search/results",
    "label": 0  // 0: non-rumor, 1: rumor, 2: unverified
  }
}
```