# Transformer-Based Sentiment Analysis: Comparing Encoder-Decoder Architectures and Training Paradigms

A comprehensive evaluation of modern transformer models for binary sentiment classification, comparing prompting vs fine-tuning strategies across generative (decoder-only) and bidirectional (encoder-only) architectures.

## Project Overview

This project systematically compares different transformer architectures and training approaches on the Rotten Tomatoes movie review dataset for binary sentiment classification.

**Research Questions:**
- How does prompting compare to fine-tuning for classification tasks?
- Do decoder-only models (GPT-style) or encoder-only models (BERT-style) perform better after fine-tuning?
- What's the impact of instruction-tuning and model distillation on performance?

## Dataset

**Rotten Tomatoes Movie Reviews**
- Binary sentiment classification (positive/negative)
- 8,530 training samples
- 1,066 validation samples  
- 1,066 test samples
- Perfectly balanced classes (50/50 split)
- Average review length: 21 words

## Models Evaluated

### Generative Models (Decoder-Only)
1. **SmolLM-135M-Instruct** - Recent instruction-tuned model (2024, 135M parameters)
2. **GPT-2** - Base autoregressive model (2019, 124M parameters)

### Bidirectional Models (Encoder-Only)
1. **BERT-base-cased** - Standard encoder model (2018, 110M parameters)
2. **DistilBERT-base-uncased** - Distilled BERT variant (2019, 66M parameters, 40% smaller)

## Methodology

### Approaches Tested

**1. Prompting (Generative Models Only)**
- Zero-shot: Instruction prompt only
- Few-shot: Prompt + 6 training examples (3 positive, 3 negative)
- Evaluated on validation subset (200 samples) and full test set

**2. Fine-Tuning (All Models)**
- Full parameter updates on training data
- Hyperparameter optimization (learning rate, batch size, epochs)
- 8 configurations tested per model
- Early stopping based on validation loss

### Training Configuration
- Hardware: Tesla T4 GPU (15GB VRAM)
- Framework: HuggingFace Transformers
- Optimization: AdamW with weight decay
- Max sequence length: 128 tokens
- Mixed precision (FP16) training

## Results

### Test Set Performance

| Model | Architecture | Approach | Accuracy | Precision | Recall | F1 |
|-------|-------------|----------|----------|-----------|--------|-----|
| SmolLM | Decoder | Prompting (3-shot) | 56.10% | 53.31% | 98.12% | 69.09% |
| GPT-2 | Decoder | Prompting (3-shot) | 50.00% | - | - | 66.67% |
| **SmolLM** | **Decoder** | **Fine-tuning** | **87.05%** | **88.20%** | **85.55%** | **86.86%** |
| GPT-2 | Decoder | Fine-tuning | 86.96% | 89.72% | 83.49% | 86.49% |
| BERT | Encoder | Fine-tuning | 84.71% | 85.71% | 83.30% | 84.49% |
| DistilBERT | Encoder | Fine-tuning | 83.02% | 80.56% | 87.05% | 83.68% |

### Hyperparameter Optimization Results

**Best Configurations:**
- SmolLM: LR=5e-5, Batch=16, Epochs=3 (Val Loss: 0.7744)
- GPT-2: LR=5e-5, Batch=8, Epochs=3 (Val Loss: 0.7650)
- BERT: LR=2e-5, Batch=32, Epochs=3 (Val Loss: 0.3302)
- DistilBERT: LR=3e-5, Batch=16, Epochs=3 (Val Loss: 0.3424)

## Key Findings

### 1. Fine-Tuning Dramatically Outperforms Prompting
- Fine-tuning achieved 87% accuracy vs 50-56% for prompting
- **+31-37% absolute improvement** over few-shot prompting
- Prompting barely exceeded random baseline (50%)

### 2. Prompting Failed to Generalize
- Validation performance: 99-100% accuracy (200 samples)
- Test performance: 50-56% accuracy (1,066 samples)
- **Catastrophic overfitting** - few-shot examples didn't help on new data

### 3. Decoder Models Matched Encoder Models
- Generative models: 86.96-87.05% accuracy
- Bidirectional models: 83.02-84.71% accuracy
- **Decoders slightly outperformed despite encoders being designed for classification**
- Challenges conventional wisdom about architecture selection

### 4. Instruction Tuning Only Helps Prompting
- SmolLM (instruction-tuned) vs GPT-2 (base):
  - Prompting: 56% vs 50% (SmolLM better)
  - Fine-tuning: 87.05% vs 86.96% (essentially equal)
- **Instruction tuning benefits vanish after fine-tuning**

### 5. Model Distillation Trades Speed for Accuracy
- DistilBERT trained **40% faster** than BERT
- Performance drop: **1.7% accuracy** (84.71% → 83.02%)
- Favorable trade-off for production scenarios

### 6. All Models Overfit Early
- Best validation performance at epoch 1-2
- Validation loss increased after epoch 2 despite decreasing training loss
- **Early stopping critical** for optimal performance

### 7. Results Match Expected Performance
- Our models: 83-87% accuracy
- Expected range: 85-88%
- State-of-the-art: 88-90%
- **Within 1-5% of SOTA** with standard hyperparameter search

## Comparison to Baselines

| Benchmark | Accuracy | Gap to Our Best |
|-----------|----------|-----------------|
| Random Baseline | 50% | +37% |
| Classical ML (SVM) | 75-80% | +7-12% |
| **Our Models** | **83-87%** | **-** |
| Expected Transformers | 85-88% | -1% to +2% |
| State-of-the-Art | 88-90% | -1% to -3% |

## Technical Insights

### Why Decoder Models Performed Well
- Causal language modeling provides strong regularization
- Text generation format (`"Review: X\nSentiment: Y"`) effective for classification
- Instruction tuning helps prompt engineering but not parameter fine-tuning

### Why Prompting Failed
- Small validation subset (200 samples) not representative
- Few-shot examples memorized rather than generalized
- Lack of gradient updates limits adaptation to task

### Optimization Patterns
- Larger batch sizes (16-32) improved encoder models
- Smaller batch sizes (8-16) better for decoder models
- Learning rates: 2e-5 to 5e-5 optimal across all models
- 3 epochs sufficient; more epochs caused overfitting

## Limitations

1. **Single dataset** - results may not generalize to other text classification tasks
2. **Limited prompt engineering** - only tested 3 prompt templates
3. **No ensemble methods** - could further improve performance
4. **Validation subset for prompting** - only 200 samples may have caused overfitting

## Future Work

- Test on additional sentiment datasets (IMDB, SST-2)
- Explore larger models (BERT-large, GPT-3.5)
- Implement ensemble methods
- Try advanced prompting techniques (chain-of-thought, self-consistency)
- Optimize for inference speed vs accuracy trade-offs

## Requirements
```bash
pip install transformers datasets torch scikit-learn accelerate evaluate
```

**Python:** 3.8+  
**CUDA:** 11.0+ (for GPU training)

## Repository Structure
```
.
├── notebook.ipynb          # Main Jupyter notebook with all experiments
├── README.md              # This file
└── results/               # Saved model checkpoints and metrics (not tracked)
```

## Usage

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Open notebook in Jupyter/Kaggle
4. Run cells sequentially

All experiments are documented in the notebook with execution results preserved.

## Citation

Dataset:
```
@inproceedings{pang-lee-2005-seeing,
    title = "Seeing Stars: Exploiting Class Relationships for Sentiment Categorization with Respect to Rating Scales",
    author = "Pang, Bo and Lee, Lillian",
    booktitle = "Proceedings of ACL",
    year = "2005"
}
```

## Author

Deep Learning in Human Language Technology Course Project  
University of Turku  
January 2026

## License

MIT License - Academic use only
