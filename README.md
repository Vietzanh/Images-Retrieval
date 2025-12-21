# Image Retrieval System using Deep Learning

A comprehensive image retrieval system built with PyTorch that fine-tunes ResNet50 on CIFAR-10 dataset and performs efficient similarity search using FAISS. The system extracts deep feature embeddings and retrieves similar images with state-of-the-art performance metrics.

## 🎯 Project Overview

This project implements a complete image retrieval pipeline that:
- Fine-tunes a pre-trained ResNet50 model on CIFAR-10 dataset
- Extracts high-dimensional feature embeddings from images
- Builds an efficient FAISS index for fast similarity search
- Evaluates retrieval performance using comprehensive metrics

## ✨ Features

- **Deep Learning Fine-tuning**: Fine-tuned ResNet50 model with selective layer unfreezing
- **Efficient Similarity Search**: FAISS (Facebook AI Similarity Search) for fast nearest neighbor search
- **Comprehensive Evaluation**: Multiple retrieval metrics including Top-K Accuracy, MRR, MAP, Precision@K, Recall@K, and per-class accuracy
- **Modular Design**: Separate notebooks for training, evaluation, and inference
- **GPU Support**: Automatic GPU/CPU device detection for optimal performance

## 🛠️ Technologies Used

- **PyTorch** - Deep learning framework
- **Torchvision** - Pre-trained models (ResNet50) and data transforms
- **FAISS** - Efficient similarity search and clustering of dense vectors
- **NumPy** - Numerical computations
- **Matplotlib** - Data visualization
- **PIL/Pillow** - Image processing
- **CIFAR-10 Dataset** - 60,000 32x32 color images in 10 classes

## 📁 Project Structure

```
Images retrieval/
│
├── image_retrieval_finetune.ipynb    # Fine-tuning pipeline
├── image_retrieval_evaluate.ipynb    # Comprehensive metrics evaluation
├── image_retrieval_interface.ipynb   # Interactive retrieval interface
├── requirements.txt                   # Python dependencies
├── README.md                         # This file
│
└── Model/content
    └── Model/
        ├── feature_extractor_finetuned.pth          # Fine-tuned PyTorch model
        ├── train_embeddings_finetuned.npy           # Training set embeddings
        ├── train_labels_list_finetuned.npy          # Training labels
        └── faiss_index_finetuned.index              # FAISS similarity index
```

## 📋 Notebooks Description

### 1. `image_retrieval_finetune.ipynb`
Complete fine-tuning pipeline:
- Data loading and preprocessing (resize to 224x224 for ResNet50)
- Model architecture setup (ResNet50 with frozen/unfrozen layers)
- Training loop with early stopping and learning rate scheduling
- Feature extraction from fine-tuned model
- FAISS index creation
- Model and embeddings saving

### 2. `image_retrieval_evaluate.ipynb`
Comprehensive evaluation metrics:
- Top-K Accuracy (K=1, 5, 10)
- Mean Reciprocal Rank (MRR)
- Mean Average Precision (MAP@10)
- Precision@K and Recall@K
- Per-class Top-10 accuracy breakdown

### 3. `image_retrieval_interface.ipynb`
Interactive retrieval interface:
- Load pre-trained models and FAISS index
- Query image similarity search
- Visualize retrieved similar images

## 🚀 Installation

### Prerequisites
- Python 3.7+
- pip package manager

### Setup Instructions

1. **Clone or navigate to the project directory**

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv
```

3. **Activate the virtual environment**:
   - **Windows (PowerShell):**
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **Windows (Command Prompt):**
     ```cmd
     .\venv\Scripts\activate.bat
     ```
   - **Linux/Mac:**
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**:
```bash
pip install -r requirements.txt
```

This will install:
- `torch>=2.0.0` - PyTorch framework
- `torchvision>=0.15.0` - Pre-trained models and transforms
- `numpy>=1.21.0` - Numerical operations
- `matplotlib>=3.5.0` - Visualization
- `faiss-cpu>=1.7.4` - Similarity search (use `faiss-gpu` for GPU support)
- `Pillow>=9.0.0` - Image processing
- `scikit-learn>=1.0.0` - Additional utilities
- `joblib>=1.0.0` - Model serialization

## 📊 Usage

### 1. Fine-tune the Model

Open and run `image_retrieval_finetune.ipynb`:
- Executes the complete training pipeline
- Saves fine-tuned model and embeddings to `Model_finetune/Model/`
- Creates FAISS index for fast retrieval

**Note**: Training may take 10-30 minutes depending on hardware (GPU recommended).

### 2. Evaluate Performance

Open and run `image_retrieval_evaluate.ipynb`:
- Loads pre-trained models from `Model/content/Model/`
- Computes comprehensive retrieval metrics
- Displays performance breakdown by class

### 3. Interactive Retrieval

Open and run `image_retrieval_interface.ipynb`:
- Load pre-trained model and FAISS index
- Use `test_sample(index)` to retrieve similar images for a test image
- Visualize top-K most similar images from the training set

## 📈 Results

The fine-tuned model achieves the following performance on CIFAR-10 test set:

### Overall Metrics
- **Top-1 Accuracy**: 85.16%
- **Top-5 Accuracy**: 90.86%
- **Top-10 Accuracy**: 92.86%
- **Mean Reciprocal Rank (MRR)**: 0.8765
- **Mean Average Precision@10 (MAP@10)**: 0.8624

### Precision & Recall
- **Precision@1**: 85.16%
- **Precision@5**: 84.13%
- **Precision@10**: 83.94%

### Per-Class Top-10 Accuracy
| Class | Accuracy |
|-------|----------|
| Airplane | 94.60% |
| Automobile | 97.00% |
| Bird | 88.50% |
| Cat | 86.10% |
| Deer | 92.40% |
| Dog | 89.20% |
| Frog | 95.60% |
| Horse | 94.10% |
| Ship | 95.90% |
| Truck | 95.20% |

## 🔑 Key Technical Highlights

1. **Transfer Learning**: Utilized ImageNet pre-trained ResNet50 weights for better feature representation
2. **Selective Fine-tuning**: Unfroze only the final layers (layer4) to adapt to CIFAR-10 while preserving learned features
3. **Efficient Search**: FAISS IndexFlatIP (Inner Product) with L2 normalization for cosine similarity search on 50,000+ embeddings
4. **Robust Evaluation**: Comprehensive metrics covering ranking quality, precision, recall, and per-class performance
5. **Production-Ready**: Modular code structure with separate training, evaluation, and inference pipelines

## 🔧 Model Architecture

- **Base Model**: ResNet50 (pre-trained on ImageNet)
- **Input Size**: 224×224×3 (resized from CIFAR-10's 32×32×3)
- **Feature Dimension**: 2048 (from ResNet50's final convolutional layer)
- **Fine-tuning Strategy**: Freeze layers 1-3, unfreeze layer 4 and classification head
- **Optimizer**: Adam with learning rate 0.0001
- **Learning Rate Schedule**: ReduceLROnPlateau (factor=0.5, patience=2)
- **Loss Function**: CrossEntropyLoss

## 📝 Notes

- The model is saved in PyTorch format (`.pth` files)
- FAISS index uses cosine similarity (L2-normalized inner product)
- All embeddings are L2-normalized for consistent similarity computation
- GPU acceleration is automatically utilized if available

---

**Author**: [Tran Viet Anh]  
**Date**: 2025
**Framework**: PyTorch  
**Dataset**: CIFAR-10

