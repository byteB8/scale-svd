# SVD Image Compression 🖼️

A Python implementation of image compression using **Singular Value Decomposition (SVD)** with intelligent optimization algorithms and quality metrics.

## 🎯 Overview

This project demonstrates advanced image compression techniques using SVD, a powerful linear algebra method that decomposes images into their fundamental components. The system automatically finds the optimal compression level while maintaining desired image quality.

## 🚀 Key Features

- **SVD-based Compression**: Core compression using Singular Value Decomposition
- **Intelligent Optimization**: Automatic k-value optimization for target PSNR
- **Quality Metrics**: Comprehensive evaluation (MSE, PSNR, SSIM)
- **Visualization Tools**: Rich plotting and comparison utilities
- **Modular Architecture**: Clean, extensible codebase
- **Performance Analysis**: Compression ratios and timing metrics

## 🏗️ Architecture

```
src/
├── image_loader.py      # Image loading and preprocessing
├── svd_compression.py   # Core SVD algorithms
├── metrics.py           # Quality evaluation metrics
├── optimization.py      # K-value optimization algorithms
└── visualization.py     # Plotting and visualization tools
```

## 🔬 How SVD Compression Works

### **Mathematical Foundation**
SVD decomposes an image matrix **A** into:
```
A = U × Σ × V^T
```

Where:
- **U**: Left singular vectors (orthogonal)
- **Σ**: Diagonal matrix of singular values
- **V^T**: Right singular vectors transposed (orthogonal)

### **Compression Process**
1. **Decomposition**: Break image into U, Σ, V^T components
2. **Truncation**: Keep only first k singular values/components
3. **Reconstruction**: Rebuild image using reduced components
4. **Result**: Compressed image with controlled quality loss

### **Compression Ratio**
```
Compression Ratio = Original Size / Compressed Size
Compressed Size = k × (height + width + 1)
```

## 📊 Quality Metrics

### **PSNR (Peak Signal-to-Noise Ratio)**
- **Range**: 0 to ∞ dB (higher is better)
- **Target**: 30+ dB for good quality
- **Formula**: `PSNR = 20 × log₁₀(MAX_PIXEL_VALUE / √MSE)`


## 🎛️ Optimization Algorithms

### **1. Binary Search Optimization**
- **Method**: Efficiently narrows down optimal k value
- **Use Case**: When target PSNR is known
- **Performance**: O(log n) complexity

### **2. Progressive Search**
- **Method**: Incrementally increases k until quality target met
- **Use Case**: When quality requirements are flexible
- **Performance**: Linear complexity

### **3. Energy Ratio Method**
- **Method**: Based on cumulative energy of singular values
- **Use Case**: Quick approximation for k selection
- **Performance**: Constant time

## 🛠️ Installation & Setup

### **Requirements**
```bash
pip install numpy matplotlib
```

### **Quick Start**
```bash
# Clone repository
git clone <repository-url>
cd svdImgComp

# Run compression
python main.py
```

## 📖 Usage Examples

### **Basic SVD Compression**
```python
from src import *

# Load and preprocess image
image = load_grayscale_image("data/dog.jpg")
image = normalize_image(image)

# Perform SVD decomposition
U, s, Vt = perform_svd_decomposition(image)

# Reconstruct with k components
compressed = reconstruct_image(U, s, Vt, k=50)
```

### **Optimized Compression**
```python
# Find optimal k for target PSNR
result = find_optimal_k_binary_search(
    U, s, Vt, image, target_psnr=30.0
)

# Compress with multiple k values
results = compress_with_k_values(image, [1, 5, 10, 20, result.optimal_k])
```

### **Quality Evaluation**
```python
# Calculate quality metrics
mse = calculate_mse(original, compressed)
psnr = calculate_psnr(original, compressed)
ssim = calculate_ssim(original, compressed)

# Comprehensive evaluation
quality = evaluate_reconstruction_quality(original, compressed)
```

## 🔧 Configuration Options

### **Image Processing**
- **Normalization**: Automatic pixel value scaling
- **Resizing**: Optional image dimension adjustment
- **Validation**: Input image integrity checks

### **Compression Parameters**
- **k Range**: 1 to min(height, width)
- **Quality Targets**: Configurable PSNR thresholds
- **Optimization**: Multiple search algorithms


## 📊 Performance Characteristics

### **Compression Efficiency**
- **High k**: Better quality, lower compression
- **Low k**: Lower quality, higher compression
- **Optimal k**: Balance of quality and compression

### **Computational Complexity**
- **SVD Decomposition**: O(mn²) for m×n image
- **Reconstruction**: O(mnk) for k components
- **Optimization**: O(log n) to O(n) depending on method

### **Memory Usage**
- **Storage**: k × (height + width + 1) elements
- **Processing**: Efficient in-place operations
- **Scaling**: Linear with image dimensions

## Results

The project includes sample outputs demonstrating:
- **Original vs. Compressed**: Visual quality comparison
- **Quality Metrics**: PSNR, MSE, SSIM analysis
- **Compression Ratios**: Storage efficiency metrics
- **Singular Values**: Mathematical foundation visualization


## 🔍 Technical Details

### **Dependencies**
- **NumPy**: Numerical computations and SVD
- **Matplotlib**: Visualization and plotting

### **Data Structures**
- **SVDCompressionResult**: Comprehensive result container
- **OptimizationResult**: Optimization metadata
- **QualityMetrics**: Multi-metric evaluation results

### **Error Handling**
- **Input Validation**: Image format and dimension checks
- **Numerical Stability**: SVD convergence verification
- **Resource Management**: Memory and file I/O safety

## 📚 Mathematical Background

### **SVD Properties**
- **Uniqueness**: Unique decomposition for non-singular matrices
- **Orthogonality**: U and V matrices are orthogonal
- **Singular Values**: Non-negative, descending order
- **Energy Conservation**: Sum of squared singular values = image energy

### **Compression Theory**
- **Low-Rank Approximation**: Best k-rank approximation in Frobenius norm
- **Eckart-Young Theorem**: Optimal low-rank matrix approximation
- **Energy Concentration**: Most image information in top singular values

