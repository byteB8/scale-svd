"""
SVD Image Compression Package

A modular implementation of image compression using Singular Value Decomposition (SVD)
with dynamic k optimization based on PSNR targets.

Modules:
    - image_loader: Image loading and preprocessing utilities
    - svd_compression: Core SVD compression algorithms
    - metrics: Error metrics calculation (MSE, PSNR)
    - optimization: K value optimization algorithms
    - visualization: Plotting and visualization utilities
"""

from src.image_loader import (
    load_grayscale_image,
    validate_image,
    normalize_image,
    resize_image,
    preprocess_image
)

from src.svd_compression import (
    perform_svd_decomposition,
    reconstruct_image,
    calculate_compression_ratio,
    compress_with_k_values,
    SVDCompressionResult
)

from src.metrics import (
    calculate_mse,
    calculate_psnr,
    calculate_ssim,
    evaluate_reconstruction_quality
)

from src.optimization import (
    find_optimal_k_binary_search,
    find_optimal_k_progressive,
    energy_ratio_method,
    OptimizationResult
)

from src.visualization import (
    plot_side_by_side_comparison,
    plot_compression_metrics,
    plot_singular_values,
    create_compression_report,
    save_comparison_plot
)

__version__ = "1.0.0"
__author__ = "SVD Compression Team"

__all__ = [
    # Image loading
    'load_grayscale_image',
    'validate_image',
    'normalize_image',
    'resize_image',
    'preprocess_image',

    # SVD compression
    'perform_svd_decomposition',
    'reconstruct_image',
    'calculate_compression_ratio',
    'compress_with_k_values',
    'SVDCompressionResult',

    # Metrics
    'calculate_mse',
    'calculate_psnr',
    'calculate_ssim',
    'evaluate_reconstruction_quality',

    # Optimization
    'find_optimal_k_binary_search',
    'find_optimal_k_progressive',
    'energy_ratio_method',
    'OptimizationResult',

    # Visualization
    'plot_side_by_side_comparison',
    'plot_compression_metrics',
    'plot_singular_values',
    'create_compression_report',
    'save_comparison_plot'
]
