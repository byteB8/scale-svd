"""
Error metrics and quality assessment functions for image compression.

This module provides various metrics to evaluate the quality of compressed
and reconstructed images, including MSE, PSNR, and SSIM.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import warnings
from scipy import ndimage
from dataclasses import dataclass


@dataclass
class QualityMetrics:
    """
    Container for comprehensive image quality metrics.

    Attributes:
        mse: Mean Squared Error
        psnr: Peak Signal-to-Noise Ratio (dB)
        ssim: Structural Similarity Index
        mae: Mean Absolute Error
        rmse: Root Mean Squared Error
        snr: Signal-to-Noise Ratio (dB)
    """
    mse: float
    psnr: float
    ssim: float
    mae: float
    rmse: float
    snr: float


def calculate_mse(original: np.ndarray, compressed: np.ndarray) -> float:
    """
    Calculate Mean Squared Error between original and compressed images.

    Args:
        original (np.ndarray): Original image
        compressed (np.ndarray): Compressed/reconstructed image

    Returns:
        float: Mean Squared Error

    Raises:
        ValueError: If images have different shapes or invalid values
    """
    if original.shape != compressed.shape:
        raise ValueError(
            f"Image shapes must match. Got {original.shape} and {compressed.shape}")

    if original.size == 0:
        raise ValueError("Images cannot be empty")

    # Calculate MSE
    mse = np.mean((original - compressed) ** 2)

    return float(mse)


def calculate_psnr(original: np.ndarray, compressed: np.ndarray,
                   max_pixel_value: Optional[float] = None) -> float:
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR) between images.

    PSNR = 20 * log10(MAX_PIXEL_VALUE / sqrt(MSE))

    Args:
        original (np.ndarray): Original image
        compressed (np.ndarray): Compressed/reconstructed image  
        max_pixel_value (float, optional): Maximum possible pixel value.
                                         If None, uses max of original image.

    Returns:
        float: PSNR in decibels (dB)

    Raises:
        ValueError: If MSE is zero (identical images) or images have different shapes
    """
    mse = calculate_mse(original, compressed)

    # Handle identical images (MSE = 0)
    if mse == 0:
        return float('inf')  # Perfect reconstruction

    # Determine maximum pixel value
    if max_pixel_value is None:
        max_pixel_value = max(original.max(), compressed.max())

    if max_pixel_value <= 0:
        raise ValueError("Maximum pixel value must be positive")

    # Calculate PSNR
    psnr = 20 * np.log10(max_pixel_value / np.sqrt(mse))

    return float(psnr)


def calculate_mae(original: np.ndarray, compressed: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error between images.

    Args:
        original (np.ndarray): Original image
        compressed (np.ndarray): Compressed/reconstructed image

    Returns:
        float: Mean Absolute Error
    """
    if original.shape != compressed.shape:
        raise ValueError(
            f"Image shapes must match. Got {original.shape} and {compressed.shape}")

    mae = np.mean(np.abs(original - compressed))
    return float(mae)


def calculate_rmse(original: np.ndarray, compressed: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Error between images.

    Args:
        original (np.ndarray): Original image
        compressed (np.ndarray): Compressed/reconstructed image

    Returns:
        float: Root Mean Squared Error
    """
    mse = calculate_mse(original, compressed)
    rmse = np.sqrt(mse)
    return float(rmse)


def calculate_snr(original: np.ndarray, compressed: np.ndarray) -> float:
    """
    Calculate Signal-to-Noise Ratio (SNR) between images.

    SNR = 10 * log10(signal_power / noise_power)

    Args:
        original (np.ndarray): Original image (signal)
        compressed (np.ndarray): Compressed/reconstructed image

    Returns:
        float: SNR in decibels (dB)
    """
    if original.shape != compressed.shape:
        raise ValueError(
            f"Image shapes must match. Got {original.shape} and {compressed.shape}")

    # Calculate signal power (variance of original image)
    signal_power = np.var(original)

    # Calculate noise power (variance of difference)
    noise = original - compressed
    noise_power = np.var(noise)

    # Handle case where noise is zero (perfect reconstruction)
    if noise_power == 0:
        return float('inf')

    # Handle case where signal power is zero (constant image)
    if signal_power == 0:
        return float('-inf')

    # Calculate SNR
    snr = 10 * np.log10(signal_power / noise_power)
    return float(snr)


def calculate_ssim(original: np.ndarray, compressed: np.ndarray,
                   window_size: int = 11, sigma: float = 1.5,
                   data_range: Optional[float] = None) -> float:
    """
    Calculate Structural Similarity Index (SSIM) between images.

    SSIM considers luminance, contrast, and structure similarities.

    Args:
        original (np.ndarray): Original image
        compressed (np.ndarray): Compressed/reconstructed image
        window_size (int): Size of sliding window (must be odd)
        sigma (float): Standard deviation of Gaussian window
        data_range (float, optional): Data range of images

    Returns:
        float: SSIM value between -1 and 1 (1 = identical)
    """
    if original.shape != compressed.shape:
        raise ValueError(
            f"Image shapes must match. Got {original.shape} and {compressed.shape}")

    if window_size % 2 == 0:
        raise ValueError("Window size must be odd")

    # Determine data range
    if data_range is None:
        data_range = max(original.max() - original.min(),
                         compressed.max() - compressed.min())

    if data_range == 0:
        return 1.0  # Identical constant images

    # SSIM constants
    k1, k2 = 0.01, 0.03
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    # Create Gaussian window
    window = _gaussian_window(window_size, sigma)

    # Calculate local means
    mu1 = ndimage.convolve(original.astype(np.float64), window, mode='reflect')
    mu2 = ndimage.convolve(compressed.astype(
        np.float64), window, mode='reflect')

    # Calculate local variances and covariance
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = ndimage.convolve(original.astype(
        np.float64) ** 2, window, mode='reflect') - mu1_sq
    sigma2_sq = ndimage.convolve(compressed.astype(
        np.float64) ** 2, window, mode='reflect') - mu2_sq
    sigma12 = ndimage.convolve(original.astype(np.float64) * compressed.astype(np.float64),
                               window, mode='reflect') - mu1_mu2

    # Calculate SSIM
    numerator = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)

    ssim_map = numerator / denominator
    ssim_value = np.mean(ssim_map)

    return float(ssim_value)


def _gaussian_window(size: int, sigma: float) -> np.ndarray:
    """
    Create a 2D Gaussian window for SSIM calculation.

    Args:
        size (int): Window size (must be odd)
        sigma (float): Standard deviation

    Returns:
        np.ndarray: Normalized 2D Gaussian window
    """
    coords = np.arange(size, dtype=np.float64)
    coords -= (size - 1) / 2.0

    g = np.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()

    # Create 2D window
    window = np.outer(g, g)
    window = window / window.sum()

    return window


def evaluate_reconstruction_quality(original: np.ndarray, compressed: np.ndarray,
                                    max_pixel_value: Optional[float] = None) -> QualityMetrics:
    """
    Comprehensive quality evaluation of image reconstruction.

    Args:
        original (np.ndarray): Original image
        compressed (np.ndarray): Compressed/reconstructed image
        max_pixel_value (float, optional): Maximum pixel value for PSNR calculation

    Returns:
        QualityMetrics: Object containing all quality metrics
    """
    # Calculate all metrics
    mse = calculate_mse(original, compressed)
    psnr = calculate_psnr(original, compressed, max_pixel_value)
    ssim = calculate_ssim(original, compressed)
    mae = calculate_mae(original, compressed)
    rmse = calculate_rmse(original, compressed)
    snr = calculate_snr(original, compressed)

    return QualityMetrics(
        mse=mse,
        psnr=psnr,
        ssim=ssim,
        mae=mae,
        rmse=rmse,
        snr=snr
    )


def is_acceptable_quality(metrics: QualityMetrics, min_psnr: float = 30.0,
                          min_ssim: float = 0.8) -> bool:
    """
    Check if reconstruction quality meets acceptance criteria.

    Args:
        metrics (QualityMetrics): Quality metrics object
        min_psnr (float): Minimum acceptable PSNR (dB)
        min_ssim (float): Minimum acceptable SSIM

    Returns:
        bool: True if quality is acceptable
    """
    return metrics.psnr >= min_psnr and metrics.ssim >= min_ssim


def compare_multiple_reconstructions(original: np.ndarray,
                                     reconstructions: Dict[str, np.ndarray]) -> Dict[str, QualityMetrics]:
    """
    Compare quality of multiple reconstructions against original image.

    Args:
        original (np.ndarray): Original image
        reconstructions (dict): Dictionary mapping names to reconstructed images

    Returns:
        dict: Dictionary mapping names to QualityMetrics objects
    """
    results = {}

    for name, reconstruction in reconstructions.items():
        try:
            metrics = evaluate_reconstruction_quality(original, reconstruction)
            results[name] = metrics
            print(f"{name}: PSNR = {metrics.psnr:.2f} dB, SSIM = {metrics.ssim:.3f}")
        except Exception as e:
            print(f"Error evaluating {name}: {e}")
            continue

    return results


def get_quality_summary(metrics: QualityMetrics) -> str:
    """
    Generate a human-readable summary of quality metrics.

    Args:
        metrics (QualityMetrics): Quality metrics object

    Returns:
        str: Formatted summary string
    """
    summary = f"""
Image Quality Assessment:
========================
PSNR:  {metrics.psnr:.2f} dB
SSIM:  {metrics.ssim:.4f}
MSE:   {metrics.mse:.6f}
MAE:   {metrics.mae:.6f}
RMSE:  {metrics.rmse:.6f}
SNR:   {metrics.snr:.2f} dB

Quality Rating: {_get_quality_rating(metrics.psnr, metrics.ssim)}
"""
    return summary


def _get_quality_rating(psnr: float, ssim: float) -> str:
    """
    Get subjective quality rating based on PSNR and SSIM.

    Args:
        psnr (float): PSNR value
        ssim (float): SSIM value

    Returns:
        str: Quality rating
    """
    if psnr >= 40 and ssim >= 0.95:
        return "Excellent"
    elif psnr >= 30 and ssim >= 0.8:
        return "Good"
    elif psnr >= 25 and ssim >= 0.6:
        return "Fair"
    elif psnr >= 20 and ssim >= 0.4:
        return "Poor"
    else:
        return "Very Poor"


def calculate_compression_efficiency(original_size: int, compressed_size: int,
                                     psnr: float) -> float:
    """
    Calculate compression efficiency metric combining compression ratio and quality.

    Efficiency = (compression_ratio * psnr) / 100

    Args:
        original_size (int): Original data size
        compressed_size (int): Compressed data size
        psnr (float): PSNR of reconstruction

    Returns:
        float: Compression efficiency score
    """
    if compressed_size == 0:
        return float('inf')

    compression_ratio = original_size / compressed_size
    efficiency = (compression_ratio * psnr) / 100

    return efficiency


def find_perceptual_threshold(original: np.ndarray, reconstructions: List[np.ndarray],
                              ssim_threshold: float = 0.95) -> int:
    """
    Find the index of reconstruction that just meets perceptual quality threshold.

    Args:
        original (np.ndarray): Original image
        reconstructions (list): List of reconstructed images (ordered by quality)
        ssim_threshold (float): SSIM threshold for perceptual quality

    Returns:
        int: Index of first reconstruction meeting threshold (-1 if none)
    """
    for i, reconstruction in enumerate(reconstructions):
        ssim = calculate_ssim(original, reconstruction)
        if ssim >= ssim_threshold:
            return i

    return -1  # No reconstruction meets threshold
