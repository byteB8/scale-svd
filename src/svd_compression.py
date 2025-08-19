"""
Core SVD compression algorithms and utilities.

This module implements the core Singular Value Decomposition (SVD) based
image compression functionality with efficient reconstruction methods.
"""

import numpy as np
from typing import Tuple, Optional, List, NamedTuple
import time
from dataclasses import dataclass


@dataclass
class SVDCompressionResult:
    """
    Container for SVD compression results and metadata.

    Attributes:
        original_image: Original input image
        reconstructed_image: Reconstructed image using k components
        U: Left singular vectors
        s: Singular values
        Vt: Right singular vectors (transposed)
        k: Number of components used
        compression_ratio: Achieved compression ratio
        original_size: Original image size in bytes
        compressed_size: Compressed representation size in bytes
        reconstruction_time: Time taken for reconstruction (seconds)
        psnr: Peak Signal-to-Noise Ratio of reconstruction
    """
    original_image: np.ndarray
    reconstructed_image: np.ndarray
    U: np.ndarray
    s: np.ndarray
    Vt: np.ndarray
    k: int
    compression_ratio: float
    original_size: int
    compressed_size: int
    reconstruction_time: float
    psnr: float


def perform_svd_decomposition(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform SVD decomposition on an image.

    Args:
        image (np.ndarray): Input grayscale image as 2D array

    Returns:
        tuple: (U, s, Vt) where:
            - U: Left singular vectors (m x m)
            - s: Singular values in descending order (min(m,n),)  
            - Vt: Right singular vectors transposed (n x n)

    Raises:
        ValueError: If image is not 2D or has invalid dimensions
    """
    if len(image.shape) != 2:
        raise ValueError(f"Image must be 2D array. Got shape: {image.shape}")

    if image.size == 0:
        raise ValueError("Image array is empty")

    print(f"Performing SVD on image of shape {image.shape}...")
    start_time = time.time()

    # Perform SVD decomposition
    U, s, Vt = np.linalg.svd(image, full_matrices=False)

    svd_time = time.time() - start_time
    print(f"SVD completed in {svd_time:.3f} seconds")
    print(f"Singular values shape: {s.shape}")
    print(f"Number of non-zero singular values: {np.count_nonzero(s > 1e-10)}")

    return U, s, Vt


def reconstruct_image(U: np.ndarray, s: np.ndarray, Vt: np.ndarray, k: int) -> np.ndarray:
    """
    Reconstruct image using first k singular value components.

    Args:
        U (np.ndarray): Left singular vectors
        s (np.ndarray): Singular values
        Vt (np.ndarray): Right singular vectors (transposed)
        k (int): Number of components to use for reconstruction

    Returns:
        np.ndarray: Reconstructed image

    Raises:
        ValueError: If k is invalid or matrices have incompatible dimensions
    """
    max_k = min(U.shape[1], len(s), Vt.shape[0])

    if k <= 0:
        raise ValueError(f"k must be positive. Got: {k}")

    if k > max_k:
        raise ValueError(f"k ({k}) exceeds maximum possible value ({max_k})")

    # Reconstruct using first k components
    # A_k = U[:, :k] @ S_k @ Vt[:k, :]
    reconstructed = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

    return reconstructed


def calculate_compression_ratio(original_shape: Tuple[int, int], k: int) -> float:
    """
    Calculate compression ratio for SVD compression.

    Args:
        original_shape (tuple): Shape of original image (height, width)
        k (int): Number of singular value components used

    Returns:
        float: Compression ratio (original_size / compressed_size)
    """
    height, width = original_shape

    # Original storage: height * width elements
    original_size = height * width

    # Compressed storage: U[:, :k] + s[:k] + Vt[:k, :]
    # = height * k + k + k * width = k * (height + width + 1)
    compressed_size = k * (height + width + 1)

    if compressed_size == 0:
        return float('inf')

    compression_ratio = original_size / compressed_size
    return compression_ratio


def compress_with_k_values(image: np.ndarray, k_values: List[int]) -> List[SVDCompressionResult]:
    """
    Compress image with multiple k values efficiently using cached SVD.

    This function performs SVD once and reuses the decomposition for different k values,
    avoiding redundant computations.

    Args:
        image (np.ndarray): Input grayscale image
        k_values (list): List of k values to test

    Returns:
        list: List of SVDCompressionResult objects for each k value
    """
    if not k_values:
        raise ValueError("k_values list cannot be empty")

    # Validate all k values
    max_k = min(image.shape)
    for k in k_values:
        if k <= 0 or k > max_k:
            raise ValueError(
                f"Invalid k value: {k}. Must be in range [1, {max_k}]")

    print(f"Compressing image with k values: {k_values}")

    # Perform SVD once
    U, s, Vt = perform_svd_decomposition(image)

    # Import here to avoid circular imports
    from .metrics import calculate_psnr

    results = []

    for k in k_values:
        print(f"\nProcessing k = {k}...")
        start_time = time.time()

        # Reconstruct image
        reconstructed = reconstruct_image(U, s, Vt, k)
        reconstruction_time = time.time() - start_time

        # Calculate metrics
        compression_ratio = calculate_compression_ratio(image.shape, k)
        psnr = calculate_psnr(image, reconstructed)

        # Calculate storage sizes (in number of elements, not bytes)
        original_size = image.size
        compressed_size = k * (image.shape[0] + image.shape[1] + 1)

        # Create result object
        result = SVDCompressionResult(
            original_image=image.copy(),
            reconstructed_image=reconstructed,
            U=U[:, :k].copy(),  # Store only the used components
            s=s[:k].copy(),
            Vt=Vt[:k, :].copy(),
            k=k,
            compression_ratio=compression_ratio,
            original_size=original_size,
            compressed_size=compressed_size,
            reconstruction_time=reconstruction_time,
            psnr=psnr
        )

        results.append(result)

        print(
            f"k = {k}: Compression ratio = {compression_ratio:.2f}, PSNR = {psnr:.2f} dB")

    return results


def get_cumulative_energy(s: np.ndarray) -> np.ndarray:
    """
    Calculate cumulative energy ratio of singular values.

    Args:
        s (np.ndarray): Singular values in descending order

    Returns:
        np.ndarray: Cumulative energy ratios for each k
    """
    # Energy is proportional to squared singular values
    energy = s ** 2
    total_energy = np.sum(energy)

    if total_energy == 0:
        return np.zeros_like(energy)

    cumulative_energy = np.cumsum(energy) / total_energy
    return cumulative_energy


def find_k_for_energy_ratio(s: np.ndarray, energy_ratio: float) -> int:
    """
    Find minimum k to achieve specified energy ratio.

    Args:
        s (np.ndarray): Singular values in descending order
        energy_ratio (float): Target energy ratio (0-1)

    Returns:
        int: Minimum k to achieve energy ratio
    """
    if not 0 <= energy_ratio <= 1:
        raise ValueError(
            f"energy_ratio must be between 0 and 1. Got: {energy_ratio}")

    cumulative_energy = get_cumulative_energy(s)

    # Find first k where cumulative energy >= target
    k = np.argmax(cumulative_energy >= energy_ratio) + 1

    # Handle edge case where target energy ratio is never reached
    if k == 1 and cumulative_energy[0] < energy_ratio:
        k = len(s)  # Use all components

    return k


def get_singular_value_stats(s: np.ndarray) -> dict:
    """
    Get statistics about singular values.

    Args:
        s (np.ndarray): Singular values

    Returns:
        dict: Statistics including ratios, energy distribution, etc.
    """
    if len(s) == 0:
        return {}

    # Basic statistics
    stats = {
        'total_singular_values': len(s),
        'max_singular_value': float(s[0]),  # s is sorted in descending order
        'min_singular_value': float(s[-1]),
        'singular_value_ratio': float(s[0] / s[-1]) if s[-1] != 0 else float('inf'),
        'mean_singular_value': float(np.mean(s)),
        'std_singular_value': float(np.std(s))
    }

    # Energy statistics
    energy = s ** 2
    total_energy = np.sum(energy)
    stats.update({
        'total_energy': float(total_energy),
        'energy_in_top_10_percent': float(np.sum(energy[:max(1, len(s)//10)]) / total_energy),
        'energy_in_top_50_percent': float(np.sum(energy[:max(1, len(s)//2)]) / total_energy)
    })

    # Find k for common energy ratios
    cumulative_energy = get_cumulative_energy(s)
    for ratio in [0.9, 0.95, 0.99]:
        k = find_k_for_energy_ratio(s, ratio)
        stats[f'k_for_{int(ratio*100)}_percent_energy'] = k
        stats[f'compression_ratio_at_{int(ratio*100)}_percent'] = calculate_compression_ratio(
            (len(s), len(s)), k  # Assuming square matrix for estimation
        )

    return stats


def create_low_rank_approximation(image: np.ndarray, target_rank: int) -> np.ndarray:
    """
    Create a low-rank approximation of an image.

    This is a convenience function that combines SVD and reconstruction.

    Args:
        image (np.ndarray): Input image
        target_rank (int): Target rank for approximation

    Returns:
        np.ndarray: Low-rank approximation of the image
    """
    U, s, Vt = perform_svd_decomposition(image)
    max_rank = min(U.shape[1], len(s), Vt.shape[0])

    if target_rank > max_rank:
        print(
            f"Warning: target_rank ({target_rank}) > max_rank ({max_rank}). Using max_rank.")
        target_rank = max_rank

    return reconstruct_image(U, s, Vt, target_rank)
