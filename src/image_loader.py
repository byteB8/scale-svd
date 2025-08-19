"""
Image loading and preprocessing utilities for SVD compression.

This module provides functions to load, validate, and preprocess images
for SVD-based compression algorithms.
"""

import numpy as np
from PIL import Image
import os
from typing import Tuple, Optional, Union
import warnings


def load_grayscale_image(image_path: str) -> np.ndarray:
    """
    Load an image and convert it to grayscale.

    Args:
        image_path (str): Path to the image file

    Returns:
        np.ndarray: Grayscale image as 2D numpy array with values in [0, 255]

    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If image cannot be loaded or converted
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    try:
        # Load image using PIL
        image = Image.open(image_path)

        # Convert to grayscale
        if image.mode != 'L':
            image = image.convert('L')

        # Convert to numpy array
        image_array = np.array(image, dtype=np.float64)

        print(f"Successfully loaded image: {os.path.basename(image_path)}")
        print(f"Image dimensions: {image_array.shape}")
        print(
            f"Value range: [{image_array.min():.1f}, {image_array.max():.1f}]")

        return image_array

    except Exception as e:
        raise ValueError(f"Error loading image {image_path}: {str(e)}")


def validate_image(image: np.ndarray) -> bool:
    """
    Validate that the image array is suitable for SVD compression.

    Args:
        image (np.ndarray): Input image array

    Returns:
        bool: True if image is valid, False otherwise

    Raises:
        ValueError: If image fails validation with detailed error message
    """
    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a numpy array")

    if len(image.shape) != 2:
        raise ValueError(
            f"Image must be 2D (grayscale). Got shape: {image.shape}")

    if image.size == 0:
        raise ValueError("Image array is empty")

    if image.shape[0] < 2 or image.shape[1] < 2:
        raise ValueError(
            f"Image too small for SVD. Minimum size: 2x2. Got: {image.shape}")

    if not np.isfinite(image).all():
        raise ValueError("Image contains NaN or infinite values")

    return True


def normalize_image(image: np.ndarray, target_range: Tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    """
    Normalize image values to a target range.

    Args:
        image (np.ndarray): Input image array
        target_range (tuple): Target range for normalization (min, max)

    Returns:
        np.ndarray: Normalized image array
    """
    validate_image(image)

    # Handle constant images (avoid division by zero)
    if image.max() == image.min():
        warnings.warn(
            "Image has constant values. Returning array filled with target range mean.")
        return np.full_like(image, np.mean(target_range))

    # Normalize to target range
    image_min, image_max = image.min(), image.max()
    target_min, target_max = target_range

    normalized = (image - image_min) / (image_max - image_min)
    normalized = normalized * (target_max - target_min) + target_min

    return normalized


def resize_image(image: np.ndarray, target_size: Tuple[int, int],
                 preserve_aspect_ratio: bool = True) -> np.ndarray:
    """
    Resize image to target dimensions.

    Args:
        image (np.ndarray): Input image array
        target_size (tuple): Target size as (height, width)
        preserve_aspect_ratio (bool): Whether to preserve aspect ratio

    Returns:
        np.ndarray: Resized image array
    """
    validate_image(image)

    current_h, current_w = image.shape
    target_h, target_w = target_size

    # Convert numpy array to PIL Image
    pil_image = Image.fromarray(image.astype(np.uint8))

    if preserve_aspect_ratio:
        # Calculate aspect ratios
        current_ratio = current_w / current_h
        target_ratio = target_w / target_h

        if current_ratio > target_ratio:
            # Image is wider than target - fit by width
            new_w = target_w
            new_h = int(target_w / current_ratio)
        else:
            # Image is taller than target - fit by height
            new_h = target_h
            new_w = int(target_h * current_ratio)

        resized_pil = pil_image.resize(
            (new_w, new_h), Image.Resampling.LANCZOS)

        # Pad to exact target size if needed
        if (new_h, new_w) != (target_h, target_w):
            padded = Image.new('L', (target_w, target_h), color=0)
            paste_x = (target_w - new_w) // 2
            paste_y = (target_h - new_h) // 2
            padded.paste(resized_pil, (paste_x, paste_y))
            resized_pil = padded
    else:
        # Direct resize without preserving aspect ratio
        resized_pil = pil_image.resize(
            (target_w, target_h), Image.Resampling.LANCZOS)

    # Convert back to numpy array
    resized_array = np.array(resized_pil, dtype=np.float64)

    print(f"Resized image from {image.shape} to {resized_array.shape}")
    return resized_array


def preprocess_image(image_path: str,
                     target_size: Optional[Tuple[int, int]] = None,
                     normalize: bool = True,
                     normalization_range: Tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    """
    Complete preprocessing pipeline for image preparation.

    Args:
        image_path (str): Path to input image
        target_size (tuple, optional): Target size for resizing (height, width)
        normalize (bool): Whether to normalize pixel values
        normalization_range (tuple): Target range for normalization

    Returns:
        np.ndarray: Preprocessed image ready for SVD compression
    """
    # Load image
    image = load_grayscale_image(image_path)

    # Resize if requested
    if target_size is not None:
        image = resize_image(image, target_size)

    # Normalize if requested
    if normalize:
        image = normalize_image(image, normalization_range)

    # Final validation
    validate_image(image)

    print(f"Preprocessing complete. Final image shape: {image.shape}")
    print(f"Final value range: [{image.min():.3f}, {image.max():.3f}]")

    return image


def get_image_info(image: np.ndarray) -> dict:
    """
    Get comprehensive information about an image array.

    Args:
        image (np.ndarray): Input image array

    Returns:
        dict: Dictionary containing image statistics and properties
    """
    validate_image(image)

    info = {
        'shape': image.shape,
        'height': image.shape[0],
        'width': image.shape[1],
        'total_pixels': image.size,
        'dtype': image.dtype,
        'min_value': float(image.min()),
        'max_value': float(image.max()),
        'mean_value': float(image.mean()),
        'std_value': float(image.std()),
        'memory_usage_mb': image.nbytes / (1024 * 1024)
    }

    return info


def create_test_image(size: Tuple[int, int] = (256, 256),
                      pattern: str = 'gradient') -> np.ndarray:
    """
    Create a test image for development and testing purposes.

    Args:
        size (tuple): Image dimensions (height, width)
        pattern (str): Type of test pattern ('gradient', 'checkerboard', 'circles')

    Returns:
        np.ndarray: Generated test image
    """
    height, width = size

    if pattern == 'gradient':
        # Create a gradient from top-left to bottom-right
        x = np.linspace(0, 1, width)
        y = np.linspace(0, 1, height)
        X, Y = np.meshgrid(x, y)
        image = (X + Y) / 2

    elif pattern == 'checkerboard':
        # Create a checkerboard pattern
        check_size = min(height, width) // 8
        image = np.zeros((height, width))
        for i in range(0, height, check_size):
            for j in range(0, width, check_size):
                if ((i // check_size) + (j // check_size)) % 2 == 0:
                    image[i:i+check_size, j:j+check_size] = 1.0

    elif pattern == 'circles':
        # Create concentric circles
        center_x, center_y = width // 2, height // 2
        Y, X = np.ogrid[:height, :width]
        dist_from_center = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
        max_dist = np.sqrt(center_x**2 + center_y**2)
        image = np.sin(dist_from_center * 10 * np.pi / max_dist) * 0.5 + 0.5

    else:
        raise ValueError(
            f"Unknown pattern: {pattern}. Use 'gradient', 'checkerboard', or 'circles'")

    # Ensure values are in [0, 1] range
    image = np.clip(image, 0, 1)

    print(f"Created test image with {pattern} pattern, size: {size}")
    return image
