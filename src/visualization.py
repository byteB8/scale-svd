"""
Visualization and plotting utilities for SVD image compression analysis.

This module provides comprehensive plotting functions for comparing original
and compressed images, analyzing compression metrics, and visualizing 
singular value decomposition results.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Union
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import os
from dataclasses import dataclass

# Set style for better-looking plots
plt.style.use('default')
sns.set_palette("husl")


def plot_side_by_side_comparison(original: np.ndarray, reconstructed: np.ndarray,
                                 k: int, psnr: float, compression_ratio: float,
                                 figsize: Tuple[int, int] = (12, 5),
                                 save_path: Optional[str] = None) -> Figure:
    """
    Plot side-by-side comparison of original and reconstructed images.

    Args:
        original (np.ndarray): Original image
        reconstructed (np.ndarray): Reconstructed image
        k (int): Number of components used
        psnr (float): PSNR value
        compression_ratio (float): Compression ratio
        figsize (tuple): Figure size
        save_path (str, optional): Path to save the plot

    Returns:
        Figure: Matplotlib figure object
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Original image
    axes[0].imshow(original, cmap='gray',
                   vmin=original.min(), vmax=original.max())
    axes[0].set_title(
        f'Original Image\n{original.shape[0]}×{original.shape[1]}', fontsize=12)
    axes[0].axis('off')

    # Reconstructed image
    axes[1].imshow(reconstructed, cmap='gray',
                   vmin=original.min(), vmax=original.max())
    axes[1].set_title(
        f'Reconstructed (k={k})\nPSNR: {psnr:.2f} dB', fontsize=12)
    axes[1].axis('off')

    # Difference image (error)
    difference = np.abs(original - reconstructed)
    im = axes[2].imshow(difference, cmap='hot')
    axes[2].set_title(
        f'Absolute Difference\nMax Error: {difference.max():.4f}', fontsize=12)
    axes[2].axis('off')

    # Add colorbar for difference image
    plt.colorbar(im, ax=axes[2], shrink=0.8)

    # Add overall title with compression info
    fig.suptitle(f'SVD Compression Analysis - Compression Ratio: {compression_ratio:.2f}:1',
                 fontsize=14, fontweight='bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to: {save_path}")

    return fig


def plot_compression_metrics(k_values: List[int], psnr_values: List[float],
                             compression_ratios: List[float], target_psnr: Optional[float] = None,
                             figsize: Tuple[int, int] = (12, 8),
                             save_path: Optional[str] = None) -> Figure:
    """
    Plot compression metrics vs k values.

    Args:
        k_values (list): List of k values
        psnr_values (list): Corresponding PSNR values
        compression_ratios (list): Corresponding compression ratios
        target_psnr (float, optional): Target PSNR line to display
        figsize (tuple): Figure size
        save_path (str, optional): Path to save the plot

    Returns:
        Figure: Matplotlib figure object
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=figsize)

    # PSNR vs k
    ax1.plot(k_values, psnr_values, 'b-o',
             markersize=4, linewidth=2, label='PSNR')
    ax1.set_xlabel('Number of Components (k)')
    ax1.set_ylabel('PSNR (dB)', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True, alpha=0.3)
    ax1.set_title('PSNR vs Number of Components')

    if target_psnr is not None:
        ax1.axhline(y=target_psnr, color='r', linestyle='--', alpha=0.7,
                    label=f'Target PSNR ({target_psnr:.1f} dB)')
        ax1.legend()

    # Compression Ratio vs k
    ax2.plot(k_values, compression_ratios, 'g-s', markersize=4,
             linewidth=2, label='Compression Ratio')
    ax2.set_xlabel('Number of Components (k)')
    ax2.set_ylabel('Compression Ratio', color='g')
    ax2.tick_params(axis='y', labelcolor='g')
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Compression Ratio vs Number of Components')
    ax2.set_yscale('log')  # Log scale for better visualization

    # PSNR vs Compression Ratio (Pareto curve)
    ax3.plot(compression_ratios, psnr_values, 'r-^', markersize=4, linewidth=2)
    ax3.set_xlabel('Compression Ratio')
    ax3.set_ylabel('PSNR (dB)')
    ax3.set_xscale('log')
    ax3.grid(True, alpha=0.3)
    ax3.set_title('Quality vs Compression Trade-off (Pareto Curve)')

    if target_psnr is not None:
        ax3.axhline(y=target_psnr, color='r', linestyle='--', alpha=0.7)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Metrics plot saved to: {save_path}")

    return fig


def plot_singular_values(s: np.ndarray, k_optimal: Optional[int] = None,
                         energy_threshold: float = 0.95,
                         figsize: Tuple[int, int] = (12, 8),
                         save_path: Optional[str] = None) -> Figure:
    """
    Plot singular values analysis including energy distribution.

    Args:
        s (np.ndarray): Singular values in descending order
        k_optimal (int, optional): Optimal k value to highlight
        energy_threshold (float): Energy threshold for visualization
        figsize (tuple): Figure size
        save_path (str, optional): Path to save the plot

    Returns:
        Figure: Matplotlib figure object
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)

    indices = np.arange(1, len(s) + 1)

    # 1. Singular values (linear scale)
    ax1.plot(indices, s, 'b-', linewidth=2)
    ax1.set_xlabel('Index')
    ax1.set_ylabel('Singular Value')
    ax1.set_title('Singular Values (Linear Scale)')
    ax1.grid(True, alpha=0.3)

    if k_optimal is not None:
        ax1.axvline(x=k_optimal, color='r', linestyle='--', alpha=0.7,
                    label=f'Optimal k = {k_optimal}')
        ax1.legend()

    # 2. Singular values (log scale)
    ax2.semilogy(indices, s, 'g-', linewidth=2)
    ax2.set_xlabel('Index')
    ax2.set_ylabel('Singular Value (log scale)')
    ax2.set_title('Singular Values (Log Scale)')
    ax2.grid(True, alpha=0.3)

    if k_optimal is not None:
        ax2.axvline(x=k_optimal, color='r', linestyle='--', alpha=0.7,
                    label=f'Optimal k = {k_optimal}')
        ax2.legend()

    # 3. Cumulative energy
    from .svd_compression import get_cumulative_energy
    cumulative_energy = get_cumulative_energy(s)

    ax3.plot(indices, cumulative_energy * 100, 'purple', linewidth=2)
    ax3.axhline(y=energy_threshold * 100, color='orange', linestyle='--',
                alpha=0.7, label=f'{energy_threshold:.0%} Energy')
    ax3.set_xlabel('Number of Components (k)')
    ax3.set_ylabel('Cumulative Energy (%)')
    ax3.set_title('Cumulative Energy Distribution')
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    if k_optimal is not None:
        ax3.axvline(x=k_optimal, color='r', linestyle='--', alpha=0.7)

    # 4. Energy contribution per component
    energy_per_component = (s ** 2) / np.sum(s ** 2) * 100

    # Show first 50 components for clarity
    show_components = min(50, len(s))
    ax4.bar(indices[:show_components], energy_per_component[:show_components],
            alpha=0.7, color='skyblue')
    ax4.set_xlabel(f'Component Index (showing first {show_components})')
    ax4.set_ylabel('Energy Contribution (%)')
    ax4.set_title('Energy Contribution per Component')
    ax4.grid(True, alpha=0.3)

    if k_optimal is not None and k_optimal <= show_components:
        ax4.axvline(x=k_optimal, color='r', linestyle='--', alpha=0.7)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Singular values plot saved to: {save_path}")

    return fig


def create_compression_report(original: np.ndarray, results: List,
                              target_psnr: float, figsize: Tuple[int, int] = (16, 12),
                              save_path: Optional[str] = None) -> Figure:
    """
    Create a comprehensive compression analysis report.

    Args:
        original (np.ndarray): Original image
        results (list): List of SVDCompressionResult objects
        target_psnr (float): Target PSNR value
        figsize (tuple): Figure size
        save_path (str, optional): Path to save the report

    Returns:
        Figure: Matplotlib figure object
    """
    # Extract data from results
    k_values = [r.k for r in results]
    psnr_values = [r.psnr for r in results]
    compression_ratios = [r.compression_ratio for r in results]

    # Find optimal result
    optimal_idx = next((i for i, psnr in enumerate(
        psnr_values) if psnr >= target_psnr), -1)
    if optimal_idx == -1:
        # Best available if target not reached
        optimal_idx = np.argmax(psnr_values)

    optimal_result = results[optimal_idx]

    # Create comprehensive report
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

    # Row 1: Image comparisons
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(original, cmap='gray')
    ax1.set_title(
        f'Original\n{original.shape[0]}×{original.shape[1]}', fontsize=10)
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(optimal_result.reconstructed_image, cmap='gray')
    ax2.set_title(f'Reconstructed (k={optimal_result.k})\nPSNR: {optimal_result.psnr:.2f} dB',
                  fontsize=10)
    ax2.axis('off')

    ax3 = fig.add_subplot(gs[0, 2])
    difference = np.abs(original - optimal_result.reconstructed_image)
    im = ax3.imshow(difference, cmap='hot')
    ax3.set_title(f'Error Map\nMax: {difference.max():.4f}', fontsize=10)
    ax3.axis('off')
    plt.colorbar(im, ax=ax3, shrink=0.6)

    # Statistics panel
    ax4 = fig.add_subplot(gs[0, 3])
    ax4.axis('off')
    stats_text = f"""
    COMPRESSION STATISTICS
    =====================
    Optimal k: {optimal_result.k}
    PSNR: {optimal_result.psnr:.2f} dB
    Compression Ratio: {optimal_result.compression_ratio:.2f}:1
    
    Original Size: {optimal_result.original_size:,} elements
    Compressed Size: {optimal_result.compressed_size:,} elements
    Space Saved: {(1 - 1/optimal_result.compression_ratio)*100:.1f}%
    
    Reconstruction Time: {optimal_result.reconstruction_time*1000:.1f} ms
    Target PSNR: {target_psnr:.1f} dB
    Target {'✓ Achieved' if optimal_result.psnr >= target_psnr else '✗ Not Achieved'}
    """
    ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, fontsize=9,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))

    # Row 2: Metrics plots
    ax5 = fig.add_subplot(gs[1, :2])
    ax5.plot(k_values, psnr_values, 'b-o',
             markersize=3, linewidth=2, label='PSNR')
    ax5.axhline(y=target_psnr, color='r', linestyle='--', alpha=0.7,
                label=f'Target ({target_psnr:.1f} dB)')
    ax5.axvline(x=optimal_result.k, color='g', linestyle='--', alpha=0.7,
                label=f'Optimal k ({optimal_result.k})')
    ax5.set_xlabel('Number of Components (k)')
    ax5.set_ylabel('PSNR (dB)')
    ax5.set_title('PSNR vs Components')
    ax5.grid(True, alpha=0.3)
    ax5.legend()

    ax6 = fig.add_subplot(gs[1, 2:])
    ax6.plot(compression_ratios, psnr_values, 'r-^', markersize=3, linewidth=2)
    ax6.axhline(y=target_psnr, color='r', linestyle='--', alpha=0.7)
    ax6.scatter([optimal_result.compression_ratio], [optimal_result.psnr],
                c='green', s=100, zorder=5, label=f'Optimal Point')
    ax6.set_xlabel('Compression Ratio')
    ax6.set_ylabel('PSNR (dB)')
    ax6.set_xscale('log')
    ax6.set_title('Quality vs Compression Trade-off')
    ax6.grid(True, alpha=0.3)
    ax6.legend()

    # Row 3: Singular values analysis
    s = optimal_result.s if hasattr(optimal_result, 's') else results[0].s
    indices = np.arange(1, len(s) + 1)

    ax7 = fig.add_subplot(gs[2, :2])
    ax7.semilogy(indices, s, 'purple', linewidth=2)
    ax7.axvline(x=optimal_result.k, color='g', linestyle='--', alpha=0.7,
                label=f'Optimal k ({optimal_result.k})')
    ax7.set_xlabel('Component Index')
    ax7.set_ylabel('Singular Value (log scale)')
    ax7.set_title('Singular Values Distribution')
    ax7.grid(True, alpha=0.3)
    ax7.legend()

    ax8 = fig.add_subplot(gs[2, 2:])
    from .svd_compression import get_cumulative_energy
    cumulative_energy = get_cumulative_energy(s)
    ax8.plot(indices, cumulative_energy * 100, 'orange', linewidth=2)
    ax8.axvline(x=optimal_result.k, color='g', linestyle='--', alpha=0.7)
    ax8.axhline(y=95, color='r', linestyle=':', alpha=0.5, label='95% Energy')
    ax8.set_xlabel('Number of Components (k)')
    ax8.set_ylabel('Cumulative Energy (%)')
    ax8.set_title('Energy Distribution')
    ax8.grid(True, alpha=0.3)
    ax8.legend()

    # Main title
    fig.suptitle(f'SVD Image Compression Analysis Report\n'
                 f'Target: {target_psnr:.1f} dB PSNR | Achieved: {optimal_result.k} components, '
                 f'{optimal_result.psnr:.2f} dB PSNR, {optimal_result.compression_ratio:.1f}:1 compression',
                 fontsize=14, fontweight='bold')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Compression report saved to: {save_path}")

    return fig


def plot_optimization_convergence(optimization_results: Dict[str, Any],
                                  figsize: Tuple[int, int] = (12, 6),
                                  save_path: Optional[str] = None) -> Figure:
    """
    Plot convergence of different optimization methods.

    Args:
        optimization_results (dict): Results from compare_optimization_methods
        figsize (tuple): Figure size
        save_path (str, optional): Path to save the plot

    Returns:
        Figure: Matplotlib figure object
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    colors = ['blue', 'red', 'green', 'purple', 'orange']

    # Plot search history for each method
    for i, (method_name, result) in enumerate(optimization_results.items()):
        if hasattr(result, 'search_history') and result.search_history:
            k_hist, psnr_hist = zip(*result.search_history)
            color = colors[i % len(colors)]

            ax1.plot(k_hist, psnr_hist, 'o-', color=color, alpha=0.7,
                     label=f'{method_name} ({len(k_hist)} evals)')

            # Mark final solution
            ax1.scatter([result.optimal_k], [result.achieved_psnr],
                        c=color, s=100, marker='*', zorder=5)

    ax1.axhline(y=list(optimization_results.values())[0].target_psnr,
                color='black', linestyle='--', alpha=0.5, label='Target PSNR')
    ax1.set_xlabel('k (Number of Components)')
    ax1.set_ylabel('PSNR (dB)')
    ax1.set_title('Optimization Search History')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Compare method performance
    methods = list(optimization_results.keys())
    times = [result.optimization_time for result in optimization_results.values()]
    iterations = [
        result.iterations for result in optimization_results.values()]

    x_pos = np.arange(len(methods))

    ax2_twin = ax2.twinx()

    bars1 = ax2.bar(x_pos - 0.2, times, 0.4,
                    label='Time (s)', color='lightblue')
    bars2 = ax2_twin.bar(x_pos + 0.2, iterations, 0.4,
                         label='Iterations', color='lightcoral')

    ax2.set_xlabel('Optimization Method')
    ax2.set_ylabel('Time (seconds)', color='blue')
    ax2_twin.set_ylabel('Iterations', color='red')
    ax2.set_title('Method Performance Comparison')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([m.replace('_', ' ').title()
                        for m in methods], rotation=45)

    # Add value labels on bars
    for bar, time in zip(bars1, times):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(times)*0.01,
                 f'{time:.3f}s', ha='center', va='bottom', fontsize=9)

    for bar, iter_count in zip(bars2, iterations):
        ax2_twin.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(iterations)*0.01,
                      f'{iter_count}', ha='center', va='bottom', fontsize=9)

    ax2.legend(loc='upper left')
    ax2_twin.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Optimization convergence plot saved to: {save_path}")

    return fig


def save_comparison_plot(original: np.ndarray, reconstructed: np.ndarray,
                         k: int, metrics: Dict[str, float],
                         output_dir: str = "results/visualizations",
                         filename_prefix: str = "compression") -> str:
    """
    Save a standardized comparison plot with automatic filename generation.

    Args:
        original (np.ndarray): Original image
        reconstructed (np.ndarray): Reconstructed image
        k (int): Number of components used
        metrics (dict): Dictionary of metrics (psnr, compression_ratio, etc.)
        output_dir (str): Output directory
        filename_prefix (str): Prefix for filename

    Returns:
        str: Path to saved file
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Generate filename
    psnr = metrics.get('psnr', 0)
    cr = metrics.get('compression_ratio', 0)
    filename = f"{filename_prefix}_k{k}_psnr{psnr:.1f}_cr{cr:.1f}.png"
    save_path = os.path.join(output_dir, filename)

    # Create and save plot
    fig = plot_side_by_side_comparison(
        original, reconstructed, k, psnr, cr, save_path=save_path
    )
    plt.close(fig)  # Close to free memory

    return save_path


def plot_multiple_reconstructions(original: np.ndarray,
                                  reconstructions: Dict[int, np.ndarray],
                                  psnr_values: Dict[int, float],
                                  figsize: Tuple[int, int] = (15, 10),
                                  save_path: Optional[str] = None) -> Figure:
    """
    Plot multiple reconstructions with different k values in a grid.

    Args:
        original (np.ndarray): Original image
        reconstructions (dict): Dictionary mapping k values to reconstructed images
        psnr_values (dict): Dictionary mapping k values to PSNR values
        figsize (tuple): Figure size
        save_path (str, optional): Path to save the plot

    Returns:
        Figure: Matplotlib figure object
    """
    k_values = sorted(reconstructions.keys())
    n_images = len(k_values) + 1  # +1 for original

    # Calculate grid dimensions
    cols = min(4, n_images)
    rows = (n_images + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if rows == 1:
        axes = [axes] if n_images == 1 else axes
    else:
        axes = axes.flatten()

    # Plot original image
    axes[0].imshow(original, cmap='gray')
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    # Plot reconstructions
    for i, k in enumerate(k_values):
        ax_idx = i + 1
        if ax_idx < len(axes):
            axes[ax_idx].imshow(reconstructions[k], cmap='gray')
            psnr = psnr_values.get(k, 0)
            axes[ax_idx].set_title(
                f'k = {k}\nPSNR: {psnr:.2f} dB', fontsize=11)
            axes[ax_idx].axis('off')

    # Hide unused subplots
    for i in range(n_images, len(axes)):
        axes[i].axis('off')

    plt.suptitle('SVD Reconstruction Quality vs Number of Components',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Multiple reconstructions plot saved to: {save_path}")

    return fig


def plot_error_heatmap(original: np.ndarray, reconstructed: np.ndarray,
                       figsize: Tuple[int, int] = (10, 8),
                       save_path: Optional[str] = None) -> Figure:
    """
    Create a detailed error heatmap showing reconstruction errors.

    Args:
        original (np.ndarray): Original image
        reconstructed (np.ndarray): Reconstructed image
        figsize (tuple): Figure size
        save_path (str, optional): Path to save the plot

    Returns:
        Figure: Matplotlib figure object
    """
    # Calculate different types of errors
    absolute_error = np.abs(original - reconstructed)
    squared_error = (original - reconstructed) ** 2
    relative_error = np.abs(original - reconstructed) / \
        (original + 1e-8)  # Avoid division by zero

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)

    # Original image
    im1 = ax1.imshow(original, cmap='gray')
    ax1.set_title('Original Image')
    ax1.axis('off')
    plt.colorbar(im1, ax=ax1, shrink=0.8)

    # Absolute error
    im2 = ax2.imshow(absolute_error, cmap='hot')
    ax2.set_title(f'Absolute Error\nMAE: {absolute_error.mean():.4f}')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, shrink=0.8)

    # Squared error
    im3 = ax3.imshow(squared_error, cmap='hot')
    ax3.set_title(f'Squared Error\nMSE: {squared_error.mean():.6f}')
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, shrink=0.8)

    # Relative error
    im4 = ax4.imshow(relative_error, cmap='hot')
    ax4.set_title(f'Relative Error\nMean: {relative_error.mean():.4f}')
    ax4.axis('off')
    plt.colorbar(im4, ax=ax4, shrink=0.8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Error heatmap saved to: {save_path}")

    return fig


def create_interactive_k_explorer(original: np.ndarray, U: np.ndarray,
                                  s: np.ndarray, Vt: np.ndarray,
                                  k_range: Tuple[int, int] = None) -> None:
    """
    Create an interactive plot for exploring different k values.
    Note: This requires jupyter widgets for full interactivity.

    Args:
        original (np.ndarray): Original image
        U, s, Vt (np.ndarray): SVD decomposition components
        k_range (tuple, optional): Range of k values to explore
    """
    try:
        from ipywidgets import interact, IntSlider
        from IPython.display import display

        max_k = min(U.shape[1], len(s), Vt.shape[0])
        if k_range is None:
            k_range = (1, max_k)

        k_min, k_max = k_range
        k_max = min(k_max, max_k)

        def update_plot(k):
            from .svd_compression import reconstruct_image
            from .metrics import calculate_psnr, calculate_compression_ratio

            # Reconstruct image
            reconstructed = reconstruct_image(U, s, Vt, k)

            # Calculate metrics
            psnr = calculate_psnr(original, reconstructed)
            compression_ratio = _calculate_compression_ratio(original.shape, k)

            # Create plot
            fig = plot_side_by_side_comparison(
                original, reconstructed, k, psnr, compression_ratio
            )
            plt.show()

        # Create interactive slider
        k_slider = IntSlider(
            min=k_min, max=k_max, step=1, value=k_min,
            description='k value:', continuous_update=False
        )

        interact(update_plot, k=k_slider)

    except ImportError:
        print("Interactive exploration requires ipywidgets. Install with: pip install ipywidgets")
        print("Falling back to static plot...")

        # Create static plot with multiple k values
        k_values = np.linspace(k_range[0] if k_range else 1,
                               k_range[1] if k_range else max_k, 6, dtype=int)
        reconstructions = {}
        psnr_values = {}

        for k in k_values:
            from .svd_compression import reconstruct_image
            from .metrics import calculate_psnr

            reconstructed = reconstruct_image(U, s, Vt, k)
            reconstructions[k] = reconstructed
            psnr_values[k] = calculate_psnr(original, reconstructed)

        plot_multiple_reconstructions(original, reconstructions, psnr_values)
        plt.show()


def _calculate_compression_ratio(image_shape: Tuple[int, int], k: int) -> float:
    """Helper function to calculate compression ratio (avoiding circular import)."""
    height, width = image_shape
    original_size = height * width
    compressed_size = k * (height + width + 1)
    return original_size / compressed_size if compressed_size > 0 else float('inf')


def setup_plotting_style():
    """Set up consistent plotting style for all visualizations."""
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 10
    })


def export_results_summary(results: List, output_path: str = "results/summary.txt") -> None:
    """
    Export a text summary of compression results.

    Args:
        results (list): List of SVDCompressionResult objects
        output_path (str): Path for output text file
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w') as f:
        f.write("SVD Image Compression Results Summary\n")
        f.write("=" * 40 + "\n\n")

        f.write(
            f"{'k':<5} {'PSNR (dB)':<10} {'Compression':<12} {'Time (ms)':<10}\n")
        f.write("-" * 40 + "\n")

        for result in results:
            f.write(f"{result.k:<5} {result.psnr:<10.2f} "
                    f"{result.compression_ratio:<12.2f} "
                    f"{result.reconstruction_time*1000:<10.1f}\n")

        # Find optimal result (first to meet target or best available)
        optimal = max(results, key=lambda r: r.psnr)
        f.write(f"\nBest Result:\n")
        f.write(f"k = {optimal.k}, PSNR = {optimal.psnr:.2f} dB, "
                f"Compression = {optimal.compression_ratio:.2f}:1\n")

    print(f"Results summary exported to: {output_path}")


# Initialize plotting style when module is imported
setup_plotting_style()
