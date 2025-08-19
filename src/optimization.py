"""
K optimization algorithms for SVD image compression.

This module provides efficient algorithms to find the optimal number of 
singular value components (k) to achieve target quality metrics like PSNR.
"""

import numpy as np
from typing import Tuple, Optional, Callable, List, Dict, NamedTuple
import time
from dataclasses import dataclass
from .metrics import calculate_psnr, calculate_ssim, QualityMetrics, evaluate_reconstruction_quality
from .svd_compression import reconstruct_image, get_cumulative_energy


@dataclass
class OptimizationResult:
    """
    Container for k optimization results.

    Attributes:
        optimal_k: Found optimal k value
        achieved_psnr: PSNR achieved with optimal k
        target_psnr: Target PSNR that was sought
        compression_ratio: Compression ratio at optimal k
        iterations: Number of iterations used in optimization
        optimization_time: Time taken for optimization (seconds)
        search_history: List of (k, psnr) pairs evaluated during search
        convergence_info: Additional information about convergence
    """
    optimal_k: int
    achieved_psnr: float
    target_psnr: float
    compression_ratio: float
    iterations: int
    optimization_time: float
    search_history: List[Tuple[int, float]]
    convergence_info: Dict


def find_optimal_k_binary_search(U: np.ndarray, s: np.ndarray, Vt: np.ndarray,
                                 original_image: np.ndarray, target_psnr: float,
                                 tolerance: float = 0.1, max_iterations: int = 20) -> OptimizationResult:
    """
    Find optimal k using binary search to achieve target PSNR.

    This is the most efficient method for finding k, especially for large images.

    Args:
        U (np.ndarray): Left singular vectors from SVD
        s (np.ndarray): Singular values from SVD  
        Vt (np.ndarray): Right singular vectors from SVD
        original_image (np.ndarray): Original image for PSNR calculation
        target_psnr (float): Target PSNR to achieve
        tolerance (float): PSNR tolerance for convergence
        max_iterations (int): Maximum search iterations

    Returns:
        OptimizationResult: Optimization results and metadata
    """
    start_time = time.time()
    search_history = []

    # Initialize search bounds
    k_min = 1
    k_max = min(U.shape[1], len(s), Vt.shape[0])

    print(f"Starting binary search for PSNR >= {target_psnr:.1f} dB")
    print(f"Search range: k ∈ [1, {k_max}]")

    best_k = k_max
    best_psnr = 0.0
    iteration = 0

    # Check if target is achievable with full reconstruction
    full_reconstruction = reconstruct_image(U, s, Vt, k_max)
    max_psnr = calculate_psnr(original_image, full_reconstruction)

    if max_psnr < target_psnr:
        print(
            f"Warning: Target PSNR ({target_psnr:.1f}) not achievable. Max PSNR: {max_psnr:.1f}")
        optimization_time = time.time() - start_time
        return OptimizationResult(
            optimal_k=k_max,
            achieved_psnr=max_psnr,
            target_psnr=target_psnr,
            compression_ratio=_calculate_compression_ratio(
                original_image.shape, k_max),
            iterations=1,
            optimization_time=optimization_time,
            search_history=[(k_max, max_psnr)],
            convergence_info={'status': 'target_not_achievable',
                              'max_possible_psnr': max_psnr}
        )

    # Binary search
    while k_min <= k_max and iteration < max_iterations:
        k_mid = (k_min + k_max) // 2
        iteration += 1

        # Reconstruct and calculate PSNR
        reconstructed = reconstruct_image(U, s, Vt, k_mid)
        current_psnr = calculate_psnr(original_image, reconstructed)

        search_history.append((k_mid, current_psnr))

        print(f"Iteration {iteration}: k={k_mid}, PSNR={current_psnr:.2f} dB")

        if abs(current_psnr - target_psnr) <= tolerance:
            # Found acceptable solution
            best_k = k_mid
            best_psnr = current_psnr
            break
        elif current_psnr < target_psnr:
            # Need more components
            k_min = k_mid + 1
        else:
            # Can use fewer components
            best_k = k_mid
            best_psnr = current_psnr
            k_max = k_mid - 1

    optimization_time = time.time() - start_time
    compression_ratio = _calculate_compression_ratio(
        original_image.shape, best_k)

    convergence_status = 'converged' if iteration < max_iterations else 'max_iterations_reached'

    result = OptimizationResult(
        optimal_k=best_k,
        achieved_psnr=best_psnr,
        target_psnr=target_psnr,
        compression_ratio=compression_ratio,
        iterations=iteration,
        optimization_time=optimization_time,
        search_history=search_history,
        convergence_info={'status': convergence_status,
                          'final_tolerance': abs(best_psnr - target_psnr)}
    )

    print(f"Binary search completed: k={best_k}, PSNR={best_psnr:.2f} dB, "
          f"iterations={iteration}, time={optimization_time:.3f}s")

    return result


def find_optimal_k_progressive(U: np.ndarray, s: np.ndarray, Vt: np.ndarray,
                               original_image: np.ndarray, target_psnr: float,
                               step_size: int = 1, early_stop: bool = True) -> OptimizationResult:
    """
    Find optimal k using progressive search from k=1 upwards.

    This method is more thorough but potentially slower than binary search.
    Good for understanding the PSNR progression with increasing k.

    Args:
        U (np.ndarray): Left singular vectors from SVD
        s (np.ndarray): Singular values from SVD
        Vt (np.ndarray): Right singular vectors from SVD  
        original_image (np.ndarray): Original image for PSNR calculation
        target_psnr (float): Target PSNR to achieve
        step_size (int): Step size for k increments
        early_stop (bool): Stop immediately when target is reached

    Returns:
        OptimizationResult: Optimization results and metadata
    """
    start_time = time.time()
    search_history = []

    max_k = min(U.shape[1], len(s), Vt.shape[0])
    print(f"Starting progressive search for PSNR >= {target_psnr:.1f} dB")
    print(f"Max k: {max_k}, step size: {step_size}")

    best_k = max_k
    best_psnr = 0.0
    iteration = 0

    for k in range(1, max_k + 1, step_size):
        iteration += 1

        # Reconstruct and calculate PSNR
        reconstructed = reconstruct_image(U, s, Vt, k)
        current_psnr = calculate_psnr(original_image, reconstructed)

        search_history.append((k, current_psnr))

        if iteration % 10 == 0 or k <= 10:  # Print progress
            print(f"k={k}, PSNR={current_psnr:.2f} dB")

        if current_psnr >= target_psnr:
            best_k = k
            best_psnr = current_psnr
            if early_stop:
                print(f"Target achieved early at k={k}")
                break
        else:
            best_k = k
            best_psnr = current_psnr

    # If step_size > 1, refine around the found k
    if step_size > 1 and best_k > step_size:
        print(f"Refining search around k={best_k}")
        refine_start = max(1, best_k - step_size + 1)
        refine_end = min(max_k + 1, best_k + step_size)

        for k in range(refine_start, refine_end):
            if k in [h[0] for h in search_history]:  # Skip already evaluated
                continue

            iteration += 1
            reconstructed = reconstruct_image(U, s, Vt, k)
            current_psnr = calculate_psnr(original_image, reconstructed)

            search_history.append((k, current_psnr))

            if current_psnr >= target_psnr and k < best_k:
                best_k = k
                best_psnr = current_psnr

    optimization_time = time.time() - start_time
    compression_ratio = _calculate_compression_ratio(
        original_image.shape, best_k)

    # Sort search history by k
    search_history.sort(key=lambda x: x[0])

    convergence_info = {
        'status': 'completed',
        'target_achieved': best_psnr >= target_psnr,
        'explored_k_values': len(search_history)
    }

    result = OptimizationResult(
        optimal_k=best_k,
        achieved_psnr=best_psnr,
        target_psnr=target_psnr,
        compression_ratio=compression_ratio,
        iterations=iteration,
        optimization_time=optimization_time,
        search_history=search_history,
        convergence_info=convergence_info
    )

    print(f"Progressive search completed: k={best_k}, PSNR={best_psnr:.2f} dB, "
          f"iterations={iteration}, time={optimization_time:.3f}s")

    return result


def energy_ratio_method(s: np.ndarray, target_energy_ratio: float = 0.95) -> int:
    """
    Find k based on cumulative energy ratio of singular values.

    This is a heuristic method that doesn't require image reconstruction,
    making it very fast but potentially less accurate for PSNR targets.

    Args:
        s (np.ndarray): Singular values in descending order
        target_energy_ratio (float): Target ratio of energy to preserve

    Returns:
        int: Estimated optimal k value
    """
    if not 0 < target_energy_ratio <= 1:
        raise ValueError("target_energy_ratio must be between 0 and 1")

    cumulative_energy = get_cumulative_energy(s)

    # Find first k where cumulative energy >= target
    k_indices = np.where(cumulative_energy >= target_energy_ratio)[0]

    if len(k_indices) == 0:
        # Target energy ratio not achievable
        return len(s)

    optimal_k = k_indices[0] + 1  # +1 because of 0-indexing

    print(
        f"Energy ratio method: k={optimal_k} for {target_energy_ratio:.1%} energy preservation")
    print(f"Actual energy ratio: {cumulative_energy[optimal_k-1]:.3f}")

    return optimal_k


def find_k_with_constraints(U: np.ndarray, s: np.ndarray, Vt: np.ndarray,
                            original_image: np.ndarray,
                            min_psnr: float, max_compression_ratio: Optional[float] = None,
                            min_ssim: Optional[float] = None) -> OptimizationResult:
    """
    Find optimal k satisfying multiple constraints.

    Args:
        U, s, Vt: SVD components
        original_image: Original image for quality calculation
        min_psnr: Minimum required PSNR
        max_compression_ratio: Maximum allowed compression ratio
        min_ssim: Minimum required SSIM

    Returns:
        OptimizationResult: Optimization results
    """
    start_time = time.time()
    search_history = []
    max_k = min(U.shape[1], len(s), Vt.shape[0])

    print(f"Searching with constraints: PSNR >= {min_psnr}, ", end="")
    if max_compression_ratio:
        print(f"CR <= {max_compression_ratio:.1f}, ", end="")
    if min_ssim:
        print(f"SSIM >= {min_ssim:.2f}")
    else:
        print()

    best_k = max_k
    best_metrics = None

    # Use binary search as base, then check constraints
    binary_result = find_optimal_k_binary_search(
        U, s, Vt, original_image, min_psnr)

    # Check if binary search result satisfies all constraints
    k_candidate = binary_result.optimal_k

    for k in range(k_candidate, max_k + 1):
        reconstructed = reconstruct_image(U, s, Vt, k)
        metrics = evaluate_reconstruction_quality(
            original_image, reconstructed)
        compression_ratio = _calculate_compression_ratio(
            original_image.shape, k)

        search_history.append((k, metrics.psnr))

        # Check all constraints
        satisfies_psnr = metrics.psnr >= min_psnr
        satisfies_cr = max_compression_ratio is None or compression_ratio <= max_compression_ratio
        satisfies_ssim = min_ssim is None or metrics.ssim >= min_ssim

        if satisfies_psnr and satisfies_cr and satisfies_ssim:
            best_k = k
            best_metrics = metrics
            break

    if best_metrics is None:
        # No solution found, use the best available
        reconstructed = reconstruct_image(U, s, Vt, best_k)
        best_metrics = evaluate_reconstruction_quality(
            original_image, reconstructed)

    optimization_time = time.time() - start_time
    compression_ratio = _calculate_compression_ratio(
        original_image.shape, best_k)

    convergence_info = {
        'status': 'constraints_satisfied' if best_k < max_k else 'no_solution_found',
        'checked_constraints': {
            'min_psnr': min_psnr,
            'max_compression_ratio': max_compression_ratio,
            'min_ssim': min_ssim
        },
        'final_metrics': {
            'psnr': best_metrics.psnr,
            'ssim': best_metrics.ssim,
            'compression_ratio': compression_ratio
        }
    }

    return OptimizationResult(
        optimal_k=best_k,
        achieved_psnr=best_metrics.psnr,
        target_psnr=min_psnr,
        compression_ratio=compression_ratio,
        iterations=len(search_history),
        optimization_time=optimization_time,
        search_history=search_history,
        convergence_info=convergence_info
    )


def adaptive_step_search(U: np.ndarray, s: np.ndarray, Vt: np.ndarray,
                         original_image: np.ndarray, target_psnr: float,
                         initial_step: int = 10) -> OptimizationResult:
    """
    Adaptive step size search that starts with large steps and refines.

    Args:
        U, s, Vt: SVD components
        original_image: Original image
        target_psnr: Target PSNR value
        initial_step: Initial step size

    Returns:
        OptimizationResult: Optimization results
    """
    start_time = time.time()
    search_history = []
    max_k = min(U.shape[1], len(s), Vt.shape[0])

    print(f"Adaptive step search for PSNR >= {target_psnr:.1f} dB")

    # Phase 1: Coarse search with large steps
    step = initial_step
    k = step
    prev_psnr = 0

    while k <= max_k:
        reconstructed = reconstruct_image(U, s, Vt, k)
        current_psnr = calculate_psnr(original_image, reconstructed)
        search_history.append((k, current_psnr))

        if current_psnr >= target_psnr:
            # Found region, now refine
            break

        prev_psnr = current_psnr
        k += step

    # Phase 2: Fine search in the identified region
    if k > max_k:
        k = max_k

    search_start = max(1, k - step)
    search_end = min(max_k, k + step)

    best_k = k
    best_psnr = current_psnr

    for k_fine in range(search_start, search_end + 1):
        if k_fine in [h[0] for h in search_history]:
            continue

        reconstructed = reconstruct_image(U, s, Vt, k_fine)
        fine_psnr = calculate_psnr(original_image, reconstructed)
        search_history.append((k_fine, fine_psnr))

        if fine_psnr >= target_psnr and k_fine < best_k:
            best_k = k_fine
            best_psnr = fine_psnr

    optimization_time = time.time() - start_time
    compression_ratio = _calculate_compression_ratio(
        original_image.shape, best_k)

    result = OptimizationResult(
        optimal_k=best_k,
        achieved_psnr=best_psnr,
        target_psnr=target_psnr,
        compression_ratio=compression_ratio,
        iterations=len(search_history),
        optimization_time=optimization_time,
        search_history=sorted(search_history, key=lambda x: x[0]),
        convergence_info={'status': 'completed', 'method': 'adaptive_step'}
    )

    print(f"Adaptive search completed: k={best_k}, PSNR={best_psnr:.2f} dB")
    return result


def compare_optimization_methods(U: np.ndarray, s: np.ndarray, Vt: np.ndarray,
                                 original_image: np.ndarray, target_psnr: float) -> Dict[str, OptimizationResult]:
    """
    Compare different optimization methods for finding optimal k.

    Args:
        U, s, Vt: SVD components
        original_image: Original image
        target_psnr: Target PSNR value

    Returns:
        dict: Results from different optimization methods
    """
    print(
        f"\n=== Comparing Optimization Methods for PSNR >= {target_psnr:.1f} dB ===\n")

    methods = {
        'binary_search': lambda: find_optimal_k_binary_search(U, s, Vt, original_image, target_psnr),
        'progressive': lambda: find_optimal_k_progressive(U, s, Vt, original_image, target_psnr, step_size=5),
        'adaptive_step': lambda: adaptive_step_search(U, s, Vt, original_image, target_psnr)
    }

    results = {}

    for method_name, method_func in methods.items():
        print(f"\n--- Running {method_name.replace('_', ' ').title()} ---")
        try:
            result = method_func()
            results[method_name] = result

            print(f"✓ {method_name}: k={result.optimal_k}, PSNR={result.achieved_psnr:.2f} dB, "
                  f"time={result.optimization_time:.3f}s, iterations={result.iterations}")
        except Exception as e:
            print(f"✗ {method_name} failed: {e}")

    # Print comparison summary
    if results:
        print(f"\n=== Optimization Methods Comparison ===")
        print(
            f"{'Method':<15} {'k':<5} {'PSNR':<8} {'Time':<8} {'Iterations':<10} {'Ratio':<8}")
        print("-" * 60)

        for method_name, result in results.items():
            print(f"{method_name:<15} {result.optimal_k:<5} {result.achieved_psnr:<8.2f} "
                  f"{result.optimization_time:<8.3f} {result.iterations:<10} {result.compression_ratio:<8.2f}")

    return results


def _calculate_compression_ratio(image_shape: Tuple[int, int], k: int) -> float:
    """
    Helper function to calculate compression ratio.

    Args:
        image_shape: (height, width) of original image
        k: Number of components used

    Returns:
        float: Compression ratio
    """
    height, width = image_shape
    original_size = height * width
    compressed_size = k * (height + width + 1)

    if compressed_size == 0:
        return float('inf')

    return original_size / compressed_size


def estimate_k_from_target_ratio(image_shape: Tuple[int, int], target_ratio: float) -> int:
    """
    Estimate k value needed to achieve target compression ratio.

    Args:
        image_shape: (height, width) of image
        target_ratio: Target compression ratio

    Returns:
        int: Estimated k value
    """
    height, width = image_shape
    original_size = height * width

    # compressed_size = k * (height + width + 1)
    # target_ratio = original_size / compressed_size
    # k = original_size / (target_ratio * (height + width + 1))

    k = original_size / (target_ratio * (height + width + 1))
    return max(1, int(np.round(k)))


def find_pareto_optimal_solutions(U: np.ndarray, s: np.ndarray, Vt: np.ndarray,
                                  original_image: np.ndarray,
                                  k_range: Optional[Tuple[int, int]] = None) -> List[Tuple[int, float, float]]:
    """
    Find Pareto optimal solutions in the compression ratio vs quality trade-off.

    Args:
        U, s, Vt: SVD components
        original_image: Original image
        k_range: Optional range of k values to explore

    Returns:
        list: List of (k, psnr, compression_ratio) tuples on Pareto frontier
    """
    max_k = min(U.shape[1], len(s), Vt.shape[0])

    if k_range is None:
        k_start, k_end = 1, max_k
    else:
        k_start, k_end = k_range
        k_end = min(k_end, max_k)

    print(f"Finding Pareto optimal solutions for k ∈ [{k_start}, {k_end}]")

    solutions = []

    # Sample k values (use logarithmic spacing for efficiency)
    if k_end - k_start > 50:
        k_values = np.unique(np.logspace(
            np.log10(k_start), np.log10(k_end), 50).astype(int))
    else:
        k_values = range(k_start, k_end + 1)

    for k in k_values:
        reconstructed = reconstruct_image(U, s, Vt, k)
        psnr = calculate_psnr(original_image, reconstructed)
        compression_ratio = _calculate_compression_ratio(
            original_image.shape, k)

        solutions.append((k, psnr, compression_ratio))

    # Find Pareto optimal solutions
    pareto_solutions = []
    solutions.sort(key=lambda x: x[2])  # Sort by compression ratio

    max_psnr_so_far = -float('inf')

    for solution in solutions:
        k, psnr, cr = solution
        if psnr > max_psnr_so_far:
            pareto_solutions.append(solution)
            max_psnr_so_far = psnr

    print(f"Found {len(pareto_solutions)} Pareto optimal solutions")

    return pareto_solutions


def recommend_k_for_application(image_shape: Tuple[int, int], s: np.ndarray,
                                application_type: str = 'general') -> Dict[str, int]:
    """
    Recommend k values for different application scenarios.

    Args:
        image_shape: Shape of the image
        s: Singular values
        application_type: Type of application ('general', 'web', 'archive', 'preview')

    Returns:
        dict: Recommended k values for different quality levels
    """
    max_k = len(s)
    height, width = image_shape

    recommendations = {}

    if application_type == 'web':
        # Web applications prioritize smaller file sizes
        recommendations.update({
            'thumbnail': max(1, max_k // 20),
            'preview': max(1, max_k // 10),
            'standard': max(1, max_k // 5),
            'high_quality': max(1, max_k // 3)
        })

    elif application_type == 'archive':
        # Archive applications prioritize quality
        recommendations.update({
            'compressed_backup': max(1, max_k // 3),
            'standard_archive': max(1, max_k // 2),
            'high_fidelity': max(1, int(max_k * 0.8)),
            'lossless_equivalent': max_k
        })

    elif application_type == 'preview':
        # Preview applications need fast loading
        recommendations.update({
            'ultra_fast': max(1, max_k // 50),
            'fast_preview': max(1, max_k // 20),
            'balanced_preview': max(1, max_k // 10),
            'detailed_preview': max(1, max_k // 5)
        })

    else:  # 'general'
        # General purpose recommendations based on energy
        cumulative_energy = get_cumulative_energy(s)

        # Find k for different energy ratios
        energy_thresholds = [0.5, 0.8, 0.9, 0.95, 0.99]
        quality_names = ['low', 'medium', 'good', 'high', 'excellent']

        for threshold, name in zip(energy_thresholds, quality_names):
            k = np.argmax(cumulative_energy >= threshold) + 1
            # threshold not reached even with k=1
            if cumulative_energy[0] < threshold:
                k = len(s)
            recommendations[name] = k

    # Ensure all recommendations are valid
    for key in recommendations:
        recommendations[key] = max(1, min(recommendations[key], max_k))

    print(f"K recommendations for {application_type} application:")
    for quality, k in recommendations.items():
        cr = _calculate_compression_ratio(image_shape, k)
        print(f"  {quality}: k={k} (CR={cr:.1f})")

    return recommendations
