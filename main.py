from src import *
import matplotlib.pyplot as plt

import os
os.makedirs("results", exist_ok=True)

# Load and preprocess image
image = load_grayscale_image("data/dog.jpg")
image = normalize_image(image)

# Perform SVD
U, s, Vt = perform_svd_decomposition(image)

# Find optimal k for 30 dB PSNR
result = find_optimal_k_binary_search(U, s, Vt, image, target_psnr=30.0)

# Create comprehensive report
results = compress_with_k_values(image, [1, 5, 10, 20, result.optimal_k])
fig = create_compression_report(image, results, target_psnr=30.0)

fig.savefig("results/compression_report.png", dpi=300, bbox_inches="tight")

# plotting and visualization

# Save singular values plot
fig_sv = plot_singular_values(s)
fig_sv.savefig("results/singular_values.png")

# Extract PSNR and compression ratio values for metrics plot
k_values = [result.k for result in results]
psnr_values = [result.psnr for result in results]
compression_ratios = [result.compression_ratio for result in results]

# Save compression metrics
fig_metrics = plot_compression_metrics(
    k_values, psnr_values, compression_ratios)
fig_metrics.savefig("results/compression_metrics.png")

# Save compressed images with different k values
for result in results:
    compressed_img = result.reconstructed_image
    plt.imsave(
        f"results/compressed_k{result.k}.jpg", compressed_img, cmap='gray')

plt.show()
