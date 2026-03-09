import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern
from skimage.metrics import structural_similarity as ssim
import os

def apply_lbp(image, radius=1, n_points=8):
    """Apply LBP to an image and return the pattern and histogram"""
    lbp_image = local_binary_pattern(image, n_points, radius, method='uniform')
    n_bins = n_points + 2
    lbp_hist, _ = np.histogram(lbp_image.ravel(), bins=n_bins, range=(0, n_bins))
    lbp_hist = lbp_hist.astype(float)
    lbp_hist /= (lbp_hist.sum() + 1e-7)
    return lbp_image, lbp_hist

def modify_contrast(image, alpha):
    """Modify image contrast: alpha > 1 increases contrast, alpha < 1 decreases contrast"""
    return np.clip(alpha * image, 0, 255).astype(np.uint8)

def modify_brightness(image, beta):
    """Modify image brightness: beta > 0 increases brightness, beta < 0 decreases brightness"""
    return np.clip(image.astype(np.int16) + beta, 0, 255).astype(np.uint8)

def rotate_image(image, angle):
    """Rotate image by specified angle"""
    height, width = image.shape
    center = (width // 2, height // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, rotation_matrix, (width, height))

def calculate_histogram_similarity(hist1, hist2):
    """Calculate similarity between two histograms using correlation"""
    return cv2.compareHist(hist1.astype(np.float32), hist2.astype(np.float32), cv2.HISTCMP_CORREL)

def evaluate_robustness():
    """Evaluate LBP robustness against various transformations"""
    
    # Load original image
    original = cv2.imread('nature.png')
    if original is None:
        raise ValueError("Could not load nature.png")
    
    gray_original = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    
    # Apply LBP to original image
    lbp_original, hist_original = apply_lbp(gray_original)
    
    print("LBP Robustness Evaluation")
    print("=" * 50)
    print(f"Original image shape: {gray_original.shape}")
    print(f"Original LBP histogram shape: {hist_original.shape}")
    print()
    
    # Test contrast variations
    print("1. CONTRAST VARIATIONS")
    print("-" * 30)
    contrast_levels = [0.5, 1.5, 2.0]  # Low, medium, high contrast
    contrast_labels = ['Low (0.5x)', 'Medium (1.5x)', 'High (2.0x)']
    
    contrast_similarities = []
    
    for i, (alpha, label) in enumerate(zip(contrast_levels, contrast_labels)):
        modified = modify_contrast(gray_original, alpha)
        lbp_modified, hist_modified = apply_lbp(modified)
        similarity = calculate_histogram_similarity(hist_original, hist_modified)
        contrast_similarities.append(similarity)
        print(f"{label}: Histogram similarity = {similarity:.4f}")
    
    print()
    
    # Test brightness variations
    print("2. BRIGHTNESS VARIATIONS")
    print("-" * 30)
    brightness_levels = [-50, 50, 100]  # Dark, medium bright, very bright
    brightness_labels = ['Dark (-50)', 'Bright (+50)', 'Very Bright (+100)']
    
    brightness_similarities = []
    
    for i, (beta, label) in enumerate(zip(brightness_levels, brightness_labels)):
        modified = modify_brightness(gray_original, beta)
        lbp_modified, hist_modified = apply_lbp(modified)
        similarity = calculate_histogram_similarity(hist_original, hist_modified)
        brightness_similarities.append(similarity)
        print(f"{label}: Histogram similarity = {similarity:.4f}")
    
    print()
    
    # Test rotation variations
    print("3. ROTATION VARIATIONS")
    print("-" * 30)
    rotation_angles = [90, 180, 270]
    rotation_labels = ['90°', '180°', '270°']
    
    rotation_similarities = []
    
    for i, (angle, label) in enumerate(zip(rotation_angles, rotation_labels)):
        modified = rotate_image(gray_original, angle)
        lbp_modified, hist_modified = apply_lbp(modified)
        similarity = calculate_histogram_similarity(hist_original, hist_modified)
        rotation_similarities.append(similarity)
        print(f"{label}: Histogram similarity = {similarity:.4f}")
    
    print()
    
    # Summary statistics
    print("4. ROBUSTNESS SUMMARY")
    print("-" * 30)
    print(f"Contrast robustness (avg similarity): {np.mean(contrast_similarities):.4f}")
    print(f"Brightness robustness (avg similarity): {np.mean(brightness_similarities):.4f}")
    print(f"Rotation robustness (avg similarity): {np.mean(rotation_similarities):.4f}")
    print()
    
    # Visualization
    visualize_robustness_results(gray_original, lbp_original, hist_original,
                                contrast_levels, brightness_levels, rotation_angles)
    
    return {
        'contrast': contrast_similarities,
        'brightness': brightness_similarities,
        'rotation': rotation_similarities
    }

def visualize_robustness_results(original_gray, lbp_original, hist_original,
                                contrast_levels, brightness_levels, rotation_angles):
    """Visualize the robustness evaluation results"""
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle('LBP Robustness Evaluation', fontsize=16)
    
    # Original images
    axes[0, 0].imshow(original_gray, cmap='gray')
    axes[0, 0].set_title('Original Grayscale')
    axes[0, 0].axis('off')
    
    axes[1, 0].imshow(lbp_original, cmap='gray')
    axes[1, 0].set_title('Original LBP')
    axes[1, 0].axis('off')
    
    axes[2, 0].bar(range(len(hist_original)), hist_original)
    axes[2, 0].set_title('Original Histogram')
    axes[2, 0].set_xlabel('LBP Pattern')
    axes[2, 0].set_ylabel('Frequency')
    
    # Contrast variations
    for i, alpha in enumerate(contrast_levels):
        modified = modify_contrast(original_gray, alpha)
        lbp_modified, hist_modified = apply_lbp(modified)
        similarity = calculate_histogram_similarity(hist_original, hist_modified)
        
        axes[0, i+1].imshow(modified, cmap='gray')
        axes[0, i+1].set_title(f'Contrast {alpha}x')
        axes[0, i+1].axis('off')
        
        axes[1, i+1].imshow(lbp_modified, cmap='gray')
        axes[1, i+1].set_title(f'LBP (sim={similarity:.3f})')
        axes[1, i+1].axis('off')
        
        axes[2, i+1].bar(range(len(hist_modified)), hist_modified)
        axes[2, i+1].set_title(f'Histogram')
        axes[2, i+1].set_xlabel('LBP Pattern')
        axes[2, i+1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('lbp_robustness_contrast.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Create separate figure for brightness and rotation
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('LBP Robustness: Brightness & Rotation', fontsize=16)
    
    # Brightness variations
    brightness_levels = [-50, 50, 100]
    for i, beta in enumerate(brightness_levels):
        modified = modify_brightness(original_gray, beta)
        lbp_modified, hist_modified = apply_lbp(modified)
        similarity = calculate_histogram_similarity(hist_original, hist_modified)
        
        axes[0, i+1].imshow(modified, cmap='gray')
        axes[0, i+1].set_title(f'Brightness {beta:+d}')
        axes[0, i+1].axis('off')
        
        axes[1, i+1].bar(range(len(hist_modified)), hist_modified)
        axes[1, i+1].set_title(f'Histogram (sim={similarity:.3f})')
        axes[1, i+1].set_xlabel('LBP Pattern')
        axes[1, i+1].set_ylabel('Frequency')
    
    # Rotation variations
    rotation_angles = [90, 180, 270]
    for i, angle in enumerate(rotation_angles):
        modified = rotate_image(original_gray, angle)
        lbp_modified, hist_modified = apply_lbp(modified)
        similarity = calculate_histogram_similarity(hist_original, hist_modified)
        
        axes[0, i+1].imshow(modified, cmap='gray')
        axes[0, i+1].set_title(f'Rotation {angle}°')
        axes[0, i+1].axis('off')
        
        axes[1, i+1].bar(range(len(hist_modified)), hist_modified)
        axes[1, i+1].set_title(f'Histogram (sim={similarity:.3f})')
        axes[1, i+1].set_xlabel('LBP Pattern')
        axes[1, i+1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('lbp_robustness_brightness_rotation.png', dpi=150, bbox_inches='tight')
    plt.show()

def analyze_robustness(results):
    """Analyze and provide conclusions about LBP robustness"""
    print("\n" + "=" * 50)
    print("ROBUSTNESS ANALYSIS & CONCLUSIONS")
    print("=" * 50)
    
    contrast_avg = np.mean(results['contrast'])
    brightness_avg = np.mean(results['brightness'])
    rotation_avg = np.mean(results['rotation'])
    
    print(f"\nContrast Robustness: {contrast_avg:.4f}")
    if contrast_avg > 0.9:
        print("✅ LBP is HIGHLY robust to contrast variations")
    elif contrast_avg > 0.7:
        print("⚠️  LBP is MODERATELY robust to contrast variations")
    else:
        print("❌ LBP is NOT robust to contrast variations")
    
    print(f"\nBrightness Robustness: {brightness_avg:.4f}")
    if brightness_avg > 0.9:
        print("✅ LBP is HIGHLY robust to brightness variations")
    elif brightness_avg > 0.7:
        print("⚠️  LBP is MODERATELY robust to brightness variations")
    else:
        print("❌ LBP is NOT robust to brightness variations")
    
    print(f"\nRotation Robustness: {rotation_avg:.4f}")
    if rotation_avg > 0.9:
        print("✅ LBP is HIGHLY robust to rotation variations")
    elif rotation_avg > 0.7:
        print("⚠️  LBP is MODERATELY robust to rotation variations")
    else:
        print("❌ LBP is NOT robust to rotation variations")
    
    print("\n" + "-" * 50)
    print("TECHNICAL EXPLANATION:")
    print("-" * 50)
    print("• LBP uses pixel intensity comparisons (center vs neighbors)")
    print("• This makes it inherently robust to monotonic intensity changes")
    print("• Contrast stretching scales all pixels but preserves relative order")
    print("• Brightness shifts add constant values but preserve comparisons")
    print("• Uniform LBP method provides rotation invariance")
    print("• However, extreme changes may affect threshold comparisons")

def main():
    """Main function to run LBP robustness evaluation"""
    try:
        results = evaluate_robustness()
        analyze_robustness(results)
        
        print(f"\nVisualization files saved:")
        print(f"• lbp_robustness_contrast.png")
        print(f"• lbp_robustness_brightness_rotation.png")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()