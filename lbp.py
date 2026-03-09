import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern

def apply_lbp_texture_description(image_path, radius=1, n_points=8):
    """
    Apply Local Binary Pattern (LBP) for texture description
    
    Args:
        image_path: Path to the input image
        radius: Radius of the circular neighborhood (default=1 for 8 neighbors)
        n_points: Number of points to sample on the circle (default=8)
    
    Returns:
        lbp_image: LBP pattern image
        lbp_hist: LBP histogram
        gray_image: Grayscale version of original image
    """
    # Load image and convert to grayscale
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply LBP
    lbp_image = local_binary_pattern(gray_image, n_points, radius, method='uniform')
    
    # Calculate LBP histogram
    n_bins = n_points + 2  # For uniform LBP
    lbp_hist, _ = np.histogram(lbp_image.ravel(), bins=n_bins, range=(0, n_bins))
    
    # Normalize histogram
    lbp_hist = lbp_hist.astype(float)
    lbp_hist /= (lbp_hist.sum() + 1e-7)  # Avoid division by zero
    
    return lbp_image, lbp_hist, gray_image

def visualize_results(gray_image, lbp_image, lbp_hist):
    """
    Visualize the original grayscale image, LBP image, and histogram
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original grayscale image
    axes[0].imshow(gray_image, cmap='gray')
    axes[0].set_title('Original Grayscale Image')
    axes[0].axis('off')
    
    # LBP image
    axes[1].imshow(lbp_image, cmap='gray')
    axes[1].set_title('LBP Pattern Image')
    axes[1].axis('off')
    
    # LBP histogram
    axes[2].bar(range(len(lbp_hist)), lbp_hist)
    axes[2].set_title('LBP Histogram')
    axes[2].set_xlabel('LBP Pattern')
    axes[2].set_ylabel('Frequency')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def main():
    # Apply LBP to nature.png
    image_path = 'nature.png'
    
    try:
        # Apply LBP with 8 neighbors (radius=1, n_points=8)
        lbp_image, lbp_hist, gray_image = apply_lbp_texture_description(
            image_path, radius=1, n_points=8
        )
        
        # Print histogram information
        print("LBP Texture Description Results:")
        print(f"Image shape: {gray_image.shape}")
        print(f"LBP histogram shape: {lbp_hist.shape}")
        print(f"LBP histogram sum: {lbp_hist.sum():.6f}")
        print(f"Non-zero histogram bins: {np.count_nonzero(lbp_hist)}")
        
        # Display results
        visualize_results(gray_image, lbp_image, lbp_hist)
        
        # Save LBP image
        cv2.imwrite('lbp_result.png', lbp_image.astype(np.uint8))
        print("LBP image saved as 'lbp_result.png'")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()