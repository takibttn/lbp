import cv2
import numpy as np
import os
import glob
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from skimage.feature import hog, local_binary_pattern
import matplotlib.pyplot as plt
import seaborn as sns
import time
from tqdm import tqdm

class ImageClassificationSystem:
    def __init__(self, dataset_path="Dataset"):
        self.dataset_path = dataset_path
        self.classes = ['city', 'face', 'green', 'office', 'sea']
        self.le = LabelEncoder()
        self.scaler = StandardScaler()
        
        # Fixed hyperparameters
        self.folds = 5
        self.svm_kernel = 'rbf'  # Can be 'rbf' or 'sigmoid'
        self.random_state = 42
        
        # Descriptor parameters
        self.lbp_radius = 1
        self.lbp_n_points = 8
        self.hog_pixels_per_cell = (8, 8)
        self.hog_cells_per_block = (2, 2)
        
    def load_dataset(self):
        """Load images and labels from dataset directory"""
        X = []
        y = []
        
        print("Loading dataset...")
        
        # Load training data
        train_path = os.path.join(self.dataset_path, "train")
        for class_name in self.classes:
            class_path = os.path.join(train_path, class_name)
            if os.path.exists(class_path):
                image_files = glob.glob(os.path.join(class_path, "*.jpg")) + \
                             glob.glob(os.path.join(class_path, "*.JPG")) + \
                             glob.glob(os.path.join(class_path, "*.png"))
                
                print(f"Loading {len(image_files)} images from {class_name}")
                for img_path in tqdm(image_files, desc=f"Processing {class_name}"):
                    img = cv2.imread(img_path)
                    if img is not None:
                        X.append(img)
                        y.append(class_name)
        
        print(f"Total images loaded: {len(X)}")
        return X, y
    
    def extract_lbp_features_rgb(self, image):
        """Extract LBP features from RGB channels and concatenate"""
        # Resize to standard size for consistency
        target_size = (128, 128)
        image_resized = cv2.resize(image, target_size)
        
        if len(image_resized.shape) == 3:
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
            features = []
            
            # Extract LBP from each channel
            for channel in range(3):
                lbp = local_binary_pattern(image_rgb[:, :, channel], 
                                         self.lbp_n_points, 
                                         self.lbp_radius, 
                                         method='uniform')
                # Calculate histogram
                n_bins = self.lbp_n_points + 2
                hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
                # Normalize
                hist = hist.astype(float)
                hist /= (hist.sum() + 1e-7)
                features.extend(hist)
            
            return np.array(features)
        else:
            # For grayscale images
            lbp = local_binary_pattern(image_resized, self.lbp_n_points, self.lbp_radius, method='uniform')
            n_bins = self.lbp_n_points + 2
            hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
            hist = hist.astype(float)
            hist /= (hist.sum() + 1e-7)
            return hist
    
    def extract_hog_features(self, image):
        """Extract HOG features from image"""
        if len(image.shape) == 3:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Resize to a standard size to ensure consistent feature dimensions
        target_size = (128, 128)
        gray_resized = cv2.resize(gray, target_size)
        
        # Extract HOG features
        features = hog(gray_resized, 
                      pixels_per_cell=self.hog_pixels_per_cell,
                      cells_per_block=self.hog_cells_per_block,
                      block_norm='L2-Hys',
                      visualize=False,
                      feature_vector=True)
        
        return features
    
    def extract_features(self, X, method='lbp'):
        """Extract features using specified method"""
        print(f"Extracting {method.upper()} features...")
        features = []
        
        for img in tqdm(X, desc=f"Extracting {method.upper()}"):
            if method == 'lbp':
                feat = self.extract_lbp_features_rgb(img)
            elif method == 'hog':
                feat = self.extract_hog_features(img)
            else:
                raise ValueError("Method must be 'lbp' or 'hog'")
            
            features.append(feat)
        
        # Convert to numpy array and check for consistent shapes
        features_array = np.array(features)
        print(f"Feature shape: {features_array.shape}")
        
        return features_array
    
    def train_and_evaluate(self, X, y, method='lbp'):
        """Train SVM and evaluate using cross-validation"""
        print(f"\n{'='*50}")
        print(f"Training and evaluating {method.upper()} + SVM")
        print(f"{'='*50}")
        
        # Extract features
        features = self.extract_features(X, method)
        print(f"Feature shape: {features.shape}")
        
        # Encode labels
        y_encoded = self.le.fit_transform(y)
        
        # Standardize features
        features_scaled = self.scaler.fit_transform(features)
        
        # Create SVM classifier
        svm = SVC(kernel=self.svm_kernel, random_state=self.random_state)
        
        # Perform cross-validation
        print(f"Performing {self.folds}-fold cross-validation...")
        cv = StratifiedKFold(n_splits=self.folds, shuffle=True, random_state=self.random_state)
        
        start_time = time.time()
        cv_scores = cross_val_score(svm, features_scaled, y_encoded, cv=cv, scoring='accuracy')
        cv_time = time.time() - start_time
        
        print(f"Cross-validation scores: {cv_scores}")
        print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        print(f"Cross-validation time: {cv_time:.2f} seconds")
        
        # Train on full dataset for final evaluation
        print("Training on full dataset...")
        start_time = time.time()
        svm.fit(features_scaled, y_encoded)
        train_time = time.time() - start_time
        print(f"Training time: {train_time:.2f} seconds")
        
        return {
            'cv_scores': cv_scores,
            'mean_accuracy': cv_scores.mean(),
            'std_accuracy': cv_scores.std(),
            'cv_time': cv_time,
            'train_time': train_time,
            'svm_model': svm,
            'features': features_scaled,
            'labels': y_encoded
        }
    
    def evaluate_on_test_set(self, svm_model, method='lbp'):
        """Evaluate trained model on test set"""
        print(f"\n{'='*50}")
        print(f"Evaluating {method.upper()} + SVM on test set")
        print(f"{'='*50}")
        
        # Load test data
        X_test = []
        y_test = []
        
        test_path = os.path.join(self.dataset_path, "test")
        for class_name in self.classes:
            class_path = os.path.join(test_path, class_name)
            if os.path.exists(class_path):
                image_files = glob.glob(os.path.join(class_path, "*.jpg")) + \
                             glob.glob(os.path.join(class_path, "*.JPG")) + \
                             glob.glob(os.path.join(class_path, "*.png"))
                
                for img_path in image_files:
                    img = cv2.imread(img_path)
                    if img is not None:
                        X_test.append(img)
                        y_test.append(class_name)
        
        print(f"Test set size: {len(X_test)}")
        
        # Extract features
        test_features = self.extract_features(X_test, method)
        test_features_scaled = self.scaler.transform(test_features)
        
        # Predict
        y_pred = svm_model.predict(test_features_scaled)
        y_test_encoded = self.le.transform(y_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test_encoded, y_pred)
        
        print(f"Test accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test_encoded, y_pred, 
                                  target_names=self.classes, 
                                  zero_division=0))
        
        # Create confusion matrix
        cm = confusion_matrix(y_test_encoded, y_pred)
        
        return {
            'accuracy': accuracy,
            'classification_report': classification_report(y_test_encoded, y_pred, 
                                                        target_names=self.classes, 
                                                        zero_division=0, 
                                                        output_dict=True),
            'confusion_matrix': cm,
            'y_true': y_test_encoded,
            'y_pred': y_pred
        }
    
    def compare_methods(self):
        """Compare LBP+SVM vs HOG+SVM"""
        print("Starting Image Classification Comparison")
        print("="*60)
        
        # Load dataset
        X, y = self.load_dataset()
        
        if len(X) == 0:
            print("No images found in dataset!")
            return
        
        # Train and evaluate LBP
        lbp_results = self.train_and_evaluate(X, y, method='lbp')
        lbp_test_results = self.evaluate_on_test_set(lbp_results['svm_model'], method='lbp')
        
        # Train and evaluate HOG
        hog_results = self.train_and_evaluate(X, y, method='hog')
        hog_test_results = self.evaluate_on_test_set(hog_results['svm_model'], method='hog')
        
        # Print comparison
        print(f"\n{'='*60}")
        print("COMPARISON SUMMARY")
        print(f"{'='*60}")
        print(f"{'Method':<10} {'CV Acc':<10} {'Test Acc':<10} {'CV Time':<10} {'Train Time':<10}")
        print("-" * 60)
        print(f"{'LBP':<10} {lbp_results['mean_accuracy']:.4f}    {lbp_test_results['accuracy']:.4f}    {lbp_results['cv_time']:.2f}s     {lbp_results['train_time']:.2f}s")
        print(f"{'HOG':<10} {hog_results['mean_accuracy']:.4f}    {hog_test_results['accuracy']:.4f}    {hog_results['cv_time']:.2f}s     {hog_results['train_time']:.2f}s")
        
        # Determine winner
        if lbp_test_results['accuracy'] > hog_test_results['accuracy']:
            winner = "LBP+SVM"
            winner_acc = lbp_test_results['accuracy']
        else:
            winner = "HOG+SVM"
            winner_acc = hog_test_results['accuracy']
        
        print(f"\n🏆 Winner: {winner} with {winner_acc:.4f} test accuracy")
        
        # Visualize results
        self.visualize_results(lbp_results, lbp_test_results, hog_results, hog_test_results)
        
        return {
            'lbp': {'cv': lbp_results, 'test': lbp_test_results},
            'hog': {'cv': hog_results, 'test': hog_test_results},
            'winner': winner
        }
    
    def visualize_results(self, lbp_cv, lbp_test, hog_cv, hog_test):
        """Create visualizations for results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Image Classification Results Comparison', fontsize=16)
        
        # Cross-validation scores
        axes[0, 0].bar(['LBP', 'HOG'], 
                      [lbp_cv['mean_accuracy'], hog_cv['mean_accuracy']],
                      yerr=[lbp_cv['std_accuracy'], hog_cv['std_accuracy']],
                      capsize=5)
        axes[0, 0].set_title('Cross-Validation Accuracy')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_ylim(0, 1)
        
        # Test accuracy
        axes[0, 1].bar(['LBP', 'HOG'], 
                      [lbp_test['accuracy'], hog_test['accuracy']])
        axes[0, 1].set_title('Test Set Accuracy')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_ylim(0, 1)
        
        # LBP Confusion Matrix
        sns.heatmap(lbp_test['confusion_matrix'], 
                    annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.classes, yticklabels=self.classes,
                    ax=axes[1, 0])
        axes[1, 0].set_title('LBP + SVM Confusion Matrix')
        axes[1, 0].set_xlabel('Predicted')
        axes[1, 0].set_ylabel('True')
        
        # HOG Confusion Matrix
        sns.heatmap(hog_test['confusion_matrix'], 
                    annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.classes, yticklabels=self.classes,
                    ax=axes[1, 1])
        axes[1, 1].set_title('HOG + SVM Confusion Matrix')
        axes[1, 1].set_xlabel('Predicted')
        axes[1, 1].set_ylabel('True')
        
        plt.tight_layout()
        plt.savefig('classification_results.png', dpi=150, bbox_inches='tight')
        plt.show()

def main():
    """Main function to run the image classification comparison"""
    # Change to the part2 directory
    os.chdir('c:/Users/EM/OneDrive/Desktop/test/py/part2')
    
    # Create classifier
    classifier = ImageClassificationSystem(dataset_path="Dataset")
    
    # Run comparison
    results = classifier.compare_methods()
    
    print(f"\nClassification completed! Results saved to 'classification_results.png'")

if __name__ == "__main__":
    main()
