import os
import gzip
import numpy as np

def load_idx_ubyte_gz_dataset(filepath, random_state=42):
    """
    Loads idx3-ubyte.gz image dataset and corresponding idx1-ubyte.gz labels.
    Processes the multi-class digit labels into an outlier detection benchmark:
    - Classes 0 to 8 are kept as normal inliers (label = 0).
    - Class 9 is downsampled to only 5% of its total images and treated as outliers (label = 1).
    """
    with gzip.open(filepath, 'rb') as f:
        magic, num_images, rows, cols = np.frombuffer(f.read(16), dtype='>i4', count=4)
        X = np.frombuffer(f.read(), dtype=np.uint8).reshape(num_images, rows * cols).astype(np.float64) / 255.0

    label_path = filepath.replace('-images-idx3-ubyte.gz', '-labels-idx1-ubyte.gz')
    y = None

    if os.path.exists(label_path):
        with gzip.open(label_path, 'rb') as f:
            magic_lbl, num_labels = np.frombuffer(f.read(8), dtype='>i4', count=2)
            raw_labels = np.frombuffer(f.read(), dtype=np.uint8)

        rng = np.random.RandomState(random_state)
        
        # Inliers: classes 0 to 8
        inlier_indices = np.where(raw_labels < 9)[0]
        
        # Outliers: class 9 downsampled to 5%
        class9_indices = np.where(raw_labels == 9)[0]
        num_keep_c9 = max(1, int(round(0.05 * len(class9_indices))))
        chosen_c9_indices = rng.choice(class9_indices, size=num_keep_c9, replace=False)
        
        # Combine indices
        combined_indices = np.concatenate([inlier_indices, chosen_c9_indices])
        
        # Create binary labels (0 for normal, 1 for class 9 outliers)
        y_binary = np.zeros(len(combined_indices), dtype=np.int64)
        y_binary[len(inlier_indices):] = 1
        
        # Shuffle combined dataset reproducibly
        perm = rng.permutation(len(combined_indices))
        X = X[combined_indices[perm]]
        y = y_binary[perm]

    return X, y
