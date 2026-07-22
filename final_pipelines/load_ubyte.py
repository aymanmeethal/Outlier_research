import os
import gzip
import numpy as np
from PIL import Image

def load_idx_ubyte_gz_dataset(
    filepath,
    inlier_classes=(0, 2, 3, 4, 6),
    outlier_classes=(9,),
    outlier_fraction=0.05,
    batch_size=64,
    random_state=42,
    force_generate=False
):
    """
    Loads idx3-ubyte.gz image dataset (FashionMNIST / MNIST) and generates DINOv2 embeddings.

    Parameters:
    - filepath: path to images gz file (e.g. 'datasets/t10k-images-idx3-ubyte.gz')
    - inlier_classes: tuple/list of class labels treated as normal inliers (label = 0). Default: (0, 2, 3, 4, 6)
    - outlier_classes: tuple/list of class labels treated as outliers (label = 1). Default: (9,)
    - outlier_fraction: fraction of outlier class images to downsample and include. Default: 0.05 (5%)
    - batch_size: batch size for DINOv2 model inference. Default: 64
    - random_state: seed for reproducible sampling and shuffling. Default: 42
    - force_generate: if True, ignores cached .npz file and regenerates embeddings.

    Returns:
    - X: np.ndarray of shape (N, 768) with L2-normalized float64 DINOv2 embeddings
    - y: np.ndarray of shape (N,) with int64 ground truth labels (0=inlier, 1=outlier)
    """
    base_dir = os.path.dirname(os.path.abspath(filepath))
    cached_npz_path = os.path.join(base_dir, 'FashionMNIST_dinov2.npz')

    # Load from cache if available
    if os.path.exists(cached_npz_path) and not force_generate:
        print(f"Loading cached DINOv2 FashionMNIST dataset from: {cached_npz_path}")
        data = np.load(cached_npz_path)
        X = data['X'].astype(np.float64)
        y = data['y']
        return X, y

    # 1. Load raw ubyte images and labels
    print(f"Loading raw ubyte image dataset from: {filepath}")
    with gzip.open(filepath, 'rb') as f:
        magic, num_images, rows, cols = np.frombuffer(f.read(16), dtype='>i4', count=4)
        raw_images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num_images, rows, cols)

    label_path = filepath.replace('-images-idx3-ubyte.gz', '-labels-idx1-ubyte.gz')
    if not os.path.exists(label_path):
        label_path = filepath.replace('.gz', '').replace('-images-idx3-ubyte', '-labels-idx1-ubyte') + '.gz'

    if not os.path.exists(label_path):
        raise FileNotFoundError(f"Label file not found at: {label_path}")

    with gzip.open(label_path, 'rb') as f:
        magic_lbl, num_labels = np.frombuffer(f.read(8), dtype='>i4', count=2)
        raw_labels = np.frombuffer(f.read(), dtype=np.uint8)

    rng = np.random.RandomState(random_state)

    # 2. Filter inlier classes (0, 2, 3, 4, 6) and outlier class (9)
    inlier_indices = np.where(np.isin(raw_labels, list(inlier_classes)))[0]

    outlier_candidates = np.where(np.isin(raw_labels, list(outlier_classes)))[0]
    num_keep_outliers = max(1, int(round(outlier_fraction * len(outlier_candidates))))
    chosen_outlier_indices = rng.choice(outlier_candidates, size=num_keep_outliers, replace=False)

    # Combine indices and build ground truth binary labels
    combined_indices = np.concatenate([inlier_indices, chosen_outlier_indices])
    y_binary = np.zeros(len(combined_indices), dtype=np.int64)
    y_binary[len(inlier_indices):] = 1

    # Shuffle reproducibly
    perm = rng.permutation(len(combined_indices))
    selected_indices = combined_indices[perm]
    X_raw = raw_images[selected_indices]
    y = y_binary[perm]

    print(f"Selected {len(inlier_indices)} inliers (classes {list(inlier_classes)}) and {len(chosen_outlier_indices)} outliers (classes {list(outlier_classes)}).")
    print(f"Generating embeddings using facebook/dinov2-base model...")

    # 3. Load DINOv2 model
    import torch
    from transformers import Dinov2Model
    from sklearn.preprocessing import normalize

    model = Dinov2Model.from_pretrained('facebook/dinov2-base')
    model.eval()

    # Preprocessing parameters (ImageNet mean & std)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    all_embeddings = []
    n_samples = len(X_raw)
    total_batches = (n_samples + batch_size - 1) // batch_size

    print(f"Processing {n_samples} images across {total_batches} batches on CPU (this takes ~20-23 mins total)...")

    for i in range(0, n_samples, batch_size):
        batch_idx = i // batch_size + 1
        if batch_idx % 5 == 1 or batch_idx == total_batches:
            print(f"  -> Progress: Batch {batch_idx}/{total_batches} ({min(i + batch_size, n_samples)}/{n_samples} images processed)")

        batch_imgs = X_raw[i:i + batch_size]
        batch_tensors = []
        for img_2d in batch_imgs:
            pil_img = Image.fromarray(img_2d).convert('RGB').resize((224, 224), Image.BICUBIC)
            arr = np.array(pil_img, dtype=np.float32) / 255.0
            arr = np.transpose(arr, (2, 0, 1))
            batch_tensors.append(arr)

        batch_arr = (np.stack(batch_tensors, axis=0) - mean) / std
        pixel_values = torch.tensor(batch_arr, dtype=torch.float32)

        with torch.no_grad():
            outputs = model(pixel_values=pixel_values)
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        all_embeddings.append(cls_embeddings)

    embeddings = np.vstack(all_embeddings)

    # 4. L2 Normalize for Euclidean distance
    print("Normalizing embeddings with L2 norm for Euclidean distance metric...")
    X = normalize(embeddings, norm='l2').astype(np.float64)

    # 5. Cache dataset
    os.makedirs(os.path.dirname(cached_npz_path), exist_ok=True)
    np.savez_compressed(cached_npz_path, X=X, y=y)
    print(f"Saved DINOv2 FashionMNIST dataset to cache: {cached_npz_path}")
    print(f"Dataset shape: {X.shape}, Inliers: {np.sum(y == 0)}, Outliers: {np.sum(y == 1)}")

    return X, y

if __name__ == '__main__':
    workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ubyte_path = os.path.join(workspace_root, 'datasets', 't10k-images-idx3-ubyte.gz')
    load_idx_ubyte_gz_dataset(ubyte_path, force_generate=True)
