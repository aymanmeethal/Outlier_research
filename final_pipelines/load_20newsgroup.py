import os
import numpy as np
from sklearn.datasets import fetch_20newsgroups

INLIER_CATEGORIES = [
    'comp.graphics', 
    'comp.os.ms-windows.misc', 
    'comp.sys.ibm.pc.hardware', 
    'comp.sys.mac.hardware'
]

OUTLIER_CATEGORIES = ['rec.sport.baseball']

def generate_20newsgroup_dataset(outlier_fraction=0.075, random_state=42):
    """
    Loads 20newsgroup dataset for inlier and outlier categories:
    - Inliers: comp.graphics, comp.os.ms-windows.misc, comp.sys.ibm.pc.hardware, comp.sys.mac.hardware
    - Outliers: rec.sport.baseball (randomly sample outlier_fraction, default 7.5%, between 5-10%)
    
    Generates embeddings using SentenceTransformer with 'all-mpnet-base-v2' and L2 normalization
    (converting cosine similarity space to Euclidean distance).
    
    Returns:
    - X: np.ndarray of shape (N, D) with float64 normalized embeddings
    - y: np.ndarray of shape (N,) with int64 ground truth labels (0=inlier, 1=outlier)
    """
    print("Fetching 20newsgroups dataset...")
    all_categories = INLIER_CATEGORIES + OUTLIER_CATEGORIES
    dataset = fetch_20newsgroups(
        subset='all',
        categories=all_categories,
        remove=('headers', 'footers', 'quotes'),
        random_state=random_state
    )
    
    target_names = dataset.target_names
    inlier_class_ids = set([target_names.index(cat) for cat in INLIER_CATEGORIES])
    outlier_class_ids = set([target_names.index(cat) for cat in OUTLIER_CATEGORIES])
    
    data_texts = np.array(dataset.data)
    labels = dataset.target
    
    # Filter empty or whitespace-only texts
    non_empty = np.array([bool(text and text.strip()) for text in data_texts])
    data_texts = data_texts[non_empty]
    labels = labels[non_empty]
    
    # Separate inliers and outliers
    inlier_mask = np.isin(labels, list(inlier_class_ids))
    outlier_mask = np.isin(labels, list(outlier_class_ids))
    
    inlier_texts = data_texts[inlier_mask]
    outlier_texts = data_texts[outlier_mask]
    
    print(f"Total inlier samples fetched: {len(inlier_texts)}")
    print(f"Total outlier category samples fetched: {len(outlier_texts)}")
    
    # Randomly sample outlier_fraction of outlier category
    rng = np.random.RandomState(random_state)
    num_outliers = max(1, int(round(len(outlier_texts) * outlier_fraction)))
    selected_outlier_indices = rng.choice(len(outlier_texts), size=num_outliers, replace=False)
    sampled_outlier_texts = outlier_texts[selected_outlier_indices]
    
    print(f"Sampled {num_outliers} outliers ({outlier_fraction*100:.1f}% of {len(outlier_texts)})")
    
    # Combine texts and ground truth labels (0=inlier, 1=outlier)
    combined_texts = np.concatenate([inlier_texts, sampled_outlier_texts])
    combined_y = np.zeros(len(combined_texts), dtype=np.int64)
    combined_y[len(inlier_texts):] = 1
    
    # Shuffle combined dataset
    perm = rng.permutation(len(combined_texts))
    combined_texts = combined_texts[perm]
    combined_y = combined_y[perm]
    
    # Generate embeddings using SentenceTransformer with all-mpnet-base-v2
    print("Generating embeddings using SentenceTransformer ('all-mpnet-base-v2')...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-mpnet-base-v2')
    
    # normalize_embeddings=True transforms Cosine space into Euclidean space (L2 normalized vectors)
    embeddings = model.encode(
        combined_texts.tolist(),
        normalize_embeddings=True,
        show_progress_bar=True
    )
    
    X = embeddings.astype(np.float64)
    y = combined_y
    
    print(f"Generated dataset embedding shape: {X.shape}, labels shape: {y.shape}")
    print(f"Inliers count (y=0): {np.sum(y == 0)}, Outliers count (y=1): {np.sum(y == 1)}")
    
    return X, y

def load_20newsgroup_dataset(save_path=None, outlier_fraction=0.075, random_state=42):
    """
    Loads 20newsgroup dataset. If save_path exists, loads cached npz file.
    Otherwise, generates dataset and saves it to save_path.
    """
    if save_path is None:
        workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        save_path = os.path.join(workspace_root, 'datasets', '20newsgroup_mpnet.npz')
        
    if os.path.exists(save_path):
        print(f"Loading cached 20newsgroup dataset from: {save_path}")
        data = np.load(save_path)
        X = data['X'].astype(np.float64)
        y = data['y']
        return X, y
    
    X, y = generate_20newsgroup_dataset(outlier_fraction=outlier_fraction, random_state=random_state)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(save_path, X=X, y=y)
    print(f"Saved 20newsgroup dataset to: {save_path}")
    
    return X, y

if __name__ == '__main__':
    load_20newsgroup_dataset()
