import os
import pickle
import tarfile
import urllib.request
import numpy as np
from PIL import Image

CIFAR100_URL = 'https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz'


def _ensure_cifar100(data_dir):
    if os.path.exists(os.path.join(data_dir, 'train')):
        return
    parent = os.path.dirname(data_dir)
    os.makedirs(parent, exist_ok=True)
    tar_path = os.path.join(parent, 'cifar-100-python.tar.gz')
    if not os.path.exists(tar_path):
        print('Downloading CIFAR-100 from %s ...' % CIFAR100_URL)
        urllib.request.urlretrieve(CIFAR100_URL, tar_path)
    print('Extracting CIFAR-100 ...')
    with tarfile.open(tar_path, 'r:gz') as t:
        t.extractall(parent)


def _load_cifar100_train(data_dir):
    with open(os.path.join(data_dir, 'train'), 'rb') as f:
        d = pickle.load(f, encoding='bytes')
    images = np.array(d[b'data']).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    coarse_labels = np.array(d[b'coarse_labels'])
    return images, coarse_labels


def generate_cifar100_dataset(data_dir, inlier_classes=(18, 19), outlier_classes=(2,),
                              outlier_fraction=0.02, batch_size=64, random_state=42):
    _ensure_cifar100(data_dir)
    images, labels = _load_cifar100_train(data_dir)
    rng = np.random.RandomState(random_state)

    inlier_indices = np.where(np.isin(labels, list(inlier_classes)))[0]
    outlier_candidates = np.where(np.isin(labels, list(outlier_classes)))[0]
    num_keep_outliers = max(1, int(round(outlier_fraction * len(outlier_candidates))))
    chosen_outlier_indices = rng.choice(outlier_candidates, size=num_keep_outliers, replace=False)

    combined_indices = np.concatenate([inlier_indices, chosen_outlier_indices])
    y_binary = np.zeros(len(combined_indices), dtype=np.int64)
    y_binary[len(inlier_indices):] = 1

    perm = rng.permutation(len(combined_indices))
    selected_indices = combined_indices[perm]
    X_raw = images[selected_indices]
    y = y_binary[perm]

    print('Selected %d inliers (coarse %s) and %d outliers (coarse %s).'
          % (len(inlier_indices), list(inlier_classes), len(chosen_outlier_indices), list(outlier_classes)))
    print('Generating embeddings using facebook/dinov2-base model ...')

    import torch
    from transformers import Dinov2Model
    from sklearn.preprocessing import normalize

    model = Dinov2Model.from_pretrained('facebook/dinov2-base')
    model.eval()

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    all_embeddings = []
    n_samples = len(X_raw)
    total_batches = (n_samples + batch_size - 1) // batch_size

    for i in range(0, n_samples, batch_size):
        batch_idx = i // batch_size + 1
        if batch_idx % 5 == 1 or batch_idx == total_batches:
            print('  -> Batch %d/%d (%d/%d images)' % (batch_idx, total_batches, min(i + batch_size, n_samples), n_samples))
        batch_imgs = X_raw[i:i + batch_size]
        batch_tensors = []
        for img_2d in batch_imgs:
            pil_img = Image.fromarray(img_2d).convert('RGB').resize((224, 224), Image.BICUBIC)
            arr = np.array(pil_img, dtype=np.float32) / 255.0
            batch_tensors.append(np.transpose(arr, (2, 0, 1)))
        batch_arr = (np.stack(batch_tensors, axis=0) - mean) / std
        pixel_values = torch.tensor(batch_arr, dtype=torch.float32)
        with torch.no_grad():
            outputs = model(pixel_values=pixel_values)
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        all_embeddings.append(cls_embeddings)

    embeddings = np.vstack(all_embeddings)
    X = normalize(embeddings, norm='l2').astype(np.float64)
    print('Dataset shape: %s, Inliers: %d, Outliers: %d' % (str(X.shape), int(np.sum(y == 0)), int(np.sum(y == 1))))
    return X, y


def load_cifar100_dataset(data_dir=None, save_path=None, force_generate=False, **kwargs):
    workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if save_path is None:
        save_path = os.path.join(workspace_root, 'datasets', 'CIFAR100_dinov2.npz')
    if data_dir is None:
        data_dir = os.path.join(workspace_root, 'datasets', 'cifar-100-python')

    if os.path.exists(save_path) and not force_generate:
        print('Loading cached DINOv2 CIFAR-100 dataset from: %s' % save_path)
        data = np.load(save_path)
        return data['X'].astype(np.float64), data['y']

    X, y = generate_cifar100_dataset(data_dir, **kwargs)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(save_path, X=X, y=y)
    print('Saved DINOv2 CIFAR-100 dataset to: %s' % save_path)
    return X, y


if __name__ == '__main__':
    load_cifar100_dataset(force_generate=True)
