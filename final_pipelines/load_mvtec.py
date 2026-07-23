import os
import glob
import numpy as np
from PIL import Image


def generate_mvtec_dataset(category_dir, batch_size=32, random_state=42):
    good_paths = sorted(glob.glob(os.path.join(category_dir, 'train', 'good', '*.png')))
    good_paths += sorted(glob.glob(os.path.join(category_dir, 'test', 'good', '*.png')))
    test_dir = os.path.join(category_dir, 'test')
    defect_paths = []
    if os.path.isdir(test_dir):
        for sub in sorted(os.listdir(test_dir)):
            if sub == 'good':
                continue
            defect_paths += sorted(glob.glob(os.path.join(test_dir, sub, '*.png')))
    if not good_paths or not defect_paths:
        raise FileNotFoundError('MVTec structure not found under %s (need train/good, test/good, test/<defect>)' % category_dir)

    paths = good_paths + defect_paths
    y = np.zeros(len(paths), dtype=np.int64)
    y[len(good_paths):] = 1

    rng = np.random.RandomState(random_state)
    perm = rng.permutation(len(paths))
    paths = [paths[i] for i in perm]
    y = y[perm]

    print('MVTec %s: %d inliers (good), %d outliers (defects)' % (os.path.basename(os.path.normpath(category_dir)), len(good_paths), len(defect_paths)))
    print('Generating embeddings using facebook/dinov2-base model ...')

    import torch
    from transformers import Dinov2Model
    from sklearn.preprocessing import normalize

    model = Dinov2Model.from_pretrained('facebook/dinov2-base')
    model.eval()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    all_embeddings = []
    n_samples = len(paths)
    total_batches = (n_samples + batch_size - 1) // batch_size
    for i in range(0, n_samples, batch_size):
        batch_idx = i // batch_size + 1
        if batch_idx % 5 == 1 or batch_idx == total_batches:
            print('  -> Batch %d/%d (%d/%d images)' % (batch_idx, total_batches, min(i + batch_size, n_samples), n_samples))
        batch_paths = paths[i:i + batch_size]
        batch_tensors = []
        for pth in batch_paths:
            pil_img = Image.open(pth).convert('RGB').resize((224, 224), Image.BICUBIC)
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


def load_mvtec_dataset(category_dir=None, save_path=None, category='bottle', force_generate=False, **kwargs):
    workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if save_path is None:
        save_path = os.path.join(workspace_root, 'datasets', 'MVTec_%s_dinov2.npz' % category)
    if category_dir is None:
        category_dir = os.path.join(workspace_root, 'datasets', 'mvtec_anomaly_detection', category)

    if os.path.exists(save_path) and not force_generate:
        print('Loading cached DINOv2 MVTec dataset from: %s' % save_path)
        data = np.load(save_path)
        return data['X'].astype(np.float64), data['y']

    X, y = generate_mvtec_dataset(category_dir, **kwargs)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(save_path, X=X, y=y)
    print('Saved DINOv2 MVTec dataset to: %s' % save_path)
    return X, y


if __name__ == '__main__':
    load_mvtec_dataset(force_generate=True)
