import os
import numpy as np


def generate_agnews_dataset(inlier_classes=(0, 2, 3), outlier_classes=(1,),
                            num_outliers=20, outlier_fraction=None, max_inliers=4000,
                            random_state=42):
    print('Fetching AG News dataset ...')
    from datasets import load_dataset
    ds = None
    for repo in ('fancyzhx/ag_news', 'SetFit/ag_news'):
        try:
            ds = load_dataset(repo, split='train')
            break
        except Exception:
            continue
    if ds is None:
        ds = load_dataset('ag_news', split='train')
    data_texts = np.array(ds['text'])
    labels = np.array(ds['label'])

    non_empty = np.array([bool(t and t.strip()) for t in data_texts])
    data_texts = data_texts[non_empty]
    labels = labels[non_empty]

    rng = np.random.RandomState(random_state)

    inlier_indices = np.where(np.isin(labels, list(inlier_classes)))[0]
    if max_inliers is not None and len(inlier_indices) > max_inliers:
        inlier_indices = rng.choice(inlier_indices, size=max_inliers, replace=False)

    outlier_candidates = np.where(np.isin(labels, list(outlier_classes)))[0]
    if num_outliers is not None:
        n_outliers = min(len(outlier_candidates), int(num_outliers))
    else:
        fraction = outlier_fraction if outlier_fraction is not None else 0.05
        n_outliers = max(1, int(round(len(outlier_candidates) * fraction)))
    chosen_outlier_indices = rng.choice(outlier_candidates, size=n_outliers, replace=False)

    inlier_texts = data_texts[inlier_indices]
    outlier_texts = data_texts[chosen_outlier_indices]
    print('Inlier samples: %d | outlier samples: %d' % (len(inlier_texts), len(outlier_texts)))

    combined_texts = np.concatenate([inlier_texts, outlier_texts])
    combined_y = np.zeros(len(combined_texts), dtype=np.int64)
    combined_y[len(inlier_texts):] = 1

    perm = rng.permutation(len(combined_texts))
    combined_texts = combined_texts[perm]
    combined_y = combined_y[perm]

    print("Generating embeddings using SentenceTransformer ('all-mpnet-base-v2') ...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-mpnet-base-v2')
    embeddings = model.encode(combined_texts.tolist(), normalize_embeddings=True, show_progress_bar=True)

    X = embeddings.astype(np.float64)
    y = combined_y
    print('Generated shape: %s | inliers: %d | outliers: %d' % (str(X.shape), int(np.sum(y == 0)), int(np.sum(y == 1))))
    return X, y


def load_agnews_dataset(save_path=None, num_outliers=20, force_generate=False, random_state=42, **kwargs):
    if save_path is None:
        workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        save_path = os.path.join(workspace_root, 'datasets', 'AGNews_mpnet.npz')

    if os.path.exists(save_path) and not force_generate:
        print('Loading cached AG News dataset from: %s' % save_path)
        data = np.load(save_path)
        X = data['X'].astype(np.float64)
        y = data['y']
        if np.sum(y == 1) == num_outliers:
            return X, y
        print('Cached dataset has %d outliers, expected %d. Regenerating ...' % (int(np.sum(y == 1)), num_outliers))

    X, y = generate_agnews_dataset(num_outliers=num_outliers, random_state=random_state, **kwargs)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(save_path, X=X, y=y)
    print('Saved AG News dataset to: %s' % save_path)
    return X, y


if __name__ == '__main__':
    load_agnews_dataset()
