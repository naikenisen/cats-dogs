import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from scipy.optimize import linear_sum_assignment

def cluster_accuracy(y_true, y_pred):
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    return w[row_ind, col_ind].sum() / y_pred.size

data = np.load('pet_embeddings.npz')
embeddings = data['embeddings']
labels = data['labels']

# Subset data if it's too large for silhouette_score
if len(embeddings) > 5000:
    indices = np.random.choice(len(embeddings), 5000, replace=False)
    embeddings = embeddings[indices]
    labels = labels[indices]

y_true = labels

settings = [
    ("Raw", embeddings),
    ("PCA 2", PCA(n_components=2, random_state=42).fit_transform(embeddings)),
    ("PCA 3", PCA(n_components=3, random_state=42).fit_transform(embeddings)),
    ("PCA 10", PCA(n_components=10, random_state=42).fit_transform(embeddings))
]

print(f"{'Method':<10} | {'Acc':<6} | {'ARI':<6} | {'NMI':<6} | {'Sil':<6}")
print("-" * 45)

for name, X in settings:
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    y_pred = kmeans.fit_predict(X)
    
    acc = cluster_accuracy(y_true, y_pred)
    ari = adjusted_rand_score(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred)
    # silhouette_score can be slow on large datasets
    sil = silhouette_score(X, y_pred)
    
    print(f"{name:<10} | {acc:.4f} | {ari:.4f} | {nmi:.4f} | {sil:.4f}")
