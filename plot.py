import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# 1. Chargement des données
data = np.load("pet_embeddings.npz")
X = data['embeddings']
y = data['labels']

# 2. PCA 3D puis clustering avec 2 clusters
pca = PCA(n_components=3, random_state=42)
X_pca = pca.fit_transform(X)
kmeans = KMeans(n_clusters=2, random_state=42)
clusters = kmeans.fit_predict(X_pca)

# 3. Mapping lisible des labels réels (Chat/Chien)
def to_pet_name(label):
    if isinstance(label, (int, np.integer)):
        return "Chat" if label == 0 else "Chien"
    text = str(label).strip().lower()
    if text in {"0", "cat", "chat"}:
        return "Chat"
    if text in {"1", "dog", "chien"}:
        return "Chien"
    return str(label)


pet_names = np.array([to_pet_name(v) for v in y])

# 4. Mapping cluster -> classe majoritaire (pour identifier FP/FN)
cluster_to_pet = {}
for c in np.unique(clusters):
    labels_in_cluster = pet_names[clusters == c]
    n_chat = np.sum(labels_in_cluster == "Chat")
    n_chien = np.sum(labels_in_cluster == "Chien")
    cluster_to_pet[c] = "Chien" if n_chien > n_chat else "Chat"

predicted_pets = np.array([cluster_to_pet[c] for c in clusters])

# 5. Nuage 3D: couleurs par ground truth, croix pour FP/FN
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

colors_gt = {"Chat": "tab:blue", "Chien": "tab:green"}
unique_pets = ["Chat", "Chien"]

# On prend "Chien" comme classe positive pour définir FP/FN.
fp_mask = (predicted_pets == "Chien") & (pet_names == "Chat")
fn_mask = (predicted_pets == "Chat") & (pet_names == "Chien")
correct_mask = ~(fp_mask | fn_mask)

for pet in unique_pets:
    mask = correct_mask & (pet_names == pet)
    if np.any(mask):
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            X_pca[mask, 2],
            c=colors_gt.get(pet, "gray"),
            marker="o",
            alpha=0.55,
            s=20,
            label=f"{pet} GT (correct)",
        )

for name, mask in [("FP", fp_mask), ("FN", fn_mask)]:
    for pet in unique_pets:
        submask = mask & (pet_names == pet)
        if np.any(submask):
            ax.scatter(
                X_pca[submask, 0],
                X_pca[submask, 1],
                X_pca[submask, 2],
                c="red",
                marker="x",
                alpha=0.95,
                s=45,
                label=f"{name} ({pet} GT)",
            )

ax.set_title("PCA 3D: GT couleur (Chat bleu, Chien vert), croix=FP/FN")
ax.set_xlabel("PCA composante 1")
ax.set_ylabel("PCA composante 2")
ax.set_zlabel("PCA composante 3")

handles, labels = ax.get_legend_handles_labels()
dedup = dict(zip(labels, handles))
ax.legend(dedup.values(), dedup.keys(), loc="best")

plt.tight_layout()
plt.show()