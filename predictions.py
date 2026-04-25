import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Chargement des données
data = np.load("pet_embeddings.npz")
X = data['embeddings']
y = data['labels']

# 2. Séparation Train / Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Entraînement de la classification (Scikit-Learn)
clf = LogisticRegression(max_iter=1000, n_jobs=-1)
clf.fit(X_train, y_train)

# 4. Évaluation
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred, target_names=['Chat', 'Chien']))