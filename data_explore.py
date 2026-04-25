import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# chargement des données
data = np.load("pet_embeddings.npz")
X = data['embeddings']
y = data['labels']

# exploration des données
print(f"Données chargées : {X.shape[0]} images, vecteur de taille {X.shape[1]}")

df = pd.DataFrame(X[:, :10], columns=[f"x{i}" for i in range(10)])
df["label"] = y
print(df.head(10))