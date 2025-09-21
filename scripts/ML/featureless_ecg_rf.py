import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from src.utils import cargar_desde_pickle

# =======================
# Cargar datos
# =======================
df = cargar_desde_pickle("processed_data_segmented2_12s.pkl")

# Filtrar escenarios relevantes
df_filtered = df[df["scenario"].isin(["lying", "sitting", "standing"])]

# Features y labels
X = df_filtered["phase"].tolist()
y_clf = df_filtered["scenario"].values

print("NaNs en X:", np.isnan(X).any())
print("NaNs en y_clf (scenario):", pd.isna(y_clf).any())

# PCA (reduce a 5 componentes)
pca = PCA(n_components=5)
X_pca = pca.fit_transform(X)

# Train-test split
X_train, X_test, y_train_clf, y_test_clf = train_test_split(
    X_pca, y_clf, test_size=0.2, random_state=42
)

# =======================
# Random Forest + GridSearch
# =======================
pipeline = make_pipeline(
    StandardScaler(),  # en RF no es obligatorio, pero no molesta
    RandomForestClassifier(random_state=42, class_weight="balanced")
)

# Definimos la grilla de hiperparámetros
param_grid = {
    "randomforestclassifier__n_estimators": [100, 200, 500],   # número de árboles
    "randomforestclassifier__max_depth": [None, 10, 20, 30],  # profundidad máxima
    "randomforestclassifier__min_samples_split": [2, 5, 10],  # mínimo para dividir un nodo
    "randomforestclassifier__min_samples_leaf": [1, 2, 4],    # mínimo en hojas
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1_weighted",  # puedes cambiar a 'accuracy' o 'recall_weighted'
    cv=5,
    n_jobs=-1,
    verbose=2
)

# Entrenar
grid_search.fit(X_train, y_train_clf)

# =======================
# Resultados
# =======================
print("Mejores hiperparámetros encontrados:")
print(grid_search.best_params_)

print("\nMejor score (validación cruzada):")
print(grid_search.best_score_)

# Predecimos con el mejor modelo
y_pred_clf = grid_search.predict(X_test)

# Reporte de clasificación
print("\nClassification Report:")
print(classification_report(y_test_clf, y_pred_clf))

# Matriz de confusión
cm = confusion_matrix(y_test_clf, y_pred_clf, labels=np.unique(y_test_clf))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.unique(y_test_clf))
disp.plot(cmap="Blues", xticks_rotation=45)
plt.title("Matriz de Confusión - Random Forest")
plt.tight_layout()
plt.show()
