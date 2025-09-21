import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor  # Importamos el nuevo modelo
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from src.utils import cargar_desde_pickle
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV

df = cargar_desde_pickle("processed_data_segmented_20s.pkl")

df_filtered = df
# df_filtered = df[df["scenario"].isin(["A", "B"])]
# df_filtered = df[df["scenario"].isnull()]

X = df["s_ekf"].tolist()
y = df["freq_resp"].values
y = y
y2 = df_filtered["freq_welch"].values
# X = np.stack(df_filtered["phase_padded"].values)
# print(X.shape)

# Paso 4 - PCA
pca = PCA(n_components=5)
X_pca = pca.fit_transform(X)

# print(pca.explained_variance_ratio_.cumsum())

# X_pca = X
# Paso 6 - ML
X_train, X_test, y_train, y_test, y2_train, y2_test = train_test_split(
    X_pca, y, y2, test_size=0.2, random_state=42
)
y_train = np.array([v.item() if hasattr(v, 'item') else v for v in y_train])
y_test = np.array([v.item() if hasattr(v, 'item') else v for v in y_test])

# Crear el pipeline: escalado + RandomForestRegressor
pipeline = make_pipeline(StandardScaler(), RandomForestRegressor(random_state=42))

# Definir la cuadrícula de parámetros para RandomForestRegressor
param_grid = {
    'randomforestregressor__n_estimators': [50, 100, 200],
    'randomforestregressor__max_depth': [None, 10, 20],
    'randomforestregressor__min_samples_leaf': [1, 2, 4]
}

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=3,  # 3-fold cross validation
    scoring="neg_mean_squared_error",
    verbose=2,
    n_jobs=-1  # Usa todos los núcleos disponibles
)

# Entrenar
grid.fit(X_train, y_train)
best_pipeline = grid.best_estimator_

# Predecir
y_pred = best_pipeline.predict(X_test)

# Calcular errores
error_pred = np.abs((y_test - y_pred) / y_test)
error_y2 = np.abs((y2_test - y_test) / y_test)
print("MRE Random Forest:", np.mean(error_pred))
print("MRE Welch:", np.mean(error_y2))

print("y_test rango:", y_test.min(), y_test.max())
print("y_pred rango:", y_pred.min(), y_pred.max())
print("y_test ejemplo:", y_test[:100])
print("y_pred ejemplo:", y_pred[:100])

print("MSE:", mean_squared_error(y_test, y_pred))
plt.scatter(y_test, y2_test, label="Welch")
plt.scatter(y_test, y_pred, label="Random Forest")

plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--')
plt.xlabel("Real freq_resp")
plt.ylabel("Predicted freq_resp")
plt.legend()
plt.show()