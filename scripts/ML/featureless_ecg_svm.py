import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from src.utils import cargar_desde_pickle
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler

from sklearn.decomposition import PCA
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV

from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

df = cargar_desde_pickle("processed_data_segmented2_12s.pkl")

#df_filtered = df
df_filtered = df[df["scenario"].isin(["lying", "sitting", "standing"])]
#df_filtered = df[df["scenario"].isnull()]

#df_clean = df_filtered.dropna(subset=["s_ekf", "freq_resp", "scenario"])


#df_filtered["scenario"] = df_filtered["scenario"].fillna("estándar") 
# Crear variable binaria
#df_filtered["is_estandar"] = df_filtered["scenario"].apply(lambda x: "estándar" if x == "estándar" else "no_estándar")

X = df_filtered["phase"].tolist()
y_clf = df_filtered["scenario"].values  # O df["scenario"] si no estás filtrando

print("NaNs en X:", np.isnan(X).any())
print("NaNs en y_clf (scenario):", pd.isna(y_clf).any())
#print(X.shape)

# Paso 4 - PCA
pca = PCA(n_components=5)
X_pca = pca.fit_transform(X)

#print(pca.explained_variance_ratio_.cumsum())

#X_pca = X
# Paso 6 - ML
X_train, X_test, y_train_clf, y_test_clf = train_test_split(
    X_pca, y_clf, test_size=0.2, random_state=42
)

'''
# NORMAL
clf = make_pipeline(StandardScaler(), SVC(kernel='rbf', C=1, gamma=15, decision_function_shape='ovr', class_weight='balanced'))

clf.fit(X_train, y_train_clf)

y_pred_clf = clf.predict(X_test)

print("Classification Report:")
print(classification_report(y_test_clf, y_pred_clf))

# Matriz de confusión
cm = confusion_matrix(y_test_clf, y_pred_clf, labels=np.unique(y_test_clf))
'''

# GRIDSEARCH

# Definimos el pipeline
pipeline = make_pipeline(
    StandardScaler(),
    SVC(kernel='rbf', decision_function_shape='ovr', class_weight='balanced')
)

# Definimos los rangos de C y gamma a testear
param_grid = {
    'svc__C': [1, 1e1, 2e1, 5e1, 1e2],         # <-- reemplazá con tus valores deseados
    'svc__gamma': [10, 11, 12, 13, 14]      # <-- reemplazá con tus valores deseados
}

# Creamos el GridSearch
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring='f1_weighted',  # o 'accuracy', 'recall_weighted', etc.
    cv=5,                   # validación cruzada 5-fold
    n_jobs=-1               # usa todos los núcleos disponibles
)

# Entrenamos
grid_search.fit(X_train, y_train_clf)

# Resultados
print("Mejores hiperparámetros encontrados:")
print(grid_search.best_params_)

print("\nMejor score (validación cruzada):")
print(grid_search.best_score_)

# Predecimos con el mejor modelo
y_pred_clf = grid_search.predict(X_test)

# Reporte final
print("\nClassification Report:")
print(classification_report(y_test_clf, y_pred_clf))

# Matriz de confusión
cm = confusion_matrix(y_test_clf, y_pred_clf, labels=np.unique(y_test_clf))





# Mostrar figura
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.unique(y_test_clf))
disp.plot(cmap='Blues', xticks_rotation=45)
plt.title("Matriz de Confusión - SVM")
plt.tight_layout()
plt.show()