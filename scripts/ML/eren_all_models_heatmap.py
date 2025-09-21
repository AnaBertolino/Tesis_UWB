import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------
# 1. Cargar archivo de datos
# --------------------------
def cargar_datos_mediciones(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

# ------------------------------------------
# 2. Preparar datos para clasificación
# ------------------------------------------
def preparar_datos_clasificacion(datos_mediciones, target="position"):
    X_list = []
    y_list = []

    for clave, valor_dict in datos_mediciones.items():
        # clave = (band, delta_r, angle, position, trial, segmento)
        #print(clave)
        band, delta_r, angle, position, trial, aug = clave
        matriz = valor_dict.get("medicion")

        if matriz is not None and isinstance(matriz, np.ndarray):
            matriz_plana = matriz.flatten()
            X_list.append(matriz_plana)

            if target == "position":
                y_list.append(position)
            elif target == "delta_r":
                y_list.append(delta_r)
            elif target == "angle":
                y_list.append(angle)
            elif target == "bandwidth":
                y_list.append(band)

    X = np.vstack(X_list)
    y = np.array(y_list)

    # Convertir valores numéricos en clases discretas si corresponde
    if target == "delta_r":
        bins = [8.0, 10.0, 15.5, 20.0, 22.5, 27.0, 30.0]  # último extra para cubrir rango
        y = np.digitize(y, bins) - 1
    elif target in ["angle", "bandwidth"]:
        le = LabelEncoder()
        y = le.fit_transform(y)

    return X, y

# --------------------------
# 3. Entrenar y evaluar modelo con GridSearch
# --------------------------
def entrenar_modelo(X, y, modelo_nombre="svm"):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, random_state=41
    )

    # Escalar + PCA
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca = PCA(n_components=0.95)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    if modelo_nombre == "svm":
        modelo = SVC()
        parametros = {"C": [0.1, 1, 10], "gamma": [1, 0.1, 0.01], "kernel": ["rbf"]}
    elif modelo_nombre == "decision_tree":
        modelo = DecisionTreeClassifier()
        parametros = {
            "max_depth": [None, 5, 10, 20],
            "min_samples_split": [2, 5, 10],
        }
    elif modelo_nombre == "random_forest":
        modelo = RandomForestClassifier()
        parametros = {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20]}
    else:
        raise ValueError("Modelo no válido")

    grid_search = GridSearchCV(modelo, parametros, cv=3, n_jobs=-1, verbose=0)
    grid_search.fit(X_train_pca, y_train)

    modelo_optimo = grid_search.best_estimator_
    y_pred = modelo_optimo.predict(X_test_pca)

    print("Mejores hiperparámetros encontrados:")
    print(grid_search.best_params_)

    acc = accuracy_score(y_test, y_pred)
    print(f"[{modelo_nombre}] Accuracy = {acc:.3f}")
    #print(classification_report(y_test, y_pred))

    return acc

# --------------------------
# 4. Main para generar mapa de calor
# --------------------------
if __name__ == "__main__":
    # Datos con y sin aumento
    archivo = "datos_mediciones_resp_aumentados.pkl"
    nombre = "Sin aumento"

    #targets = ["delta_r", "position", "angle", "bandwidth"]
    modelos = ["svm", "decision_tree", "random_forest"]
    targets = ["position"]
    resultados = pd.DataFrame(index=targets, columns=modelos)


    datos = cargar_datos_mediciones(archivo)
    for target in targets:
        X, y = preparar_datos_clasificacion(datos, target)
        for modelo in modelos:
            acc = entrenar_modelo(X, y, modelo)
            resultados.loc[target, modelo] = acc

