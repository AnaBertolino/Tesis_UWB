import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from matplotlib import pyplot as plt


# --------------------------
# 1. Cargar archivo de datos
# --------------------------
def cargar_datos_mediciones(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

# ------------------------------------------
# 2. Preparar datos para clasificación
# ------------------------------------------
def preparar_datos_clasificacion(datos_mediciones):
    X_list = []
    y_list = []

    for clave, valor_dict in datos_mediciones.items():
        # Desempaquetar la clave de 6 elementos
        band, delta_r, angle, position, trial, segmento = clave

        # Acceder a la matriz de mediciones dentro del diccionario anidado
        matriz = valor_dict.get('medicion')
        
        if matriz is not None and isinstance(matriz, np.ndarray):
            matriz_plana = matriz.flatten()
            X_list.append(matriz_plana)
            y_list.append(position)
        else:
            print(f"Advertencia: No se encontró la matriz 'medicion' o no es un array para la clave {clave}. Se omite.")

    # Asegurarse de que X_list no esté vacía antes de apilar
    if not X_list:
        raise ValueError("No se encontraron datos numéricos para procesar.")
    
    return np.vstack(X_list), np.array(y_list)


# --------------------------
# 3. Entrenar modelo (con GridSearch)
# --------------------------
from sklearn.model_selection import GridSearchCV

def entrenar_modelo(X, y, modelo_nombre='svm'):
    """
    Entrena y evalúa un modelo de clasificación usando GridSearchCV.
    
    Args:
        X (np.array): Matriz de datos de entrada.
        y (np.array): Etiquetas de clase.
        modelo_nombre (str): Nombre del modelo a usar ('svm', 'decision_tree', 'random_forest').
    """

    # Dividir datos en conjuntos de entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=41)
    
    # Escalar datos
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Reducción de dimensionalidad con PCA
    pca = PCA(n_components=0.95)  # Retener el 95% de la varianza
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # --- Definir los modelos y los parámetros para GridSearch ---
    if modelo_nombre == 'svm':
        modelo = SVC()
        parametros = {'C': [0.1, 1, 10], 'gamma': [1, 0.1, 0.01], 'kernel': ['rbf']}
    elif modelo_nombre == 'decision_tree':
        modelo = DecisionTreeClassifier()
        parametros = {'max_depth': [None, 5, 10, 20], 'min_samples_split': [2, 5, 10]}
    elif modelo_nombre == 'random_forest':
        modelo = RandomForestClassifier()
        parametros = {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
    else:
        raise ValueError("Modelo no válido. Elige entre 'svm', 'decision_tree' o 'random_forest'.")
        
    # --- Ejecutar GridSearch para encontrar los mejores parámetros ---
    print(f"\nBuscando los mejores parámetros para {modelo_nombre}...")
    grid_search = GridSearchCV(modelo, parametros, cv=3, n_jobs=-1, verbose=1)
    grid_search.fit(X_train_pca, y_train)
    
    # --- Entrenar el modelo con los mejores parámetros encontrados ---
    modelo_optimo = grid_search.best_estimator_
    print(f"Mejores parámetros encontrados: {grid_search.best_params_}")
    
    y_pred = modelo_optimo.predict(X_test_pca)
    cm = confusion_matrix(y_test, y_pred)

    # Evaluación del modelo
    print(f"\n=== Resultados para el modelo óptimo: {modelo_nombre} ===")
    print("\n=== Reporte de Clasificación ===")
    print(classification_report(y_test, y_pred))

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.unique(y_test))
    disp.plot(cmap='Blues', xticks_rotation=45)
    plt.title(f"\n Matriz de confusión: {modelo_nombre}")
    plt.tight_layout()
    plt.show()

# --------------------------
# 4. Main
# --------------------------
if __name__ == "__main__":
    # Cargar datos
    datos = cargar_datos_mediciones("datos_mediciones_resp_aumentados.pkl")

    print(f"Tipo de dato: {type(datos)}")

    if isinstance(datos, dict):
        print(f"Número de claves: {len(datos.keys())}")

        # Obtener la primera clave y el primer valor
        primera_clave, primer_valor = next(iter(datos.items()))

        print(f"Primera clave: {primera_clave}")
        print(f"Tipo de la primera clave: {type(primera_clave)}")
        print(f"Longitud de la primera clave: {len(primera_clave)}")
        print("-" * 20)
        print(f"Primer valor: {primer_valor}")
        print(f"Tipo del primer valor: {type(primer_valor)}")

    
    # Preparar datos
    X, y = preparar_datos_clasificacion(datos)
    
    # Entrenar y evaluar modelos
    print(f"Dimensiones de los datos de entrada (X): {X.shape}")
    
    entrenar_modelo(X, y, 'svm')
    entrenar_modelo(X, y, 'decision_tree')
    entrenar_modelo(X, y, 'random_forest')