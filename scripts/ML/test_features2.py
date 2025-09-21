import pickle
import numpy as np
import pandas as pd
from scipy.stats import entropy
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.svm import SVR


# --------------------------
# 1. Cargar archivo de datos
# --------------------------
def cargar_datos_mediciones(path):
    with open(path, 'rb') as f:
        return pickle.load(f)
    
def calcular_entropia_columna(columna, bins=30):
    hist, _ = np.histogram(columna, bins=bins, density=True)
    hist += 1e-12
    return entropy(hist)

# ------------------------------------------
# 2. Calcular features por columna (fast time)
# ------------------------------------------
def extraer_features_vectoriales(datos_mediciones):
    rows = []

    for (band, delta_r, angle, position, trial), matriz in datos_mediciones.items():
        matriz = np.array(matriz)

        # Calcular features por columna (fast time)
        media = np.mean(matriz, axis=0)
        varianza = np.var(matriz, axis=0)
        energia = np.sum(matriz**2, axis=0)
        maximo = np.max(matriz, axis=0)
        minimo = np.min(matriz, axis=0)
        #entropia = np.array([calcular_entropia_columna(matriz[:, i]) for i in range(matriz.shape[1])])

        #features = np.concatenate([media, varianza, energia, maximo, minimo, entropia])
        features = np.concatenate([media, varianza, energia])
        rows.append({
            'band': band,
            'delta_r': delta_r,
            'angle': angle,
            'position': position,
            'trial': trial,
            'features': features
        })

    return pd.DataFrame(rows)

# --------------------------
# 3. Expandir features a columnas planas
# --------------------------
def expandir_features(df):
    features_expandidos = pd.DataFrame(df['features'].to_list())
    df_final = pd.concat([df.drop(columns='features').reset_index(drop=True), features_expandidos], axis=1)
    return df_final

# --------------------------
# 4. Entrenar y evaluar KNN
# --------------------------
def entrenar_knn(X, y, k=5):
    #X = df.drop(columns=["position", "band", "delta_r", "angle", "trial"])
    #y = df["position"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=41)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    modelo = KNeighborsClassifier(n_neighbors=k)
    modelo.fit(X_train_scaled, y_train)

    y_pred = modelo.predict(X_test_scaled)

    print("=== Matriz de Confusión ===")
    print(confusion_matrix(y_test, y_pred))
    print("\n=== Reporte de Clasificación ===")
    print(classification_report(y_test, y_pred))


def entrenar_svm(X, y):

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=41)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    modelo = SVC(kernel='rbf')  # también podés usar otros kernels
    modelo.fit(X_train_scaled, y_train)  # y_train puede tener valores como 10.2, 15.6, etc.

    y_pred = modelo.predict(X_test_scaled)

    print("=== Matriz de Confusión ===")
    print(confusion_matrix(y_test, y_pred))
    print("\n=== Reporte de Clasificación ===")
    print(classification_report(y_test, y_pred))

# --------------------------
# 5. Main
# --------------------------
if __name__ == "__main__":
    datos = cargar_datos_mediciones("datos_mediciones_resp_12s.pkl")
    df = extraer_features_vectoriales(datos)
    #print(df.columns)

    #df = expandir_features(df)
    #print(df.columns)


    # Quitar columnas no numéricas o de etiquetas
    X = np.vstack(df['features'].values)
    y = df['position'].values  # etiqueta

    #bins = [8.0, 10.0, 15.5, 20.0, 22.5, 27.0]  # ajustar según rangos reales
    #etiquetas = [0, 1, 2, 3, 4, 5]      # clases discretas

    #y_clasificado = np.digitize(y, bins) - 1  # -1 para empezar en 0

    # Escalar y PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=50)
    X_pca = pca.fit_transform(X_scaled)


    #entrenar_knn(X_pca, y)
    entrenar_svm(X_pca, y)
