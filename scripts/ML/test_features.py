from src.utils import cargar_desde_pickle
import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix

def convertir_a_dataframe(datos_mediciones):
    """Convierte el dict (clave: tupla, valor: matriz) a DataFrame."""
    filas = []
    for (band, delta_r, angle, position, trial), medicion in datos_mediciones.items():
        filas.append({
            'band': band,
            'delta_r': delta_r,
            'angle': angle,
            'position': position,
            'trial': trial,
            'medicion': medicion
        })
    return pd.DataFrame(filas)

# Funciones para extracción de features de la matriz de medición
def feature_mean(mat):
    return np.mean(mat, axis=0)  # media por columna

def feature_std(mat):
    return np.std(mat, axis=0)

def feature_energy(mat):
    return np.sum(mat**2, axis=0)

def feature_max(mat):
    return np.max(mat, axis=0)

def feature_min(mat):
    return np.min(mat, axis=0)

def calcular_vectores_por_columna(df, funciones_features):
    """
    Aplica cada función a la matriz y guarda el vector resultado en una columna.
    funciones_features: dict con nombre: función
    """
    resultados = []
    for _, row in df.iterrows():
        mat = row['medicion']
        base = {
            'band': row['band'],
            'delta_r': row['delta_r'],
            'angle': row['angle'],
            'position': row['position'],
            'trial': row['trial']
        }
        for nombre, funcion in funciones_features.items():
            base[f"{nombre}_vector"] = funcion(mat)
        resultados.append(base)
    return pd.DataFrame(resultados)

def resumir_vector(vector):
    return {
        'mean': np.mean(vector),
        'std': np.std(vector),
        'min': np.min(vector),
        'max': np.max(vector),
        'skew': skew(vector),
        'kurtosis': kurtosis(vector)
    }

def expandir_features_resumidos(df_features):
    nuevas_filas = []
    for _, row in df_features.iterrows():
        base = {
            'band': row['band'],
            'delta_r': row['delta_r'],
            'angle': row['angle'],
            'trial': row['trial'],
            'position': row['position']
        }

        for key in row.keys():
            if key.endswith('_vector'):
                nombre = key.replace('_vector', '')
                resumen = resumir_vector(row[key])
                for stat_name, valor in resumen.items():
                    base[f"{nombre}_{stat_name}"] = valor
        nuevas_filas.append(base)
    return pd.DataFrame(nuevas_filas)

def downsample_vector(vec, factor):
    return vec[::factor]

def aplicar_downsampling(df_features, factor=8):
    df_downsampled = df_features.copy()
    for col in df_downsampled.columns:
        if col.endswith('_vector'):
            df_downsampled[col] = df_downsampled[col].apply(lambda v: downsample_vector(v, factor))
    return df_downsampled

def expandir_vectores_a_columnas(df_vectores):
    filas_expand = []

    for _, row in df_vectores.iterrows():
        base = {
            'band': row['band'],
            'delta_r': row['delta_r'],
            'angle': row['angle'],
            'trial': row['trial'],
            'position': row['position']
        }

        for col in df_vectores.columns:
            if col.endswith('_vector'):
                nombre = col.replace('_vector', '')
                for i, val in enumerate(row[col]):
                    base[f"{nombre}_{i}"] = val
        filas_expand.append(base)

    return pd.DataFrame(filas_expand)



datos_MA = cargar_desde_pickle('datos_mediciones_MA.pkl')
df_raw = convertir_a_dataframe(datos_MA)

# Elegir qué features calcular
funciones = {
    'media': feature_mean,
    'std': feature_std,
    'energia': feature_energy,
    'max': feature_max,
    'min': feature_min
}

# Calcular features por columna
df_features = calcular_vectores_por_columna(df_raw, funciones)

# Expandir features
df_modelo = expandir_features_resumidos(df_features)

df_down = aplicar_downsampling(df_features, factor=1) 

df_down_features = expandir_vectores_a_columnas(df_down)

# Separar X e y
X = df_down_features.drop(columns=['position', 'band', 'delta_r', 'angle', 'trial'])  # variables
y = df_down_features['position']  # etiqueta

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Escalar
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# k-NN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

# Evaluación
y_pred = knn.predict(X_test_scaled)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))


