from src.utils import cargar_desde_pickle, cargar_datos_mediciones, frecuencias_dominantes
import pandas as pd
import numpy as np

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
from sklearn.metrics import mean_squared_error, r2_score
from src.process import process_signal
import matplotlib.pyplot as plt
from src.analysis import fft_spectrum
from scipy.interpolate import interp1d
from scipy.signal import detrend, welch


def extraer_features_vectoriales(datos_mediciones):
    rows = []

    for (band, delta_r, angle, position, trial, data_type), contenido in datos_mediciones.items():
        matriz = np.array(contenido['medicion'])
        vector = matriz.ravel()
        f_resp = contenido.get('frecuencia_respiratoria', None)
        signal, _ = process_signal(matriz, 18.25)

        fft_spec, freqs = fft_spectrum(signal, 18.25, window="hanning",plot=False)
        freqs_s_welch, psd_s_welch = welch(signal, 18.25, nfft=8192, window=('kaiser', 0.7), nperseg=60)
        f_dom = frecuencias_dominantes(freqs_s_welch, psd_s_welch, rango=(0.1, 0.4), n=1)

        # Define your fixed frequency range and number of points
        min_freq = 0.1
        max_freq = 0.4
        num_spectral_features = 100 # Choose a fixed number, e.g., 91 to get 96 with 5 basic features.
                                # The actual number will depend on your desired resolution.

        # Create an interpolator function
        # kind='linear' is common, 'cubic' or 'slinear' can also be used
        interp_func = interp1d(freqs, fft_spec, kind='linear', fill_value="extrapolate")

        # Create a new, fixed set of frequencies to sample
        fixed_freq_points = np.linspace(min_freq, max_freq, num_spectral_features)

        # Get the interpolated spectral features
        interpolated_fft_features = interp_func(fixed_freq_points)


        # Cálculo de features básicos
        media = np.mean(matriz, axis=1)
        varianza = np.var(matriz, axis=1)
        energia = np.sum(matriz**2, axis=1)
        maximo = np.max(matriz, axis=1)
        minimo = np.min(matriz, axis=1)
        # Concatenate all features
        #features = [media, varianza, energia, maximo, minimo]
        features = np.concatenate([media, varianza, energia, maximo, minimo])

        # Ensure these basic features are also treated as an array for concatenation
        features = np.array(features)

        features_vector = np.concatenate([features, interpolated_fft_features])

        # Append features_vector to your list that builds df['features']
        # Example (assuming you have a list called `all_features_vectors`):
        # all_features_vectors.append(features_vector)

        # Calcular features por fila (slow time)
        '''
        media = np.mean(matriz, axis=1)
        varianza = np.var(matriz, axis=1)
        energia = np.sum(matriz**2, axis=1)
        maximo = np.max(matriz, axis=1)
        minimo = np.min(matriz, axis=1)
        
        media = np.mean(signal)
        varianza = np.var(signal)
        energia = np.sum(signal**2)
        maximo = np.max(signal)
        minimo = np.min(signal)

        media = np.mean(psd_s_welch)
        varianza = np.var(psd_s_welch)
        energia = np.sum(psd_s_welch**2)
        maximo = np.max(psd_s_welch)
        minimo = np.min(psd_s_welch)


        # Podés agregar entropía si querés
        indices = (freqs>0.1) & (freqs<0.4)
        # Concatenar todos los vectores → (slow_time * #features,)
        features = [media, varianza, energia, maximo, minimo]
        features = np.concatenate([features, fft_spec[indices]])
        #features = [media, varianza, energia, maximo, minimo]
        '''

        rows.append({
            'band': band,
            'delta_r': delta_r,
            'angle': angle,
            'position': position,
            'trial': trial,
            'data_type': data_type,
            'f_resp': f_resp,
            'f_dom': f_dom,
            'features': features
        })

    return pd.DataFrame(rows)


def entrenar_svr(X, y, y2):

    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)

    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

    pca = PCA(n_components=30)
    X_pca = pca.fit_transform(X_scaled)

    n_features = X.shape[0]
    # Calcular valores singulares (sigma) para luego graficar
    sigma = np.sqrt(pca.explained_variance_ * (n_features - 1))

    X_train, X_test, y_train, y_test = train_test_split(X_pca, y_scaled, test_size=0.3, random_state=42)

    modelo = SVR(kernel='rbf', C=1000, epsilon=10, gamma=0.00001)
    modelo.fit(X_train, y_train)

    y_pred_scaled = modelo.predict(X_test)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    y_test_real = scaler_y.inverse_transform(y_test.reshape(-1, 1)).ravel()

    #print("MSE SVR:", mean_squared_error(y_test_real, y_pred))
    #print("MSE Welch:", mean_squared_error(y_test_real, y2))
    #print("R2:", r2_score(y_test_real, y_pred))
    print("Forma de y_test real:", y_test_real.shape)
    print("Forma de y_pred:", y_pred.shape)
    print("Forma de y2:", y2.shape)

    graficar(y_test_real, y_pred, y2, sigma, n_features, titulo="Análisis PCA y error")



def graficar(y_real, y_pred, y2, sigma, n_features, titulo="Comparación de frecuencia respiratoria"):
    # Ordenar por valor real
    orden = np.argsort(y_real)
    y_real_sorted = y_real[orden]
    y_pred_sorted = y_pred[orden]
    y2_sorted = y2[orden]

    print("MSE SVR:", mean_squared_error(y_real_sorted, y_pred_sorted))
    print("MSE Welch:", mean_squared_error(y_real_sorted, y2_sorted))

    # Calcular errores absolutos
    error_pred = np.abs((y_real_sorted - y_pred_sorted) / y_real_sorted)
    error_y2 = np.abs((y_real_sorted - y2_sorted) / y_real_sorted)
    print("MRE SVR:", np.mean(error_pred))
    print("MRE Welch:", np.mean(error_y2))

    plt.figure()

    plt.scatter(y_real_sorted, y_pred_sorted)
    plt.scatter(y_real_sorted, y2_sorted)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--')
    plt.xlabel("Real freq_resp")
    plt.ylabel("Predicted freq_resp")
    plt.show()
    # Crear figura con 3 subplots en una columna
    fig, axs = plt.subplots(3, 1, figsize=(12, 12), sharex=False)

    # Primer gráfico: comparación de señales
    axs[0].plot(y_real_sorted, label="Valor real (f_resp)", linewidth=2)
    axs[0].plot(y_pred_sorted, label="Valor estimado (SVR)", linestyle='--')
    axs[0].plot(y2_sorted, label="Valor estimado con Welch")
    axs[0].set_ylabel("Frecuencia respiratoria (Hz o BPM)")
    axs[0].set_title(titulo)
    axs[0].legend()
    axs[0].grid(True)

    # Segundo gráfico: valores singulares
    axs[1].plot(np.arange(1, len(sigma) + 1), sigma, marker='o')
    axs[1].set_xlabel("Número de componente principal")
    axs[1].set_ylabel("Valor de sigma")
    axs[1].set_title("Valores singulares por componente")
    axs[1].grid(True)

    # Tercer gráfico: errores absolutos
    axs[2].plot(error_pred, label="MRE SVR", color='tab:red')
    axs[2].plot(error_y2, label="MRE Welch", color='tab:purple')
    axs[2].set_xlabel("Índice de muestra (ordenado por f_resp real)")
    axs[2].set_ylabel("Error absoluto")
    axs[2].set_title("Error absoluto en frecuencia respiratoria")
    axs[2].legend()
    axs[2].grid(True)

    # Ajuste final
    plt.tight_layout()
    plt.show

def generar_datos_lineales_prueba(num_samples=100, num_features=5, noise_level=0.5):
    """
    Genera datos sintéticos con una relación lineal para probar una regresión.

    Args:
        num_samples (int): Número de muestras a generar.
        num_features (int): Número de características (columnas) para X.
        noise_level (float): Magnitud del ruido aleatorio añadido a y.

    Returns:
        tuple: (X, y) donde X son las características y y son los valores objetivo.
    """
    # Generar características X aleatorias
    X = np.random.rand(num_samples, num_features) * 10 # Valores entre 0 y 10

    # Generar coeficientes aleatorios para la relación lineal
    # Se genera un coeficiente por cada feature
    coeficientes = np.random.rand(num_features) * 2 - 1 # Valores entre -1 y 1
    
    # Generar un término de intercepción
    intercepcion = np.random.rand() * 5 

    # Calcular y basándose en la relación lineal y añadir ruido
    # y = X * coeficientes + intercepcion + ruido
    y = np.dot(X, coeficientes) + intercepcion + np.random.randn(num_samples) * noise_level

    print(f"Datos de prueba generados: {num_samples} muestras, {num_features} características.")
    print(f"Dimensiones de X: {X.shape}")
    print(f"Dimensiones de y: {y.shape}")

    return X, y


if __name__ == "__main__":
    datos = cargar_desde_pickle("datos_mediciones_resp_15s_segments.pkl")
    
    df = extraer_features_vectoriales(datos)

    X = np.vstack(df['features'].values)
    y = df['f_resp'].values  # etiqueta
    y2 = df['f_dom'].values

    print(y)
    print(y2)

    #X, y = generar_datos_lineales_prueba()

    print("Forma de X:", X.shape)
    print("Forma de y:", y.shape)
    print("Forma de y2:", y2.shape)
    entrenar_svr(X, y, y2)

