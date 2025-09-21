# Scripts para procesamiento de datos (Mendeley Data sobre todo)
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import detrend
from src.filters import lowpass_filter, notch_filter, kalman_filter, bandpass_filter, extended_kalman_filter
from src.preprocess import remove_clutter_MA 

def slow_time_max_var(R):
    """
    Encuentra la columna de una matriz con la mayor varianza.

    Parámetros:
    - R: np.array -> Matriz de entrada (N x M).

    Retorna:
    - indice_max_var: int -> Índice de la columna con mayor varianza.
    - varianzas: np.array -> Vector de varianzas de cada columna.
    """
    varianzas = np.var(R, axis=0)  # Calcula la varianza de cada columna
    indice_max_var = np.argmax(varianzas)  # Encuentra el índice de la máxima varianza
    
    return indice_max_var, varianzas

def process_reference(s, fs):
    s_detrend = detrend(s)
    s_filtered = bandpass_filter(s_detrend, fs, 0.2, 1)
    _, ref_kalman = extended_kalman_filter(s_filtered, fs, epsilon_a=0.9, f_norm=0.2, R=2e1, Q=np.diag([1.0, 1.0, 2.0]) * 2e-3)
    ref_kalman = np.array(ref_kalman[:, 0])[:, 0]

    return ref_kalman
    

def process_signal(s, fs, plot=False):
    # Recibe una matriz slow time - fast time y devuelve la señal procesada lista para hacer el espectro

    # Remuevo tendencias lineales
    s_detrend = detrend(s, 1)
    
    # = remove_clutter_MA(s, fs)

    # Me quedo con la señal en slow time de mayor varianza
    max_var_idx, _ = slow_time_max_var(s_detrend)
    s_max_var = s_detrend[:, max_var_idx]

    # Remuevo la media
    s_max_var = s_max_var - np.mean(s_max_var)

    # Aplico filtro pasabandas
    s_filtered = bandpass_filter(s_max_var, fs, 0.15, 1.5)

    _, s_ekf = extended_kalman_filter(s_filtered, fs)
    s_ekf = np.array(s_ekf[:, 0])[:, 0]

    if(plot):
        t = np.arange(len(s_max_var)) / fs
        # Graficar señal filtrada vs original
        plt.figure(figsize=(12, 5))
        plt.plot(t, s_max_var, label="Señal original", alpha=0.5)
        plt.plot(t, s_ekf, label="Señal procesada", linewidth=2)
        plt.legend()
        plt.xlabel("Tiempo (s)")
        plt.ylabel("Amplitud")
        plt.title("Filtro de Kalman aplicado a una señal UWB")
        plt.show(block=False)

    return s_ekf, max_var_idx

