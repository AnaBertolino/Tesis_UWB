import os
import scipy.io
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import re
from sklearn.metrics import mean_squared_error
from scipy.signal import detrend, welch
import scipy.signal as sp

# Importar funciones de procesamiento
from src.preprocess import remove_clutter_MA 
from src.utils import frecuencias_dominantes, cargar_medicion
from src.analysis import fft_spectrum, music_spectrum, esprit_spectrum
from src.filters import lowpass_filter, notch_filter, kalman_filter, bandpass_filter, extended_kalman_filter
from src.process import process_reference, process_signal, slow_time_max_var

# Definir métricas de error
def mse(y_true, y_pred):
    return mean_squared_error([y_true], [y_pred])

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error([y_true], [y_pred]))

def mae(y_true, y_pred):
    return np.abs(y_true - y_pred)

def mre(y_true, y_pred):
    return np.abs((y_true - y_pred) / y_true)

def acc(y_true, y_pred):
    return 1 - np.abs((y_true - y_pred) / y_true)  # Precisión relativa

METRICAS = {
    "MSE": mse,
    "RMSE": rmse,
    "MAE": mae,
    "MRE": mre,
    "ACC": acc
}

# Seleccionar la métrica a utilizar
METRICA = "MRE"  # Cambia esto según lo que necesites

# Parámetros fijos
fs_st = 18.75  # Frecuencia de muestreo slow time
fs_ref = 1 / 0.325  # Frecuencia de muestreo de referencia

# Directorios base
data_base = "data/Mendeley Data/"
bandas = ["Bandwidth1", "Bandwidth2", "Bandwidth3"]

# Cargar señales de referencia de calibración
calibration_base = os.path.join(data_base, "Calibration Data")
calibration_ref = {}

for angle_folder in ["Angle=0", "Angle=30"]:
    angle = int(angle_folder.split("=")[1])  # Extraer el ángulo (0 o 30)
    path = os.path.join(calibration_base, angle_folder)

    for file in os.listdir(path):
        match = re.search(r"Calibration_Band(\d+)_DeltaR=(\d+)cm", file)
        if match:
            band, delta_r = match.groups()
            band = f"Bandwidth{band}"
            delta_r = float(delta_r)

            ruta_calibracion = os.path.join(path, file)
            calibration_ref[(band, delta_r, angle)] = cargar_medicion(ruta_calibracion, "bScan")


# Función para extraer información del nombre del archivo
def extraer_info_archivo(nombre):
    match = re.search(r"DeltaR=(\d+(\.\d+)?)cm_Angle=(\d+)_Band(\d+)_(\w+)_Trial(\d+)", nombre)
    if match:
        delta_r, _, angle, band, position, trial = match.groups()
        return float(delta_r), int(angle), f"Bandwidth{band}", position, int(trial)
    return None, None, None, None, None

# Lista para almacenar resultados
resultados = []

# Iterar sobre cada ancho de banda
for banda in bandas:
    raw_dir = os.path.join(data_base, f"Raw Radar Data/{banda}")
    ref_dir = os.path.join(data_base, f"Reference Data/{banda}")

    archivos_raw = [f for f in os.listdir(raw_dir) if f.endswith(".mat")]

    for archivo_raw in archivos_raw:
        ruta_raw = os.path.join(raw_dir, archivo_raw)
        archivo_ref = archivo_raw.replace("DeltaR", "Ref_DeltaR")
        ruta_ref = os.path.join(ref_dir, archivo_ref)

        if not os.path.exists(ruta_ref):
            print(f"Archivo de referencia no encontrado para: {archivo_raw}")
            continue

        # Cargar datos
        medicion = cargar_medicion(ruta_raw, "bScan")
        referencia = cargar_medicion(ruta_ref, "Ref")[0, :]

        # Extraer metadatos del archivo
        delta_r, angulo, banda, posicion, trial = extraer_info_archivo(archivo_raw)

        # Procesar señales
        s, _ = process_signal(medicion, fs_st)
        s_ref = process_reference(referencia, fs_ref)

        #freqs_s, psd_s = welch(s, fs_st, nfft=128, window=('kaiser', 0.7), nperseg=60)
        #freqs_ref, psd_ref = welch(s_ref, fs_ref, nfft=128, window=('kaiser', 0.7), nperseg=19)

        #freqs_s, psd_s = fft_spectrum(s, fs_st, "hanning", plot=False)
        #freqs_ref, psd_ref = fft_spectrum(s_ref, fs_ref, "hanning", plot=False)

        freqs_s, psd_s = music_spectrum(s, fs_st, 3, plot=False)
        freqs_ref, psd_ref = music_spectrum(s_ref, fs_ref, 3, plot=False)

        f_dom = esprit_spectrum(s, fs_st, 1, plot=False)
        f_ref = esprit_spectrum(s_ref, fs_ref, 1, plot=False)


        #f_dom = frecuencias_dominantes(freqs_s, psd_s, rango=(0.1, 0.4), n=1)
        #f_ref = frecuencias_dominantes(freqs_ref, psd_ref, rango=(0.1, 0.4), n=1)

        # Calcular error usando la métrica seleccionada
        error = METRICAS[METRICA](f_ref[0], f_dom[0])

        # Guardar resultado
        resultados.append([archivo_raw, banda, delta_r, angulo, posicion, trial, error, f_ref[0], f_dom[0]])


# Convertir a DataFrame
df_resultados = pd.DataFrame(resultados, columns=["Archivo", "Banda", "DeltaR", "Ángulo", "Posición", "Trial", METRICA, "F_ref", "F_dom"])

mre_por_banda = (
    df_resultados
    .groupby("Banda")
    .apply(lambda grupo: np.mean(np.abs((grupo["F_dom"] - grupo["F_ref"]) / grupo["F_ref"])))
    .reset_index(name="MRE")
)

print(mre_por_banda)