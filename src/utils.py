import numpy as np
import scipy
from scipy.signal import welch
from datetime import datetime
import os
import re
import pickle
from src.preprocess import remove_clutter_MA
from src.process import process_reference


def frecuencias_dominantes(frecuencias, magnitud, rango=(0.1, 0.4), n=1):

    """
    Encuentra las n frecuencias dominantes dentro de un rango específico.

    Parámetros:
    - frecuencias: array de frecuencias.
    - magnitud: array de magnitudes correspondiente a las frecuencias.
    - rango: tupla (min, max) con los límites del rango de interés.
    - n: cantidad de frecuencias dominantes a obtener.

    Retorna:
    - Lista con las n frecuencias dominantes en orden descendente de magnitud.
    """
    # Filtrar frecuencias dentro del rango
    mask = (frecuencias >= rango[0]) & (frecuencias <= rango[1])
    frecuencias_filtradas = frecuencias[mask]
    magnitud_filtrada = magnitud[mask]

    if len(frecuencias_filtradas) == 0:
        raise ValueError("No hay frecuencias en el rango especificado.")

    # Obtener los índices de las n magnitudes más grandes
    idx_top_n = np.argsort(magnitud_filtrada)[-n:][::-1]  # Orden descendente

    return frecuencias_filtradas[idx_top_n]


# Función para cargar mediciones desde un archivo .mat
def cargar_medicion(ruta, key):

    data = scipy.io.loadmat(ruta)

    return data[key]  # Ajusta según la estructura del archivo


def parse_oximeter_txt(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()

    timestamps = []
    heart_rates = []

    for i in range(0, len(lines) - 1, 2):
        time_str = lines[i].strip()
        values = lines[i + 1].strip().split()
        pairs = [(int(values[j]), int(values[j+1])) for j in range(0, len(values), 2)]

        # Filter for value with flag == 1
        valid = [val for val, flag in pairs if flag == 1]
        if valid:
            timestamps.append(datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S.%f"))
            heart_rates.append(valid[0])  # Keep the first valid one

    return timestamps, heart_rates

def less_variance_window_matrix(matriz):
    """
    Selecciona 1/3 de las columnas consecutivas que menos varían entre sí y devuelve su promedio columna a columna.
    """
    n_filas, n_columnas = matriz.shape
    ancho_ventana = n_columnas // 3
    menor_variacion = np.inf
    mejor_inicio = 0

    # Iterar sobre todas las posibles ventanas consecutivas de tamaño ancho_ventana
    for inicio in range(0, n_columnas - ancho_ventana + 1):
        ventana = matriz[:, inicio:inicio + ancho_ventana]

        # Medir cuán similares son las columnas entre sí
        # Opción 1: calcular la varianza por fila y luego promediar
        variacion = np.mean(np.var(ventana, axis=1))

        if variacion < menor_variacion:
            menor_variacion = variacion
            mejor_inicio = inicio

    # Extraer la mejor ventana y promediar las columnas
    mejor_ventana = matriz[:, mejor_inicio:mejor_inicio + ancho_ventana]
    promedio_columnas = np.mean(mejor_ventana, axis=1)

    return promedio_columnas, mejor_ventana

def extraer_info_archivo(nombre):
    match = re.search(r"DeltaR=(\d+(\.\d+)?)cm_Angle=(\d+)_Band(\d+)_(\w+)_Trial(\d+)", nombre)
    if match:
        delta_r, _, angle, band, position, trial = match.groups()
        return float(delta_r), int(angle), f"Bandwidth{band}", position, int(trial)
    return None, None, None, None, None

def cargar_datos_mediciones(data_base, bandas, aplicar_filtrado=True, k=30):
    datos_mediciones = {}
    for banda in bandas:
        raw_dir = os.path.join(data_base, f"Raw Radar Data/{banda}")
        archivos_raw = [f for f in os.listdir(raw_dir) if f.endswith(".mat")]

        for archivo_raw in archivos_raw:
            ruta_raw = os.path.join(raw_dir, archivo_raw)
            medicion = cargar_medicion(ruta_raw, "bScan")
            if aplicar_filtrado:
                medicion = remove_clutter_MA(medicion, k=k)
                medicion = medicion[200:, :]



            delta_r, angle, band, position, trial = extraer_info_archivo(archivo_raw)
            if None in [delta_r, angle, band, position, trial]:
                continue
            key = (band, delta_r, angle, position, trial)
            datos_mediciones[key] = medicion
    return datos_mediciones

def cargar_datos_mediciones_con_frecuencia(data_base, bandas, aplicar_filtrado=True, k=30):
    datos_mediciones = {}

    for banda in bandas:
        raw_dir = os.path.join(data_base, f"Raw Radar Data/{banda}")
        ref_dir = os.path.join(data_base, f"Reference Data/{banda}")
        archivos_raw = [f for f in os.listdir(raw_dir) if f.endswith(".mat")]

        for archivo_raw in archivos_raw:
            ruta_raw = os.path.join(raw_dir, archivo_raw)
            ruta_ref = os.path.join(ref_dir, "Ref_" + archivo_raw)

            # Cargar señal cruda
            medicion = cargar_medicion(ruta_raw, "bScan")
            if aplicar_filtrado:
                medicion = remove_clutter_MA(medicion, k=k)
                medicion = medicion[200:, :]

            # Cargar señal de referencia
            if os.path.exists(ruta_ref):
                referencia = cargar_medicion(ruta_ref, "Ref")[0, :]
                referencia = process_reference(referencia, 1 / 0.325)

                freqs_ref_welch, psd_ref_welch = welch(referencia, 1 / 0.325, nfft=8192, window=('kaiser', 0.7), nperseg=19)
                f_resp = frecuencias_dominantes(freqs_ref_welch, psd_ref_welch, rango=(0.1, 0.4), n=1)
            else:
                f_resp = None

            delta_r, angle, band, position, trial = extraer_info_archivo(archivo_raw)
            if None in [delta_r, angle, band, position, trial]:
                continue

            key = (band, delta_r, angle, position, trial)
            datos_mediciones[key] = {
                "medicion": medicion,
                "frecuencia_respiratoria": f_resp
            }

    return datos_mediciones

def guardar_en_pickle(objeto, nombre_archivo):
    with open(nombre_archivo, 'wb') as f:
        pickle.dump(objeto, f)

def cargar_desde_pickle(nombre_archivo):
    with open(nombre_archivo, 'rb') as f:
        return pickle.load(f)
