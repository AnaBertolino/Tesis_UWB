from src.utils import cargar_desde_pickle
import collections
from src.process import process_reference, process_signal
from src.utils import frecuencias_dominantes
from scipy.signal import welch
import pandas as pd
import numpy as np
from src.filters import bandpass_filter, extended_kalman_filter
import glob


def calculate_freq_resp(signal, fs, nperseg=25):
    respiration = process_reference(signal, fs)
    freqs_ref_welch, psd_ref_welch = welch(respiration, fs, nfft=16000, window=('kaiser', 0.7), nperseg=nperseg)
    freq_resp = frecuencias_dominantes(freqs_ref_welch, psd_ref_welch, rango=(0.1, 1), n=1)
    return freq_resp


def calculate_freq_welch(signal, fs, nperseg=25):
    s_processed = signal - np.mean(signal)

    # Aplico filtro pasabandas
    s_filtered = bandpass_filter(s_processed, fs, 0.15, 1.5)

    _, s_ekf = extended_kalman_filter(s_filtered, fs)
    s_ekf = np.array(s_ekf[:, 0])[:, 0]

    freqs_welch, psd_welch = welch(s_ekf, fs, nfft=16000, window=('kaiser', 0.7), nperseg=nperseg)
    freq_welch = frecuencias_dominantes(freqs_welch, psd_welch, rango=(0.1, 1), n=1)
    #print(freq_resp)
    return freq_welch, s_ekf


# --- Función principal para procesar todos los archivos ---
def process_segmented_files(file_pattern, nperseg_ratio=0.1):
    """
    Procesa archivos pkl segmentados, calcula métricas de frecuencia y guarda los resultados.

    Args:
        file_pattern (str): Patrón para encontrar los archivos, por ejemplo, "segmented_ecg_data_*.pkl".
        nperseg_ratio (float): El porcentaje del largo de la señal a usar para nperseg.
    """
    file_list = glob.glob(file_pattern)

    if not file_list:
        print(f"No se encontraron archivos con el patrón: {file_pattern}")
        return

    for file_path in file_list:
        print(f"Procesando archivo: {file_path}")
        df = pd.read_pickle(file_path)

        new_data = []

        for idx, row in df.iterrows():
            signal_length = len(row["phase"])
            fs = row["fs_down"]
            # Calcular nperseg como el 10% de la longitud de la señal, redondeado a un entero
            nperseg = int(signal_length * nperseg_ratio)
            
            # Asegurar que nperseg sea al menos 1
            if nperseg < 1:
                nperseg = 1
            
            
            # Calcular las métricas
            try:
                f_resp = calculate_freq_resp(row["respiration"], fs, nperseg)
                f_welch, s_ekf = calculate_freq_welch(row["phase"], fs, nperseg)
            except Exception as e:
                print(f"Error al calcular métricas para el segmento {idx} en {file_path}: {e}")
                f_resp = np.nan
                f_welch = np.nan

            # Crear un nuevo diccionario para el segmento con las métricas añadidas
            segment_data = row.to_dict()
            segment_data["f_resp"] = f_resp
            segment_data["f_welch"] = f_welch
            segment_data["s_ekf"] = s_ekf
            new_data.append(segment_data)

        # Crear un nuevo DataFrame con las métricas y guardar
        df_fresp = pd.DataFrame(new_data)
        new_file_path = file_path.replace(".pkl", "_fresp.pkl")
        df_fresp.to_pickle(new_file_path)
        print(f"Archivo guardado en: {new_file_path}")

# --- Ejecución del script ---
if __name__ == "__main__":
    # Define el patrón de los archivos a procesar
    file_pattern_to_process = "segmented_ecg_data_*.pkl"
    # Llama a la función principal
    process_segmented_files(file_pattern_to_process)