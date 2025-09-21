from src.utils import cargar_desde_pickle
import collections
from src.process import process_reference, process_signal
from src.utils import frecuencias_dominantes
from scipy.signal import welch
import pandas as pd
import numpy as np
from src.filters import bandpass_filter, extended_kalman_filter



df = cargar_desde_pickle("ecg_database_data.pkl")

def segment_signal(signal, target_len, overlap):
    step = int(target_len * (1 - overlap))
    segments = []
    for start in range(0, len(signal) - target_len + 1, step):
        end = start + target_len
        segments.append(signal[start:end])
    return segments

def calculate_freq_resp(signal, fs):
    respiration = process_reference(signal, fs)
    freqs_ref_welch, psd_ref_welch = welch(respiration, fs, nfft=8192, window=('kaiser', 0.7), nperseg=25)
    freq_resp = frecuencias_dominantes(freqs_ref_welch, psd_ref_welch, rango=(0.1, 1), n=1)
    return freq_resp


def calculate_freq_welch(signal, fs):
    s_processed = signal - np.mean(signal)

    # Aplico filtro pasabandas
    s_filtered = bandpass_filter(s_processed, fs, 0.15, 1.5)

    _, s_ekf = extended_kalman_filter(s_filtered, fs)
    s_ekf = np.array(s_ekf[:, 0])[:, 0]

    freqs_welch, psd_welch = welch(s_ekf, fs, nfft=8192, window=('kaiser', 0.7), nperseg=25)
    freq_welch = frecuencias_dominantes(freqs_welch, psd_welch, rango=(0.1, 1), n=1)
    #print(freq_resp)
    return freq_welch

# Lista de nuevos registros
new_rows = []

# Configuración
duration_seconds = 30
overlap = 0.75

for idx, row in df.iterrows():
    fs = row["fs_down"]
    target_samples = int(duration_seconds * fs)

    phase = row["phase"]

    if len(phase) < target_samples:
        continue  # muy corto, descartar

    # Segmentar señales sincronizadas
    phase_segs       = segment_signal(row["phase"], target_samples, overlap)
    respiration_segs = segment_signal(row["respiration"], target_samples, overlap)


    for i in range(len((phase_segs))):
        segment = {
            "person_id": row["person_id"],
            "measurement_position": row["measurement_position"],
            "scenario": row.get("scenario", None),
            "overall_signal_quality": row.get("overall_signal_quality", None),
            "phase": phase_segs[i],
            "respiration": respiration_segs[i],
            "fs_down": fs,
        }
        new_rows.append(segment)

print(f"Segmentación completada. Nuevas filas generadas: {len(new_rows)}")


df_segmented = pd.DataFrame(new_rows)
df_segmented.to_pickle("segmented_ecg_data_30s_75overlap.pkl")