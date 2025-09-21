import os
import numpy as np
from scipy.signal import welch
from src.utils import guardar_en_pickle, cargar_medicion, remove_clutter_MA, process_reference, frecuencias_dominantes, extraer_info_archivo # Assuming these are defined in your src.utils
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt


import os
import re
import pandas as pd
from scipy.io import loadmat
import numpy as np
from scipy.signal import decimate
from src.process import process_reference, process_signal
from src.utils import frecuencias_dominantes
from scipy.signal import welch
import matplotlib.pyplot as plt
from src.filters import bandpass_filter, extended_kalman_filter

def index_dataset_files(dataset_root):
    mat_files = []

    for root, _, files in os.walk(dataset_root):
        for fname in files:
            if fname.endswith('.mat') and 'DATASET_' in fname:
                full_path = os.path.join(root, fname)

                # Extraer time_str del nombre del archivo
                match = re.search(r'DATASET_(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', fname)
                if not match:
                    print(f"[!] No se pudo extraer fecha de {fname}")
                    continue
                time_str = match.group(1)

                # Extraer person_id del path o del nombre del archivo
                person_match = re.search(r'Person\s?(\d+)', fname)
                if not person_match:
                    print(f"[!] No se pudo extraer Person de {fname}")
                    continue
                person_id = int(person_match.group(1))

                # Extraer measurement_position desde el path
                measurement_position = os.path.basename(root)  # última carpeta

                mat_files.append({
                    "full_path": full_path,
                    "time_str": time_str,
                    "person_id": person_id,
                    "measurement_position": measurement_position
                })

    return pd.DataFrame(mat_files)

def compute_phase(I, Q):
    return np.arctan2(Q, I)

dataset_root = "data/dataset_shi/datasets"  # raíz donde están todas las carpetas measurement_data_person_X
files_df = index_dataset_files(dataset_root)


s_time_shift = 10
# leés el excel con las 11 sheets y unís todo en un df
excel_path = "data/dataset_shi/overview_and_rating.xlsx"
dfs = []
for i in range(1, 12):
    sheet_df = pd.read_excel(excel_path, sheet_name=f"Person {i}")
    sheet_df["person_id"] = i
    dfs.append(sheet_df)
meta_df = pd.concat(dfs, ignore_index=True)

# merge entre files y metadata
merged_df = files_df.merge(meta_df, left_on=["time_str", "person_id"],
                           right_on=["Time", "person_id"], how="left")

# procesar cada archivo
rows = []
i = 0
for _, row in merged_df.iterrows():
    mat = loadmat(row["full_path"])
    
    Fs = float(mat["Fs"].squeeze())
    radar_I = mat["radar_I"].squeeze()
    radar_Q = mat["radar_Q"].squeeze()
    phase = compute_phase(radar_I, radar_Q)

    respiration_og = mat["respiration"].squeeze()
    ecg = mat["ecg_lead2"].squeeze()
    pcg = mat["pcg_audio"].squeeze()
    
    down_factor = int(Fs // 20)  # por ejemplo bajar a 200 Hz
    if down_factor > 1:
        phase = decimate(phase, down_factor)
        respiration_og = decimate(respiration_og, down_factor)
        ecg = decimate(ecg, down_factor)
        pcg = decimate(pcg, down_factor)
        Fs_down = Fs / down_factor
    else:
        Fs_down = Fs
    
    # llamar a tu función de frecuencia respiratoria
    respiration = process_reference(respiration_og, Fs_down)
    freqs_ref_welch, psd_ref_welch = welch(respiration, Fs_down, nfft=8192, window=('kaiser', 0.7), nperseg=50)
    freq_resp = frecuencias_dominantes(freqs_ref_welch, psd_ref_welch, rango=(0.1, 1), n=1)

    s_processed = phase - np.mean(phase)

    # Aplico filtro pasabandas
    s_filtered = bandpass_filter(s_processed, Fs_down, 0.15, 1.5)

    _, s_ekf = extended_kalman_filter(s_filtered, Fs_down)
    s_ekf = np.array(s_ekf[:, 0])[:, 0]

    freqs_welch, psd_welch = welch(respiration, Fs_down, nfft=8192, window=('kaiser', 0.7), nperseg=50)
    freq_welch = frecuencias_dominantes(freqs_welch, psd_welch, rango=(0.1, 1), n=1)
    #print(freq_resp)

    augmented_medicion = np.array(s_ekf, copy=True)
    l = len(s_ekf)
    shifts = np.array([int(-np.ceil(l/30)), int(-np.ceil(l/20)), int(-np.ceil(l/10)), int(np.ceil(l/10)), int(np.ceil(l/20)), int(np.ceil(l/30))])

    #print(shifts)
    for s_time_shift in shifts:
        shifted_temp = np.zeros_like(s_ekf)
        if s_time_shift > 0: # Shift down (forward in slow time)
            shifted_temp[s_time_shift:] = augmented_medicion[:l - s_time_shift]
        else: # Shift up (backward in slow time)
            shifted_temp[:l + s_time_shift] = augmented_medicion[-s_time_shift:]
        augmented_medicion = shifted_temp

        rows.append({
        "person_id": row["person_id"],
        "time_str": row["time_str"],
        "measurement_position": row["measurement_position"],
        "scenario": row.get("Scenario", None),
        "overall_signal_quality": row.get("Overall Signal Quality", None),
        "phase": augmented_medicion,
        "s_ekf": s_ekf,
        "respiration": respiration,
        "ecg": ecg,
        "pcg": pcg,
        "fs_down": Fs_down,
        "freq_resp": freq_resp,
        "freq_welch": freq_welch
    })
    
    rows.append({
        "person_id": row["person_id"],
        "time_str": row["time_str"],
        "measurement_position": row["measurement_position"],
        "scenario": row.get("Scenario", None),
        "overall_signal_quality": row.get("Overall Signal Quality", None),
        "phase": s_ekf,
        "s_ekf": s_ekf,
        "respiration": respiration,
        "ecg": ecg,
        "pcg": pcg,
        "fs_down": Fs_down,
        "freq_resp": freq_resp,
        "freq_welch": freq_welch
    })

'''
    if (i == 13):
        plt.figure()
        plt.plot(respiration_og)
        plt.plot(respiration)
        plt.show()

        plt.figure()
        plt.plot(freqs_ref_welch, psd_ref_welch)
        plt.show()
    i+=1
'''
final_df = pd.DataFrame(rows)
final_df.to_pickle("processed_data_time_augmented.pkl")

