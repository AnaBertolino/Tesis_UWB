import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch, detrend
from src.filters import kalman_filter, bandpass_filter, extended_kalman_filter,  notch_filter
from src.preprocess import remove_clutter_MA
from src.utils import frecuencias_dominantes
import scipy.io
from scipy.interpolate import interp1d
from src.process import process_reference, process_signal, slow_time_max_var

# PARÁMETROS FIJOS
fs_st = 18.75 #Hz
fs_ref = 1/0.325 #Hz

def cargar_medicion(ruta, key):
    data = scipy.io.loadmat(ruta)
    return data[key]  # Ajusta esto según la estructura del archivo


# Cargo los datos
ruta_raw = "data/Mendeley Data/Raw Radar Data/Bandwidth1/DeltaR=27cm_Angle=0_Band1_Lateral_Trial7.mat"
ruta_ref = "data/Mendeley Data/Reference Data/Bandwidth1/Ref_DeltaR=27cm_Angle=0_Band1_Lateral_Trial7.mat"

medicion = cargar_medicion(ruta_raw, "bScan")
referencia = cargar_medicion(ruta_ref, "Ref")[0, :]

# Proceso las señales
s, idx = process_signal(medicion, fs_st)
s_ref = process_reference(referencia, fs_ref)

s_medicion = medicion[:, idx]

# Calculo los espectros
freqs_reference, psd_reference = welch(s_ref, fs_ref, nfft=8192, window=('kaiser', 0.7), nperseg=19)
freqs_signal, psd_filtered = welch(s, fs_st, nfft=8192, window=('kaiser', 0.7), nperseg=60)

t_s = np.arange(len(s)) / fs_st
t_ref = np.arange(len(s_ref)) /fs_ref


plt.figure()
plt.plot(t_s, (s_medicion - np.mean(s_medicion)) / max(s_medicion - np.mean(s_medicion)), label="Medición cruda", alpha=0.5)
plt.plot(t_ref, (referencia - np.mean(referencia)) / max(referencia - np.mean(referencia)), label="Referencia cruda")
plt.show()


plt.figure()
plt.plot(t_s, (s - np.mean(s)) / max(s - np.mean(s)), label="Medición procesada")
plt.plot(t_s, (s_medicion - np.mean(s_medicion)) / max(s_medicion - np.mean(s_medicion)), label="Medición cruda", alpha=0.5)
plt.plot(t_ref, (s_ref - np.mean(s_ref)) / max(s_ref - np.mean(s_ref)), label="Referencia Procesada")
plt.legend()
plt.show()