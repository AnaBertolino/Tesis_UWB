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
k = 20
recorte = 5*k # muestras recortadas

def cargar_medicion(ruta, key):
    data = scipy.io.loadmat(ruta)
    return data[key]  # Ajusta esto según la estructura del archivo


# Cargo los datos
ruta_raw = "data/Mendeley Data/Raw Radar Data/Bandwidth1/DeltaR=27cm_Angle=0_Band1_Lateral_Trial7.mat"
medicion = cargar_medicion(ruta_raw, "bScan")

idx, _ = slow_time_max_var(medicion)

# Proceso las señales
R_clean = remove_clutter_MA(medicion, k=k)

R_clean_cut = R_clean[recorte:, :]

s_medicion = R_clean[:, idx]
s_medicion_cut = R_clean_cut[:, idx]

tiempo = np.arange(len(s_medicion)) / fs_st

# Figura
fig, axs = plt.subplots(2, 2, figsize=(12, 8))

# Señal antes del recorte
axs[0, 0].plot(tiempo, s_medicion)
axs[0, 0].set_title("Señal completa (sin recorte)")
axs[0, 0].set_xlabel("Tiempo (s)")
axs[0, 0].set_ylabel("Amplitud")

# Matriz antes del recorte
im1 = axs[0, 1].imshow(R_clean, aspect='auto', cmap='viridis')
axs[0, 1].set_title("Matriz R completa")
axs[0, 1].set_xlabel("Índice de fast-time")
axs[0, 1].set_ylabel("Índice slow-time")
plt.colorbar(im1, ax=axs[0, 1], orientation='vertical', fraction=0.046, pad=0.04)

# Señal después del recorte
axs[1, 0].plot(tiempo[recorte:], s_medicion_cut)
axs[1, 0].set_title("Señal recortada desde muestra 150")
axs[1, 0].set_xlabel("Tiempo (s)")
axs[1, 0].set_ylabel("Amplitud")

# Matriz después del recorte
im2 = axs[1, 1].imshow(R_clean_cut, aspect='auto', cmap='viridis')
axs[1, 1].set_title("Matriz R recortada")
axs[1, 1].set_xlabel("Índice de fast-time")
axs[1, 1].set_ylabel("Índice de slow-time")
plt.colorbar(im2, ax=axs[1, 1], orientation='vertical', fraction=0.046, pad=0.04)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

