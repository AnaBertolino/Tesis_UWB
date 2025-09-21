import adaptivesswt
import numpy as np
import scipy
import matplotlib.pyplot as plt
from src.filters import extended_kalman_filter, kalman_filter, bandpass_filter
from src.process import process_signal
from scipy.signal import spectrogram

# Carga de señal
ruta_raw = "data/Mendeley Data/Raw Radar Data/Bandwidth2/DeltaR=15.5cm_Angle=30_Band2_Lateral_Trial1.mat"
data = scipy.io.loadmat(ruta_raw)
signal_raw = data['bScan']
fs = 18.75  # Hz

signal_slow_time = signal_raw[:, np.argmax(np.var(signal_raw, axis=0))]
signal_slow_time_raw = signal_slow_time - np.mean(signal_slow_time)

signal_slow_time = bandpass_filter(signal_slow_time_raw, fs, 0.05, 3)

ext_kalman_filtered_out, ext_kalman_filtered_states = extended_kalman_filter(signal_slow_time, fs, 0.99, plot=False)
kalman_filtered = np.array(ext_kalman_filtered_states[:, 0])[:, 0]
kalman_x3 = np.array(ext_kalman_filtered_states[:, 2])[:, 0]


# Preprocesamiento
signal, _ = process_signal(signal_raw, fs)
t = np.arange(len(signal)) / fs


# Adaptivesswt setup
config = adaptivesswt.Configuration(
    min_freq=0.01,
    max_freq=1,
    num_freqs=128,
    ts=1 / fs,
    wcf=1,
    wbw=8,
    wavelet_bounds=(-8, 8),
    threshold=1 / 50,
)
sst, cwt, freqs, tail, _ = adaptivesswt.sswt(signal, **config.asdict())

# Espectrograma clásico
f_spec, t_spec, Sxx = spectrogram(signal, fs=fs, nperseg=256, noverlap=128)
print(t_spec)
print(t)

# Figura con 3 subplots

fig, axs = plt.subplots(nrows=3, figsize=(14, 7), sharex=True)

# Parámetros de fuente
title_fontsize = 16
label_fontsize = 14
tick_fontsize = 12

# Señal en el tiempo
axs[0].plot(t, signal)
axs[0].set_title("Señal en el tiempo", fontsize=title_fontsize)
axs[0].set_ylabel("Amplitud", fontsize=label_fontsize)
axs[0].set_xlabel("Tiempo [s]", fontsize=label_fontsize)

# Espectrograma clásico
pcm1 = axs[1].pcolormesh(t_spec, f_spec, np.abs(Sxx), cmap='plasma', shading='gouraud')
axs[1].set_title("Espectrograma clásico", fontsize=title_fontsize)
axs[1].set_ylabel("Frecuencia [Hz]", fontsize=label_fontsize)
axs[1].set_xlabel("Tiempo [s]", fontsize=label_fontsize)
axs[1].set_ylim(0, 1)

# Transformada adaptiva
pcm2 = axs[2].pcolormesh(t, freqs, np.abs(sst), cmap='plasma', shading='gouraud')
axs[2].set_title("Transformada Adaptiva (ASSWT)", fontsize=title_fontsize)
axs[2].set_ylabel("Frecuencia [Hz]", fontsize=label_fontsize)
axs[2].set_xlabel("Tiempo [s]", fontsize=label_fontsize)
axs[2].set_ylim(0, 1)

# Ajuste de ejes y tamaño de ticks
for ax in axs:
    ax.set_xlim(t[0], t[-1])
    ax.tick_params(axis='both', labelsize=tick_fontsize)

plt.tight_layout()
plt.show()
