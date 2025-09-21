import numpy as np
import adaptivesswt
import numpy as np
import scipy
from scipy.signal import detrend, welch
import matplotlib.pyplot as plt
from src.filters import extended_kalman_filter, kalman_filter, bandpass_filter
from src.utils import less_variance_window_matrix, cargar_medicion
from scipy.interpolate import interp1d

fs = 18.75 #Hz
fs_ref = 1/0.325 #Hz

ruta_raw = "data/Mendeley Data/Raw Radar Data/Bandwidth1/DeltaR=20cm_Angle=0_Band1_Lateral_Trial6.mat"
ruta_ref = "data/Mendeley Data/Reference Data/Bandwidth1/Ref_DeltaR=20cm_Angle=0_Band1_Lateral_Trial6.mat"
referencia = cargar_medicion(ruta_ref, "Ref")[0, :]
referencia = detrend(referencia)
referencia = bandpass_filter(referencia, fs_ref, 0.15, 1)
_, referencia_ekf = extended_kalman_filter(referencia, fs_ref, epsilon_a=0.9, f_norm=0.25, R=2e1, Q=np.diag([1.0, 1.0, 1.0]) * 1e-3)
referencia_ekf = np.array(referencia_ekf[:, 0])[:, 0]
# ruta_raw =  "data/Mendeley Data/Raw Radar Data/Bandwidth1/DeltaR=8cm_Angle=30_Band1_Lateral_Trial1.mat" # Esta es la q funciona bárbaro

data = scipy.io.loadmat(ruta_raw)
signal = data['bScan']


signal_slow_time = signal[:, np.argmax(np.var(signal, axis=0))]
signal_slow_time_raw = signal_slow_time - np.mean(signal_slow_time)

signal_slow_time = bandpass_filter(signal_slow_time_raw, fs, 0.05, 3)

ext_kalman_filtered_out, ext_kalman_filtered_states = extended_kalman_filter(signal_slow_time, fs, 0.99, plot=False)
kalman_filtered = np.array(ext_kalman_filtered_states[:, 0])[:, 0]
kalman_x3 = np.array(ext_kalman_filtered_states[:, 2])[:, 0]


t = np.arange(len(kalman_filtered)) / fs
#kalman_filtered = kalman_filter(signal_slow_time, fs, 0.0001, 1, plot=True)
#plt.figure()
#plt.plot(t, kalman_x3)
#plt.show()


config = adaptivesswt.Configuration(
    min_freq=0.01,
    max_freq=1,
    num_freqs=128,
    ts=1/fs,
    wcf=1,
    wbw=8,
    wavelet_bounds=(-8, 8),
    threshold=1/50,
)

sst, cwt, freqs_adaptive, tail, _ = adaptivesswt.sswt(kalman_filtered, **config.asdict())
espectro_adaptive, ventana = less_variance_window_matrix(np.abs(sst))
espectro_all_adaptive = np.mean(np.abs(sst), axis=1)

freqs_s_welch, psd_s_welch = welch(kalman_filtered, fs, nfft=8192, window=('kaiser', 0.7), nperseg=60)
freqs_ref_welch, psd_ref_welch = welch(referencia_ekf, fs_ref, nfft=8192, window=('kaiser', 0.7), nperseg=19)

interp_psd_reference = interp1d(freqs_adaptive, espectro_adaptive, bounds_error=False, fill_value="extrapolate")
psd_reference_interp = interp_psd_reference(freqs_s_welch)

    # Graficar espectro
plt.figure(figsize=(10, 5))
plt.plot(freqs_adaptive, espectro_adaptive / max(espectro_adaptive), label="Espectro promedio adaptive")
plt.plot(freqs_s_welch, psd_s_welch / max(psd_s_welch), label="Espectro welch")
plt.plot(freqs_ref_welch, psd_ref_welch / max(psd_ref_welch), label="Espectro welch")
plt.plot(t, kalman_x3, label="Kalman x3")
plt.legend(fontsize=22)
plt.xlabel("Frecuencia (Hz)", fontsize=22)
plt.ylabel("Densidad espectral de potencia", fontsize=22)
plt.title("Comparación del espectro de la señal filtrada vs referencia")
plt.show(block=False)
    



#print(ventana.shape)
#print((t[0:len(ventana[0, :])]).shape)

#plt.figure()
#plt.plot(espectro_adaptive)
#plt.show(block=False)
#plt.show()

#plt.figure()
#plt.pcolormesh(t, freqs_adaptive, np.abs(sst), cmap='plasma', shading='gouraud')
#plt.show(block=False)
#plt.show()

#plt.figure()
#plt.pcolormesh(t[0:len(ventana[0, :])], freqs, np.abs(ventana), cmap='plasma', shading='gouraud')
#plt.show(block=False)
#plt.show()