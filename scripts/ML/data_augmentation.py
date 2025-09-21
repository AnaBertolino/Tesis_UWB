import os
import numpy as np
from scipy.signal import welch
from src.utils import guardar_en_pickle, cargar_medicion, remove_clutter_MA, process_reference, frecuencias_dominantes, extraer_info_archivo # Assuming these are defined in your src.utils
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt


def aplicar_aumento_datos(medicion, s_time_shift=0, s_range_shift=0,
                           apply_amplitude_warping=False, num_control_points=5,
                           amplitude_scale_range=(0.7, 1.3), warping_axis='slow_time',
                           padding_value=0):
    """
    Apply time, range shifts, and/or amplitude warping to a measurement matrix.

    Args:
        medicion (np.ndarray): The measurement matrix (slow time x fast time).
        s_time_shift (int): The number of samples to shift along the slow time axis (rows).
                            Positive shifts move data down (forward in slow time).
        s_range_shift (int): The number of samples to shift along the fast time axis (columns).
                            Positive shifts move data to the right (further in range).
        apply_amplitude_warping (bool): If True, apply amplitude warping.
        num_control_points (int): Number of control points for amplitude warping curve.
        amplitude_scale_range (tuple): (min_factor, max_factor) for amplitude scaling.
        warping_axis (str): 'slow_time' or 'fast_time'. Axis along which to apply warping.
        padding_value (float): The value to use for zero-padding.

    Returns:
        np.ndarray: The augmented measurement matrix.
    """
    rows, cols = medicion.shape
    augmented_medicion = np.array(medicion, copy=True) # Start with a copy of the original for modifications

    # 1. Apply Time Shift
    if s_time_shift != 0:
        shifted_temp = np.full((rows, cols), padding_value, dtype=medicion.dtype)
        if s_time_shift > 0: # Shift down (forward in slow time)
            shifted_temp[s_time_shift:, :] = augmented_medicion[:rows - s_time_shift, :]
        else: # Shift up (backward in slow time)
            shifted_temp[:rows + s_time_shift, :] = augmented_medicion[-s_time_shift:, :]
        augmented_medicion = shifted_temp

    # 2. Apply Range Shift
    if s_range_shift != 0:
        shifted_temp = np.full((rows, cols), padding_value, dtype=medicion.dtype)
        if s_range_shift > 0: # Shift right (further in range)
            shifted_temp[:, s_range_shift:] = augmented_medicion[:, :cols - s_range_shift]
        else: # Shift left (closer in range)
            shifted_temp[:, :cols + s_range_shift] = augmented_medicion[:, -s_range_shift:]
        augmented_medicion = shifted_temp

    # 3. Apply Amplitude Warping
    if apply_amplitude_warping:
        if warping_axis == 'slow_time':
            axis_len = rows
        elif warping_axis == 'fast_time':
            axis_len = cols
        else:
            raise ValueError("warping_axis must be 'slow_time' or 'fast_time'")

        # Generate control points for the amplitude curve
        x_control_points = np.linspace(0, axis_len - 1, num_control_points)
        y_control_points = np.random.uniform(amplitude_scale_range[0], amplitude_scale_range[1], num_control_points)

        # Create the interpolation function
        # Using 'cubic' for smoother curve, can use 'linear' for simpler.
        interpolation_function = interp1d(x_control_points, y_control_points, kind='cubic', bounds_error=False, fill_value="extrapolate")

        # Generate the full-length amplitude curve
        full_axis_points = np.arange(axis_len)
        amplitude_curve = interpolation_function(full_axis_points)

        # Ensure the amplitude curve doesn't go below zero or too high if extrapolating
        amplitude_curve = np.clip(amplitude_curve, amplitude_scale_range[0], amplitude_scale_range[1])

        # Apply the curve to the measurement matrix
        if warping_axis == 'slow_time':
            # Reshape curve to be (rows, 1) for broadcasting
            augmented_medicion = augmented_medicion * amplitude_curve[:, np.newaxis]
        else: # 'fast_time'
            # Reshape curve to be (1, cols) for broadcasting
            augmented_medicion = augmented_medicion * amplitude_curve[np.newaxis, :]

    return augmented_medicion


#def cargar_datos_mediciones_con_frecuencia_con_aumento(data_base, bandas, aplicar_filtrado=True, k=30, s_time_shift=20, s_range_shift=60):
    """
    Loads radar measurements and applies data augmentation.

    Args:
        data_base (str): Base directory for data.
        bandas (list): List of bandwidths to process.
        aplicar_filtrado (bool): Whether to apply clutter removal.
        k (int): Window size for the clutter removal filter.
        s_time_shift (int): Number of samples for time shift augmentation.
        s_range_shift (int): Number of samples for range shift augmentation.

    Returns:
        dict: A dictionary of measurement data, including augmented versions.
    """
    datos_mediciones = {}

    for banda in bandas:
        raw_dir = os.path.join(data_base, f"Raw Radar Data/{banda}")
        ref_dir = os.path.join(data_base, f"Reference Data/{banda}")
        archivos_raw = [f for f in os.listdir(raw_dir) if f.endswith(".mat")]

        for archivo_raw in archivos_raw:
            ruta_raw = os.path.join(raw_dir, archivo_raw)
            ruta_ref = os.path.join(ref_dir, "Ref_" + archivo_raw)

            # Cargar señal cruda (Original)
            medicion_original = cargar_medicion(ruta_raw, "bScan")
            if aplicar_filtrado:
                medicion_original = remove_clutter_MA(medicion_original, k=k)
                medicion_original = medicion_original[200:, :]

            # Cargar señal de referencia
            f_resp = None
            if os.path.exists(ruta_ref):
                referencia = cargar_medicion(ruta_ref, "Ref")[0, :]
                referencia = process_reference(referencia, 1 / 0.325)
                freqs_ref_welch, psd_ref_welch = welch(referencia, 1 / 0.325, nfft=8192, window=('kaiser', 0.7), nperseg=19)
                f_resp = frecuencias_dominantes(freqs_ref_welch, psd_ref_welch, rango=(0.1, 0.4), n=1)

            delta_r, angle, band, position, trial = extraer_info_archivo(archivo_raw)
            if None in [delta_r, angle, band, position, trial]:
                continue

            # Store the original measurement
            key_original = (band, delta_r, angle, position, trial, "original")
            datos_mediciones[key_original] = {
                "medicion": medicion_original,
                "frecuencia_respiratoria": f_resp
            }

            # --- Data Augmentation ---
            
            # 1. Generate a time-shifted version
            medicion_time_shifted = aplicar_aumento_datos(medicion_original, s_time_shift=s_time_shift, s_range_shift=0)
            key_time_shifted = (band, delta_r, angle, position, trial, "time_shifted")
            datos_mediciones[key_time_shifted] = {
                "medicion": medicion_time_shifted,
                "frecuencia_respiratoria": f_resp  # Keep the same frequency
            }

            # 2. Generate a range-shifted version
            medicion_range_shifted = aplicar_aumento_datos(medicion_original, s_time_shift=0, s_range_shift=s_range_shift)
            key_range_shifted = (band, delta_r, angle, position, trial, "range_shifted")
            datos_mediciones[key_range_shifted] = {
                "medicion": medicion_range_shifted,
                "frecuencia_respiratoria": f_resp  # Keep the same frequency
            }

            # 3. Generate Amplitude warping version

            medicion_amp_warping = 1
            # --- End of Data Augmentation ---

    return datos_mediciones


def cargar_datos_mediciones_con_frecuencia_con_aumento(data_base, bandas, aplicar_filtrado=True, k=30,
                                                       s_time_shift=20, s_range_shift=60,
                                                       amp_warp_num_control_points=5,
                                                       amp_warp_scale_range=(0.7, 1.3)):
    """
    Loads radar measurements and applies data augmentation including time shift, range shift,
    and amplitude warping.

    Args:
        data_base (str): Base directory for data.
        bandas (list): List of bandwidths to process.
        aplicar_filtrado (bool): Whether to apply clutter removal.
        k (int): Window size for the clutter removal filter.
        s_time_shift (int): Number of samples for time shift augmentation.
        s_range_shift (int): Number of samples for range shift augmentation.
        amp_warp_num_control_points (int): Number of control points for amplitude warping.
        amp_warp_scale_range (tuple): (min_factor, max_factor) for amplitude warping.

    Returns:
        dict: A dictionary of measurement data, including augmented versions.
    """
    datos_mediciones = {}

    for banda in bandas:
        raw_dir = os.path.join(data_base, f"Raw Radar Data/{banda}")
        ref_dir = os.path.join(data_base, f"Reference Data/{banda}")
        archivos_raw = [f for f in os.listdir(raw_dir) if f.endswith(".mat")]

        for archivo_raw in archivos_raw:
            ruta_raw = os.path.join(raw_dir, archivo_raw)
            ruta_ref = os.path.join(ref_dir, "Ref_" + archivo_raw)

            # Cargar señal cruda (Original)
            medicion_original = cargar_medicion(ruta_raw, "bScan")
            if aplicar_filtrado:
                medicion_original = remove_clutter_MA(medicion_original, k=k)
                medicion_original = medicion_original[200:, :]

            # Cargar señal de referencia
            f_resp = None
            if os.path.exists(ruta_ref):
                referencia = cargar_medicion(ruta_ref, "Ref")[0, :]
                referencia = process_reference(referencia, 1 / 0.325)
                freqs_ref_welch, psd_ref_welch = welch(referencia, 1 / 0.325, nfft=8192, window=('kaiser', 0.7), nperseg=19)
                f_resp = frecuencias_dominantes(freqs_ref_welch, psd_ref_welch, rango=(0.1, 0.4), n=1)

            delta_r, angle, band, position, trial = extraer_info_archivo(archivo_raw)
            if None in [delta_r, angle, band, position, trial]:
                continue

            # Store the original measurement
            key_original = (band, delta_r, angle, position, trial, "original")
            datos_mediciones[key_original] = {
                "medicion": medicion_original,
                "frecuencia_respiratoria": f_resp
            }

            # --- Data Augmentation ---
            
            # 1. Generate a time-shifted version
            medicion_time_shifted = aplicar_aumento_datos(medicion_original, s_time_shift=s_time_shift, s_range_shift=0, apply_amplitude_warping=False)
            key_time_shifted = (band, delta_r, angle, position, trial, "time_shifted")
            datos_mediciones[key_time_shifted] = {
                "medicion": medicion_time_shifted,
                "frecuencia_respiratoria": f_resp  # Keep the same frequency
            }

            # 2. Generate a range-shifted version
            medicion_range_shifted = aplicar_aumento_datos(medicion_original, s_time_shift=0, s_range_shift=s_range_shift, apply_amplitude_warping=False)
            key_range_shifted = (band, delta_r, angle, position, trial, "range_shifted")
            datos_mediciones[key_range_shifted] = {
                "medicion": medicion_range_shifted,
                "frecuencia_respiratoria": f_resp  # Keep the same frequency
            }
            
            # 3. Generate an amplitude-warped version
            medicion_amp_warped = aplicar_aumento_datos(medicion_original, s_time_shift=0, s_range_shift=0,
                                                       apply_amplitude_warping=True,
                                                       num_control_points=amp_warp_num_control_points,
                                                       amplitude_scale_range=amp_warp_scale_range,
                                                       warping_axis='fast_time') # Defaulting to slow_time
            key_amp_warped = (band, delta_r, angle, position, trial, "amplitude_warped")
            datos_mediciones[key_amp_warped] = {
                "medicion": medicion_amp_warped,
                "frecuencia_respiratoria": f_resp  # Keep the same frequency
            }
            # --- End of Data Augmentation ---

    return datos_mediciones


def cargar_datos_mediciones_con_frecuencia_con_segmentacion(
    data_base, bandas, aplicar_filtrado=True, k=30, num_segments=1, original_duration_sec=60,
    fs_slow_time_radar=None, fs_ref_signal=None
):
    """
    Loads radar measurements and segments them into smaller fixed-length signals.
    Recalculates respiratory frequency for each segment.

    Args:
        data_base (str): Base directory for data.
        bandas (list): List of bandwidths to process.
        aplicar_filtrado (bool): Whether to apply clutter removal.
        k (int): Window size for the clutter removal filter.
        num_segments (int): Number of segments to divide each original signal into (e.g., 2 for 30s, 4 for 15s).
                            If 1, no segmentation is performed (behaves like original loading).
        original_duration_sec (int): Original duration of the full signal in seconds (e.g., 60).
        fs_slow_time_radar (float): Sampling rate in Hz for the slow-time axis (rows) of the RADAR signal
                                    AFTER any initial processing/cropping. This is crucial for
                                    determining segment lengths.
        fs_ref_signal (float): Sampling rate in Hz for the REFERENCE signal.

    Returns:
        dict: A dictionary of segmented measurement data.
    """
    datos_mediciones = {}
    iteracion = 0
    for banda in bandas:
        raw_dir = os.path.join(data_base, f"Raw Radar Data/{banda}")
        ref_dir = os.path.join(data_base, f"Reference Data/{banda}")
        archivos_raw = [f for f in os.listdir(raw_dir) if f.endswith(".mat")]

        for archivo_raw in archivos_raw:
            ruta_raw = os.path.join(raw_dir, archivo_raw)
            ruta_ref = os.path.join(ref_dir, "Ref_" + archivo_raw)

            # Cargar señal cruda (Original)
            medicion_original = cargar_medicion(ruta_raw, "bScan")
            if aplicar_filtrado:
                medicion_original = remove_clutter_MA(medicion_original, k=k)
                medicion_original = medicion_original[200:, :] # Assuming this is a fixed crop

            # Cargar señal de referencia (Original)
            referencia_original_raw = None
            if os.path.exists(ruta_ref):
                referencia_original_raw = cargar_medicion(ruta_ref, "Ref")[0, :]
                # NO procesar aquí, la procesamos por segmento
            
            delta_r, angle, band, position, trial = extraer_info_archivo(archivo_raw)
            if None in [delta_r, angle, band, position, trial]:
                continue

            num_slow_time_samples_radar = medicion_original.shape[0]
            
            # --- VALIDACIÓN DE FRECUENCIAS DE MUESTREO ---
            if fs_slow_time_radar is None:
                # Inferir fs_slow_time_radar si no se proporciona
                fs_slow_time_radar = num_slow_time_samples_radar / original_duration_sec
                # print(f"Inferred RADAR slow-time sampling rate: {fs_slow_time_radar:.2f} Hz for {num_slow_time_samples_radar} samples over {original_duration_sec}s.")
            
            if fs_ref_signal is None:
                 print(f"ERROR: fs_ref_signal no proporcionado para {archivo_raw}. No se puede segmentar la señal de referencia correctamente.")
                 continue # Saltar este archivo si falta un parámetro crítico

            # --- Calcular la longitud de cada segmento en segundos ---
            segment_duration_sec = original_duration_sec / num_segments
            
            # --- Calcular la longitud de los segmentos en MUESTRAS para cada señal ---
            segment_length_samples_radar = int(segment_duration_sec * fs_slow_time_radar)
            segment_length_samples_ref = int(segment_duration_sec * fs_ref_signal)

            if segment_length_samples_radar <= 0 or segment_length_samples_ref <= 0:
                print(f"Warning: Segment length is 0 or less for {archivo_raw} for either radar or ref. Skipping segmentation.")
                continue

            num_slow_time_samples_radar = medicion_original.shape[0]
            
            # --- VALIDACIÓN DE FRECUENCIAS DE MUESTREO ---
            if fs_slow_time_radar is None:
                fs_slow_time_radar = num_slow_time_samples_radar / original_duration_sec
            
            if fs_ref_signal is None:
                 print(f"ERROR: fs_ref_signal no proporcionado para {archivo_raw}. No se puede segmentar la señal de referencia correctamente.")
                 continue

            # --- Calcular la longitud ideal de cada segmento en segundos ---
            segment_duration_sec = original_duration_sec / num_segments
            
            # --- Calcular la longitud IDEAL de los segmentos en MUESTRAS para cada señal ---
            # Usamos ceil para asegurarnos de que tenemos suficientes muestras para cubrir la duración.
            # O mejor, simplemente truncamos, como se había acordado, pero asegurando que haya al menos 1 muestra.
            segment_length_samples_radar = max(1, int(segment_duration_sec * fs_slow_time_radar))
            segment_length_samples_ref = max(1, int(segment_duration_sec * fs_ref_signal))

            # Verificar si las señales originales son demasiado cortas para al menos un segmento.
            # Si num_segments es 1 y la señal es vacía, o si la longitud ideal de un segmento
            # es mayor que la señal total, entonces no tiene sentido continuar.
            if num_slow_time_samples_radar < segment_length_samples_radar and num_segments > 0:
                print(f"Warning: Radar signal for {archivo_raw} ({num_slow_time_samples_radar} samples) is too short for a segment length of {segment_length_samples_radar} samples. Skipping.")
                continue
            
            num_samples_ref_original = len(referencia_original_raw) if referencia_original_raw is not None else 0
            if num_samples_ref_original < segment_length_samples_ref and num_segments > 0:
                 print(f"Warning: Reference signal for {archivo_raw} ({num_samples_ref_original} samples) is too short for a segment length of {segment_length_samples_ref} samples. Skipping.")
                 continue

            # --- Ahora, garantizamos que se intentarán crear 'num_segments' segmentos ---
            # El bucle simplemente irá de 0 a num_segments-1
            # Los segmentos se truncarán automáticamente si se acercan al final de la señal original.

            for i in range(num_segments): # Iteramos exactamente num_segments veces
            #for i in range(1):
                # --- Calcular índices para el segmento de RADAR ---
                start_idx_radar = i * segment_length_samples_radar
                end_idx_radar = min(start_idx_radar + segment_length_samples_radar, num_slow_time_samples_radar)
                
                # Si el segmento es vacío o inválido, podemos saltarlo o llenarlo con ceros
                if start_idx_radar >= num_slow_time_samples_radar or start_idx_radar == end_idx_radar:
                    # Este segmento está fuera de los límites de la señal original de radar
                    # O el segmento es de longitud 0
                    break
                    medicion_segment = np.zeros((segment_length_samples_radar, medicion_original.shape[1]), dtype=medicion_original.dtype)
                    print(f"Warning: Radar segment {i+1} for {archivo_raw} is out of bounds or empty. Filling with zeros.")
                else:
                    medicion_segment = medicion_original[start_idx_radar:end_idx_radar, :]
                    # Si el segmento truncado es más corto que la longitud ideal, lo paddeamos con ceros
                    if medicion_segment.shape[0] < segment_length_samples_radar:
                        padding_rows = segment_length_samples_radar - medicion_segment.shape[0]
                        medicion_segment = np.pad(medicion_segment, ((0, padding_rows), (0,0)), mode='constant', constant_values=0)


                # --- Calcular índices para el segmento de REFERENCIA ---
                f_resp_segment = None
                if referencia_original_raw is not None and num_samples_ref_original > 0:
                    start_idx_ref = i * segment_length_samples_ref
                    end_idx_ref = min(start_idx_ref + segment_length_samples_ref, num_samples_ref_original)
                    
                    if start_idx_ref >= num_samples_ref_original or start_idx_ref == end_idx_ref:
                        # Este segmento está fuera de los límites de la señal de referencia
                        # O el segmento es de longitud 0
                        processed_ref_segment = np.zeros(segment_length_samples_ref, dtype=referencia_original_raw.dtype)
                        print(f"Warning: Reference segment {i+1} for {archivo_raw} is out of bounds or empty. Filling with zeros for f_resp calculation.")
                    else:
                        referencia_segment_raw = referencia_original_raw[start_idx_ref:end_idx_ref]
                        
                        # Si el segmento truncado es más corto que la longitud ideal, lo paddeamos con ceros
                        if len(referencia_segment_raw) < segment_length_samples_ref:
                            padding_len = segment_length_samples_ref - len(referencia_segment_raw)
                            referencia_segment_raw = np.pad(referencia_segment_raw, (0, padding_len), mode='constant', constant_values=0)
                        
                        # Procesar la referencia y calcular f_resp
                        processed_ref_segment = process_reference(referencia_segment_raw, fs_ref_signal)
                        nperseg_val = min(len(processed_ref_segment), 19)
                        if nperseg_val > 0: # Asegurarse de que nperseg sea válido
                            freqs_ref_welch, psd_ref_welch = welch(processed_ref_segment, fs_ref_signal, nfft=8192, window=('kaiser', 0.7), nperseg=nperseg_val)
                            f_resp_segment = frecuencias_dominantes(freqs_ref_welch, psd_ref_welch, rango=(0.1, 0.4), n=1)
                        else:
                            print(f"Warning: processed_ref_segment is too short for Welch for {archivo_raw}, segment {i}. f_resp will be None.")
                else:
                    print(f"Warning: No valid reference signal for {archivo_raw}. f_resp will be None.")

                '''
                if (iteracion == 0):
                    plt.figure()
                    plt.plot(referencia_segment_raw)
                    plt.plot(processed_ref_segment)
                    plt.show(block=False)

                    plt.figure()
                    plt.plot(medicion_segment[:, 15])
                    plt.show()

                    print(f_resp_segment)
                    iteracion = 1
                '''
                
                # Store the segmented measurement
                key_segment = (band, delta_r, angle, position, trial, f"segment_{i+1}_of_{num_segments}")
                
                datos_mediciones[key_segment] = {
                    "medicion": medicion_segment,
                    "frecuencia_respiratoria": f_resp_segment
                }

    return datos_mediciones



datos_aumentados = cargar_datos_mediciones_con_frecuencia_con_aumento(
    data_base="data/Mendeley Data/",
    bandas=["Bandwidth1", "Bandwidth2", "Bandwidth3"],
    aplicar_filtrado=False,
    k=30,
    s_time_shift=50,         # Your chosen value for time shift
    s_range_shift=17,        # Your chosen value for range shift
    amp_warp_num_control_points=5, # Number of random points for the smooth curve
    amp_warp_scale_range=(0.7, 1.3) # Amplitudes scaled between 70% and 130%
)

# You can check the number of measurements now
print(f"Total number of measurements (original + augmented): {len(datos_aumentados)}")

# And save the new, larger dataset
guardar_en_pickle(datos_aumentados, "datos_mediciones_resp_aumentados_with_amp_warp.pkl")

print("Augmented data with amplitude warping saved to 'datos_mediciones_resp_aumentados_with_amp_warp.pkl'")

# --- Usage Examples (con los nuevos parámetros) ---

# Tus valores de fs:
# fs_slow_time_radar: La frecuencia de muestreo de tu eje slow-time del RADAR después del recorte de [200:, :]
# Si originalmente tienes 1000 filas en 60 segundos, y cortas 200, te quedan 800 filas en 60 segundos.
# Entonces, fs_slow_time_radar = 800 / 60 = 13.333... Hz
fs_slow_time_after_processing = 18.25 

# fs_ref_signal: La frecuencia de muestreo de tu señal de referencia.
# Según tu código, usas 1 / 0.325.
fs_ref_signal_value = 1 / 0.325 # ~3.0769 Hz
'''
print("\n--- Processing for 30-second segments (2 segments per original signal) ---")
datos_30s_segments = cargar_datos_mediciones_con_frecuencia_con_segmentacion(
    data_base="data/Mendeley Data/",
    bandas=["Bandwidth1", "Bandwidth2", "Bandwidth3"],
    aplicar_filtrado=True,
    k=30,
    num_segments=2,
    original_duration_sec=60,
    fs_slow_time_radar=fs_slow_time_after_processing,
    fs_ref_signal=fs_ref_signal_value
)
print(f"Total number of 30-second segments: {len(datos_30s_segments)}")
guardar_en_pickle(datos_30s_segments, "datos_mediciones_resp_30s_segments.pkl")

print("\n--- Processing for 15-second segments (4 segments per original signal) ---")
datos_15s_segments = cargar_datos_mediciones_con_frecuencia_con_segmentacion(
    data_base="data/Mendeley Data/",
    bandas=["Bandwidth1", "Bandwidth2", "Bandwidth3"],
    aplicar_filtrado=True,
    k=30,
    num_segments=4,
    original_duration_sec=60,
    fs_slow_time_radar=fs_slow_time_after_processing,
    fs_ref_signal=fs_ref_signal_value
)
print(f"Total number of 15-second segments: {len(datos_15s_segments)}")
guardar_en_pickle(datos_15s_segments, "datos_mediciones_resp_15s_segments.pkl")
'''
print("\n--- Processing for 10-second segments (6 segments per original signal) ---")
datos_12s_segments = cargar_datos_mediciones_con_frecuencia_con_segmentacion(
    data_base="data/Mendeley Data/",
    bandas=["Bandwidth1", "Bandwidth2", "Bandwidth3"],
    aplicar_filtrado=True,
    k=30,
    num_segments=5,
    original_duration_sec=60,
    fs_slow_time_radar=fs_slow_time_after_processing,
    fs_ref_signal=fs_ref_signal_value
)
print(f"Total number of 15-second segments: {len(datos_12s_segments)}")
guardar_en_pickle(datos_12s_segments, "datos_mediciones_resp_12s_segments.pkl")