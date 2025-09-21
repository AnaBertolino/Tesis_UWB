import pandas as pd
import numpy as np
import glob
from scipy.interpolate import CubicSpline

# --- Función para generar la señal de warping ---
def generate_warping_signal(signal_length, num_points=5):
    """
    Genera una señal de "magnitude warping" suave.
    
    Crea una función de interpolación cúbica a partir de 'num_points' puntos
    aleatorios y la evalúa en la longitud de la señal.
    """
    x_points = np.linspace(0, signal_length - 1, num=num_points)
    y_points = np.random.uniform(low=0.7, high=1.3, size=num_points)
    
    # Creamos una interpolación cúbica para obtener una señal suave
    cs = CubicSpline(x_points, y_points)
    
    # Evaluamos la función de interpolación en cada punto de la señal
    warping_signal = cs(np.arange(signal_length))
    
    return warping_signal

# --- Función principal para procesar los archivos y aplicar el warping ---
def apply_magnitude_warping(file_pattern):
    """
    Aplica magnitude warping a los datos de "phase" en los archivos .pkl.
    Genera 2 versiones con warping por cada registro original.
    Guarda los resultados en un nuevo archivo .pkl con el sufijo "_mw".
    """
    file_list = glob.glob(file_pattern)

    if not file_list:
        print(f"No se encontraron archivos con el patrón: {file_pattern}")
        return

    for file_path in file_list:
        print(f"Procesando archivo: {file_path}")
        df = pd.read_pickle(file_path)

        warped_rows = []
        
        for _, row in df.iterrows():
            # Obtener el largo de la señal de fase para el warping
            signal_length = len(row["phase"])
            
            # Generar 2 señales de warping aleatorias
            warping_signal_1 = generate_warping_signal(signal_length)
            warping_signal_2 = generate_warping_signal(signal_length)
            
            # Crear una copia de la fila original
            row_dict = row.to_dict()
            
            # Versión 1 del warping
            warped_row_1 = row_dict.copy()
            warped_row_1["phase"] = row_dict["phase"] * warping_signal_1
            warped_row_1["s_ekf"] = row_dict["s_ekf"] * warping_signal_1
            warped_rows.append(warped_row_1)
            
            # Versión 2 del warping
            warped_row_2 = row_dict.copy()
            warped_row_2["phase"] = row_dict["phase"] * warping_signal_2
            warped_row_2["s_ekf"] = row_dict["s_ekf"] * warping_signal_2
            warped_rows.append(warped_row_2)

        # Crear un nuevo DataFrame con las filas deformadas
        df_warped = pd.DataFrame(warped_rows)
        
        # Concatenar el DataFrame original con las filas deformadas
        df_combined = pd.concat([df, df_warped], ignore_index=True)
        
        # Guardar el nuevo DataFrame combinado en un archivo _mw.pkl
        new_file_path = file_path.replace(".pkl", "_mw.pkl")
        df_combined.to_pickle(new_file_path)
        print(f"Archivo guardado en: {new_file_path} (Total de filas: {len(df_combined)})")

# --- Ejecución del script ---
if __name__ == "__main__":
    # Define el patrón de los archivos a procesar
    file_pattern_to_process = "segmented_ecg_data_12s_50overlap_fresp.pkl" # Cambia esto por tu patrón
    apply_magnitude_warping(file_pattern_to_process) 