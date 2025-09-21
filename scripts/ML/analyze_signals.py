from src.utils import cargar_desde_pickle
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

df = cargar_desde_pickle("segmented_ecg_data_12s_75overlap_fresp_mw.pkl")
df["f_resp"] = df["f_resp"].apply(
    lambda x: x[0] if isinstance(x, (np.ndarray, list)) and len(x) > 0 else np.nan
)

#df["freq_resp"] = df["freq_resp"].str.strip("[]")
#df["freq_resp"] = pd.to_numeric(df["freq_resp"], errors='coerce')
print(df["f_resp"].isnull().sum(), "valores NaN en f_resp después de conversión")

samples = df.sample(n=15, random_state=41)  # random_state para reproducibilidad

plt.figure(figsize=(12, 8))

for idx, row in samples.iterrows():
    signal = row["s_ekf"]
    f_resp = row["f_resp"]
    print("f_resp:", f_resp, type(f_resp))

    
    plt.plot(signal, label=f"ID {idx} - f_resp={f_resp}")

plt.title("10 señales aleatorias y sus frecuencias respiratorias reales")
plt.xlabel("Muestras")
plt.ylabel("Amplitud")
plt.legend()
plt.show()
