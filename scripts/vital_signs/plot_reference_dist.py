import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Parámetros
nombre_archivo = "resultados_Kalman_MRE.csv"  # Cambia esto si es necesario

# Leer el CSV
df = pd.read_csv(nombre_archivo)

# Verificar si la columna F_ref está presente
if 'F_ref' not in df.columns:
    raise ValueError("La columna 'F_ref' no está presente en el archivo.")

# Configurar el estilo de los gráficos
sns.set(style="whitegrid")

# Crear el histograma
plt.figure(figsize=(12, 8))  # más grande
sns.histplot(
    df['F_ref'],
    bins=30,
    kde=True,
    color="orange",
    edgecolor="gray",
    line_kws={"linewidth": 4, "color": "red"}  # ahora funciona en seaborn>=0.12
)

plt.title("Distribución de F_ref", fontsize=26, weight="bold")
plt.xlabel("F_ref (Hz)", fontsize=25, labelpad=15)
plt.ylabel("Ocurrencias", fontsize=25, labelpad=15)

plt.xticks(fontsize=25)
plt.yticks(fontsize=25)

plt.tick_params(axis="both", which="both", width=2, length=6)  # grosor ticks
plt.grid(alpha=0.3)  # opcional: grilla suave
plt.tight_layout()

plt.show(block=False)

medias_ref = [0.25, 0.32, 0.41]
METRICA = "MRE"  # Cambiar si estás usando otra métrica

# Verificar que las columnas necesarias existan
if 'Banda' not in df.columns or METRICA not in df.columns:
    raise ValueError(f"Columnas necesarias no encontradas: 'Banda' o '{METRICA}'")

# Calcular medias por Banda
media_por_banda = df.groupby('Banda')[METRICA].mean()

# Lista con referencias externas (una por banda)
medias_ref = [0.157, 0.1929, 0.3051]  # Reemplazar por tus valores reales

# Configurar estilo
sns.set(style="whitegrid")

# Calcular rango global de la métrica
min_val = df[METRICA].min()
max_val = df[METRICA].max()
bins = np.linspace(min_val, max_val, 31)  # 30 bins → 31 bordes

# Función de ploteo para cada histograma
def plot_hist_with_mean(x, color, **kwargs):
    ax = plt.gca()
    sns.histplot(x, bins=bins, kde=True, color=color, ax=ax, **kwargs)
    media = x.mean()
    ax.axvline(media, color='blue', linestyle='--', label=f"Media = {media:.2f}")
    ax.legend(fontsize=12)

# Crear FacetGrid (1 columna, varias filas)
g = sns.FacetGrid(df, row="Banda", sharex=True, height=3, aspect=2)
g.map(plot_hist_with_mean, METRICA)

# Estética
g.set_axis_labels(METRICA, "Ocurrencias")
g.set_xlabels(METRICA, fontsize=18)
g.set_ylabels("Ocurrencias", fontsize=18)
g.set_titles(row_template="{row_name}", size=18)
for ax in g.axes.flat:
    ax.tick_params(axis='both', labelsize=18)

# Agregar línea azul de referencia externa, una por gráfico
for ax, ref in zip(g.axes.flat, medias_ref):
    ax.axvline(ref, color='orange', linestyle='--', linewidth=1.5, label=f"Media en [9] = {ref:.2f}")
    ax.legend(fontsize=14, loc='upper right')

plt.suptitle(f"Distribución de {METRICA} por Banda con Media y Referencia", fontsize=20, y=1.03)
plt.tight_layout()
plt.show()