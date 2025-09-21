import os
import scipy.io
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import re
from sklearn.metrics import mean_squared_error
from scipy.signal import detrend, welch
import scipy.signal as sp
from src.preprocess import remove_clutter_MA 
from src.utils import frecuencias_dominantes, slow_time_max_var, cargar_medicion, cargar_desde_pickle


def graficar_variacion_parametro(parametro_variable, valores_fijos, datos, promedio_trials=False, vmax=None):
    parametros = ["banda", "deltaR", "angulo", "posicion"]
    assert parametro_variable in parametros, "Parámetro no reconocido"

    indices = {"banda": 0, "deltaR": 1, "angulo": 2, "posicion": 3}
    idx_var = indices[parametro_variable]

    # Obtener todos los valores posibles del parámetro variable
    valores_var = sorted(set(k[idx_var] for k in datos.keys()))

    subdatos = {}
    for val in valores_var:
        # Filtrar todas las claves que cumplan con los fijos + este valor variable
        matrices = [
            datos[k]
            for k in datos.keys()
            if all([
                k[indices[p]] == valores_fijos[p] for p in valores_fijos
            ]) and k[idx_var] == val
        ]

        if not matrices:
            continue  # No hay datos para este valor

        # Promedio de trials si hay más de una
        if promedio_trials and len(matrices) > 1:
            matriz_prom = np.mean(np.stack(matrices), axis=0)
            subdatos[val] = matriz_prom
        else:
            subdatos[val] = matrices[0]  # Usamos la primera

    if not subdatos:
        print("No se encontraron datos para los filtros dados.")
        return

    # Gráfico
    n = len(subdatos)
    fig, axes = plt.subplots(n, 1, figsize=(10, 3 * n), constrained_layout=True)
    if n == 1:
        axes = [axes]

    for ax, (val, matriz) in zip(axes, subdatos.items()):
        im = ax.pcolormesh(matriz, shading='auto', cmap='viridis', vmax=vmax)
        ax.set_title(f"{parametro_variable} = {val}")
        ax.set_xlabel("Fast Time")
        ax.set_ylabel("Slow Time")
        fig.colorbar(im, ax=ax)

    titulo = f"Comparación variando {parametro_variable} (fijos: {valores_fijos})"
    fig.suptitle(titulo, fontsize=16)
    plt.show()
def graficar_matrices_por_parametros(datos_mediciones, 
                                     variable_x, variable_y,
                                     fijos={}, 
                                     titulo="Matrices por parámetros", 
                                     cmap='viridis'):
    """
    Grafica las matrices de datos variando dos parámetros y fijando los demás.

    Args:
        datos_mediciones (dict): Diccionario con claves (band, delta_r, angle, position, trial)
        variable_x (str): Nombre del parámetro para el eje X (columnas)
        variable_y (str): Nombre del parámetro para el eje Y (filas)
        fijos (dict): Diccionario con los otros parámetros que querés mantener fijos, por ejemplo:
                      {'band': 'Bandwidth3', 'position': 'Supine'}
        titulo (str): Título de la figura.
        cmap (str): Colormap para las matrices.
    """

    # Mapeo de índice -> posición en tu clave
    indices = {'band': 0, 'delta_r': 1, 'angle': 2, 'position': 3, 'trial': 4}

    # Filtrar las claves que cumplen con los valores fijos
    claves_filtradas = [
        k for k in datos_mediciones
        if all(k[indices[p]] == v for p, v in fijos.items())
    ]

    if not claves_filtradas:
        print("No hay datos que cumplan con los parámetros fijos proporcionados.")
        return

    # Obtener valores únicos para los parámetros variables
    valores_x = sorted(set(k[indices[variable_x]] for k in claves_filtradas))
    valores_y = sorted(set(k[indices[variable_y]] for k in claves_filtradas))

    fig, axs = plt.subplots(len(valores_y), len(valores_x), figsize=(4*len(valores_x), 3*len(valores_y)))

    if len(valores_y) == 1 and len(valores_x) == 1:
        axs = [[axs]]
    elif len(valores_y) == 1:
        axs = [axs]
    elif len(valores_x) == 1:
        axs = [[ax] for ax in axs]

    for i, val_y in enumerate(valores_y):
        for j, val_x in enumerate(valores_x):
            # Buscar la clave que coincide con los valores actuales
            for k in claves_filtradas:
                if k[indices[variable_x]] == val_x and k[indices[variable_y]] == val_y:
                    data = datos_mediciones[k]
                    axs[i][j].imshow(data, aspect='auto', cmap=cmap)
                    axs[i][j].set_title(f"{variable_x}={val_x}, {variable_y}={val_y}")
                    break
            else:
                axs[i][j].axis('off')
                axs[i][j].set_title(f"{variable_x}={val_x}, {variable_y}={val_y}\n(Sin datos)")

    fig.suptitle(titulo, fontsize=16)
    plt.tight_layout()
    plt.show()

#valores_fijos = {"deltaR": 10.0, "angulo": 0, "banda":"Bandwidth3"}
#graficar_variacion_parametro("posicion", valores_fijos, datos_mediciones)
datos = cargar_desde_pickle('datos_mediciones.pkl')
graficar_matrices_por_parametros(
    datos,
    variable_x='delta_r',
    variable_y='position',
    fijos={'angle': 30, 'trial': 5, 'band':'Bandwidth2'},
    titulo="Variando banda y posicion",
    cmap='plasma'
)
