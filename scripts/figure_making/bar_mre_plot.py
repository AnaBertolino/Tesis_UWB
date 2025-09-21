import matplotlib.pyplot as plt
import numpy as np

# Datos
datos = np.array([
    [0.519934, 0.507866, 0.494900],
    [0.284479, 0.268793, 0.260861],
    [0.151763, 0.169285, 0.169446],
    [0.084726, 0.079493, 0.113003],
    [0.520066, 0.509063, 0.491622],
    [0.076303, 0.058303, 0.114267],
    [0.161285, 0.178609, 0.170343],
    [0.075119, 0.066382, 0.103289]
    
])

referencia = np.array([
    [0.157, 0.1929, 0.305],
    [0.157, 0.1929, 0.305],
    [0.157, 0.1929, 0.305],
    [0.157, 0.1929, 0.305],
    [0.157, 0.1929, 0.305],
    [0.157, 0.1929, 0.305],
    [0.157, 0.1929, 0.305],
    [0.157, 0.1929, 0.305],
])

# Escenarios y bandas
escenarios = np.arange(1, 9)
x = np.arange(len(escenarios))
width = 0.25

# Calcular medias por escenario
medias = datos.mean(axis=1)

# Identificar índice del escenario con menor media
min_index = np.argmin(medias)

# Crear figura
fig, ax = plt.subplots(figsize=(12, 6))

# Dibujar barras
ax.bar(x - width, datos[:, 0], width, label='Banda 1', color="#79b1da")  # Azul
ax.bar(x,         datos[:, 1], width, label='Banda 2', color="#6cd66c")  # Verde
ax.bar(x + width, datos[:, 2], width, label='Banda 3', color="#dd98ee")  # Naranja

# Superponer las barras de referencia (gris, semitransparente)
ax.bar(x - width, referencia[:, 0], width, color='gray', alpha=0.4, label='Referencia' if 0 == 0 else "")
ax.bar(x,         referencia[:, 1], width, color='gray', alpha=0.4)
ax.bar(x + width, referencia[:, 2], width, color='gray', alpha=0.4)

# Agregar puntos para las medias
ax.plot(x, medias, 'ko', label='Media', zorder=5)  # puntos negros

# Agregar etiquetas de media encima de cada grupo
for i, media in enumerate(medias):
    ax.text(x[i], media + 0.01, f'{media:.3f}', ha='center', color='black', fontsize=12)

# Resaltar el escenario con menor media (fondo o flecha)
ax.axvspan(x[min_index] - 0.4, x[min_index] + 0.4, color='lightblue', alpha=0.3, label='Mínima media')

# Etiquetas y formato
ax.set_xlabel('Escenario', fontsize=12)
ax.set_ylabel('MRE', fontsize=12)
ax.set_title('MRE por Escenario y Banda (con medias)')
ax.set_xticks(x)
ax.set_xticklabels([str(i) for i in escenarios])
ax.legend()
ax.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
