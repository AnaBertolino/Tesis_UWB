import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Supongamos que la tabla la guardaste como CSV y la cargás así:
# df = pd.read_csv('resultados_finales.csv')

# Por ejemplo, si la tenés en un DataFrame ya, la cargamos directamente:
# Aquí te paso cómo sería con tu tabla (simulada)

'''

# Datos usando phase y augmented data
# Simulamos un DataFrame similar al que mostraste (sólo las columnas que importan)
data = {
    'duration_segment': [12,12,12,15,15,15,20,20,20,30,30,30],
    'overlap': [25,50,75,25,50,75,25,50,75,25,50,75],
    'SVR MRE': [0.0310,0.0319,0.0311,0.0395,0.0401,0.0416,0.0494,0.0523,0.0532,0.0738,0.0772,0.0651],
    'DT MRE': [0.0431,0.0422,0.0395,0.0540,0.0508,0.0521,0.0686,0.0673,0.0704,0.0976,0.1056,0.0937],
    'RF MRE': [0.0368,0.0386,0.0358,0.0480,0.0456,0.0479,0.0569,0.0622,0.0636,0.0901,0.0857,0.0877],
    'Welch MRE': [0.0522,0.0521,0.0509,0.0663,0.0662,0.0658,0.0811,0.0849,0.0854,0.1324,0.1238,0.1235]
}

'''

'''
# Datos usando s_ekf y augmented data
data = {
    "duration_segment": [12, 12, 12, 15, 15, 15, 20, 20, 20, 30, 30, 30],
    "overlap": [25, 50, 75, 25, 50, 75, 25, 50, 75, 25, 50, 75],
    "SVR MRE": [0.00605804, 0.02218258, 0.00538374, 0.00345065, 0.00434736, 0.0085594,
                0.00471902, 0.00695162, 0.00715875, 0.00360611, 0.00179291, 0.006215],
    "DT MRE": [0.00105565, 0.03347417, 0.00272902, 0.00259058, 0.00140445, 0.00434441,
               0.00469786, 0.00314747, 0.00671932, 0.00636855, 0.00233918, 0.00648566],
    "RF MRE": [0.01222654, 0.03137603, 0.01076272, 0.01322765, 0.0148609, 0.01616208,
               0.01917923, 0.01855432, 0.01955123, 0.02896333, 0.02470149, 0.02758541],
    "Welch MRE": [0.05223649, 0.05212504, 0.05092272, 0.06632512, 0.06621089, 0.06582671,
                  0.08114415, 0.08496151, 0.08543658, 0.13249203, 0.12385263, 0.12347002]
}
'''
'''
# Data phase pero sin mw
data = {
    "duration_segment": [12, 12, 12, 15, 15, 15, 20, 20, 20, 30, 30, 30],
    "overlap": [25, 50, 75, 25, 50, 75, 25, 50, 75, 25, 50, 75],
    "SVR MRE": [0.04161446, 0.0370758, 0.03786914, 0.04583295, 0.05092825, 0.0481405,
                0.0644575, 0.07076181, 0.06303007, 0.09822414, 0.0898243, 0.09289541],
    "DT MRE": [0.05108329, 0.04223787, 0.04307224, 0.05519451, 0.05660591, 0.05610509,
               0.07090566, 0.0776853, 0.07035469, 0.12078405, 0.10911998, 0.11124417],
    "RF MRE": [0.04608625, 0.04073921, 0.04214153, 0.04960273, 0.05248567, 0.0520485,
               0.06675837, 0.07567045, 0.06690479, 0.11103542, 0.10308057, 0.10704323],
    "Welch MRE": [0.05223649, 0.05212504, 0.05092272, 0.06632512, 0.06621089, 0.06582671,
                  0.08114415, 0.08496151, 0.08543658, 0.13249203, 0.12385263, 0.12347002]
}

'''
# Data s_ekf pero sin m_w

data = {
    "duration_segment": [12, 12, 12, 15, 15, 15, 20, 20, 20, 30, 30, 30],
    "overlap": [25, 50, 75, 25, 50, 75, 25, 50, 75, 25, 50, 75],
    "SVR MRE": [0.04463448, 0.03971373, 0.03953365, 0.04932306, 0.05415514, 0.05244561,
                0.06284655, 0.06848177, 0.06534341, 0.09685721, 0.08349133, 0.09699997],
    "DT MRE": [0.04940135, 0.04472947, 0.04669625, 0.0567479, 0.0581064, 0.05863418,
               0.07324258, 0.08607088, 0.07736474, 0.09847944, 0.11914929, 0.11531116],
    "RF MRE": [0.04820387, 0.04384702, 0.04411568, 0.05516316, 0.05595817, 0.05788187,
               0.06836209, 0.07864239, 0.07313541, 0.10433119, 0.11265277, 0.11497014],
    "Welch MRE": [0.05223649, 0.05212504, 0.05092272, 0.06632512, 0.06621089, 0.06582671,
                  0.08114415, 0.08496151, 0.08543658, 0.13249203, 0.12385263, 0.12347002]
}

df = pd.DataFrame(data)

# Crear etiqueta combinada para eje X
df['combo'] = df['duration_segment'].astype(str) + 's-' + df['overlap'].astype(str) + '%'

# Valores para graficar
labels = df['combo'].values
svr = df['SVR MRE'].values
dt = df['DT MRE'].values
rf = df['RF MRE'].values
welch = df['Welch MRE'].values

x = np.arange(len(labels))  # posiciones en X
width = 0.18  # ancho de barras

fig, ax = plt.subplots(figsize=(12, 6))

rects1 = ax.bar(x - 1.5*width, svr, width, label='SVR', color="#79b1da")
rects2 = ax.bar(x - 0.5*width, dt, width, label='Decision Tree', color="#6cd66c")
rects3 = ax.bar(x + 0.5*width, rf, width, label='Random Forest', color="#dd98ee")
rects4 = ax.bar(x + 1.5*width, welch, width, label='Welch (Tradicional)', color="gray")

ax.set_xlabel('Segmentación (Duración - Overlap)')
ax.set_ylabel('Mean Relative Error (MRE)')
ax.set_title('Comparación de MRE por método y configuración de segmentación')
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45)
ax.legend()

ax.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()
