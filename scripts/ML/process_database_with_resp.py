from src.utils import cargar_datos_mediciones_con_frecuencia, guardar_en_pickle  # o donde tengas definida esa función

datos = cargar_datos_mediciones_con_frecuencia(
    data_base="data/Mendeley Data/",
    bandas=["Bandwidth1", "Bandwidth2", "Bandwidth3"],
    aplicar_filtrado=False,
    k=30
)

guardar_en_pickle(datos, "datos_mediciones_resp.pkl")