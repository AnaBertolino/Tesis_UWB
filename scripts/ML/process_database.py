from src.utils import cargar_datos_mediciones, guardar_en_pickle

data_base = "data/Mendeley Data/"
bandas = ["Bandwidth1", "Bandwidth2", "Bandwidth3"]

datos_mediciones = cargar_datos_mediciones(data_base, bandas, aplicar_filtrado=True, k=30)
guardar_en_pickle(datos_mediciones, "datos_mediciones_MA.pkl")
