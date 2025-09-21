import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.decomposition import PCA

def mean_relative_error(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true))

# Definimos los parámetros para grid search
param_grids = {
    'SVR': {
        'kernel': ['rbf'],
        'C': [0.1, 1, 10],
        'gamma': [0.01, 0.1, 1],
        'epsilon': [0.00000001, 0.0000001, 0.000001]
    },
    'DecisionTree': {
        'max_depth': [None, 5, 10, 20],
        'min_samples_split': [2, 5, 10]
    },
    'RandomForest': {
        'n_estimators': [50, 100],
        'max_depth': [None, 5, 10],
        'min_samples_split': [2, 5]
    }
}

# Modelos
models = {
    'SVR': SVR(),
    'DecisionTree': DecisionTreeRegressor(random_state=42),
    'RandomForest': RandomForestRegressor(random_state=42)
}

def process_dataset(df, metodo_name):
    """
    df debe tener columnas:
    - 'features': matriz o array de features (puede ser dataframe o np.array)
    - 'f_resp': frecuencia respiratoria referencia (target)
    """
    X = np.stack(df['s_ekf'].values)
    y = df['f_resp'].values

    pca = PCA(n_components=10)
    X_pca = pca.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)

    grid = GridSearchCV(models[metodo_name], param_grids[metodo_name], cv=5, scoring='neg_mean_absolute_error', n_jobs=-1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)

    mre = mean_relative_error(y_test, y_pred)
    return mre, grid.best_params_

# Ejemplo para un dataset
if __name__ == '__main__':
    # Cargar dataset (ejemplo para un archivo .pkl con columnas 'features' y 'f_resp')
    df = pd.read_pickle('segmented_ecg_data_30s_75overlap_fresp.pkl')

    mre_tradicional = mean_relative_error(df['f_resp'].values, df['f_welch'].values)
    print(f"MRE método tradicional (Welch): {mre_tradicional}")

    resultados = {}
    for metodo in ['SVR', 'DecisionTree', 'RandomForest']:
        mre, best_params = process_dataset(df, metodo)
        resultados[metodo] = {'MRE': mre, 'params': best_params}

    print(resultados)
