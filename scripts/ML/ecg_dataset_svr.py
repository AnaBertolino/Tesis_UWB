import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from src.utils import cargar_desde_pickle

df = cargar_desde_pickle("processed_data.pkl")


feature_rows = []

for _, row in df.iterrows():
    phase = row["phase"]
    
    features = {
        "mean_phase": np.mean(phase),
        "std_phase": np.std(phase),
        "min_phase": np.min(phase),
        "max_phase": np.max(phase),
        "p25_phase": np.percentile(phase, 25),
        "p50_phase": np.percentile(phase, 50),
        "p75_phase": np.percentile(phase, 75),
        "overall_quality": row["overall_signal_quality"],
        "scenario": row["scenario"],
        "measurement_position": row["measurement_position"],
        "freq_resp": row["freq_resp"]
    }

    print(row["freq_resp"])
    
    feature_rows.append(features)

features_df = pd.DataFrame(feature_rows)

categorical_cols = ["overall_quality", "scenario", "measurement_position"]

features_df[categorical_cols] = features_df[categorical_cols].fillna("Standard")

print(categorical_cols)
print(features_df[categorical_cols].head())
print(features_df[categorical_cols].nunique())

# entrenar el encoder
encoder = OneHotEncoder(handle_unknown="ignore")

encoded = encoder.fit_transform(features_df[categorical_cols])

print(encoded.shape)
print(encoder.get_feature_names_out(categorical_cols).shape)

print("TYPE:", type(encoded))
print("SHAPE:", encoded.shape)

encoded_dense = encoded.toarray()

encoded_df = pd.DataFrame(
    encoded_dense,
    columns=encoder.get_feature_names_out(categorical_cols)
)

X = pd.concat([
    features_df.drop(columns=categorical_cols + ["freq_resp"]).reset_index(drop=True),
    encoded_df
], axis=1)

y = features_df["freq_resp"]



# Dividir train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Crear SVR
svr = SVR(kernel='rbf', C=1.0, epsilon=0.2)

# Entrenar
svr.fit(X_train, y_train)

# Predecir
y_pred = svr.predict(X_test)

# Métricas
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse:.4f}")

plt.scatter(y_test, y_pred)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--')
plt.xlabel("Real freq_resp")
plt.ylabel("Predicted freq_resp")
plt.show()