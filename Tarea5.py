# ============================================================
# TAREA 5 - INFO1184 INTELIGENCIA DE NEGOCIOS
# Análisis de datos de salud: Dataset Diabetes
# ============================================================

# ============================================================
# 1. Importar librerías
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score
)

# ============================================================
# 2. Cargar dataset
# ============================================================

diabetes = load_diabetes(as_frame=True)

# Convertir a DataFrame
df = diabetes.frame

print("Primeras filas del dataset:")
print(df.head())

print("\nTamaño del dataset:")
print(df.shape)

print("\nColumnas:")
print(df.columns)

# ============================================================
# 3. Información general del dataset
# ============================================================

print("\nInformación general:")
print(df.info())

print("\nValores nulos por columna:")
print(df.isnull().sum())

print("\nEstadísticas descriptivas:")
print(df.describe())

# ============================================================
# 4. Descripción breve de variables
# ============================================================

descripcion_variables = {
    "age": "Edad del paciente",
    "sex": "Sexo del paciente",
    "bmi": "Índice de masa corporal",
    "bp": "Presión arterial promedio",
    "s1": "Colesterol total sérico",
    "s2": "Lipoproteínas de baja densidad",
    "s3": "Lipoproteínas de alta densidad",
    "s4": "Relación colesterol total / HDL",
    "s5": "Posible logaritmo del nivel de triglicéridos séricos",
    "s6": "Nivel de glucosa en sangre",
    "target": "Progresión de la enfermedad"
}

print("\nDescripción de variables:")
for variable, descripcion in descripcion_variables.items():
    print(f"{variable}: {descripcion}")

# ============================================================
# 5. Análisis de correlación
# ============================================================

correlacion = df.corr()

print("\nMatriz de correlación:")
print(correlacion)

# Correlación de cada variable con la variable objetivo
corr_target = correlacion["target"].drop("target").sort_values(
    key=abs,
    ascending=False
)

print("\nCorrelación de variables con la progresión de diabetes:")
print(corr_target)

# Gráfico de correlación con target
plt.figure(figsize=(10, 5))
corr_target.plot(kind="bar")
plt.title("Correlación de variables clínicas con la progresión de la diabetes")
plt.xlabel("Variables")
plt.ylabel("Correlación con target")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# ============================================================
# 6. Mapa de calor de correlaciones
# ============================================================

plt.figure(figsize=(10, 8))
plt.imshow(correlacion, cmap="coolwarm", interpolation="nearest")
plt.colorbar(label="Correlación")
plt.xticks(range(len(correlacion.columns)), correlacion.columns, rotation=45)
plt.yticks(range(len(correlacion.columns)), correlacion.columns)
plt.title("Mapa de calor de correlaciones")
plt.tight_layout()
plt.show()

# ============================================================
# 7. Visualización de variables importantes
# ============================================================

# BMI vs Target
plt.figure(figsize=(7, 5))
plt.scatter(df["bmi"], df["target"], alpha=0.7)
plt.title("Relación entre BMI y progresión de diabetes")
plt.xlabel("BMI - Índice de masa corporal")
plt.ylabel("Progresión de la enfermedad")
plt.grid(True)
plt.tight_layout()
plt.show()

# S5 vs Target
plt.figure(figsize=(7, 5))
plt.scatter(df["s5"], df["target"], alpha=0.7)
plt.title("Relación entre S5 y progresión de diabetes")
plt.xlabel("S5")
plt.ylabel("Progresión de la enfermedad")
plt.grid(True)
plt.tight_layout()
plt.show()

# BP vs Target
plt.figure(figsize=(7, 5))
plt.scatter(df["bp"], df["target"], alpha=0.7)
plt.title("Relación entre presión arterial y progresión de diabetes")
plt.xlabel("BP - Presión arterial promedio")
plt.ylabel("Progresión de la enfermedad")
plt.grid(True)
plt.tight_layout()
plt.show()

# S3 vs Target
plt.figure(figsize=(7, 5))
plt.scatter(df["s3"], df["target"], alpha=0.7)
plt.title("Relación entre S3 y progresión de diabetes")
plt.xlabel("S3")
plt.ylabel("Progresión de la enfermedad")
plt.grid(True)
plt.tight_layout()
plt.show()

# ============================================================
# 8. Separar variables predictoras y variable objetivo
# ============================================================

X = df.drop(columns=["target"])
y = df["target"]

# ============================================================
# 9. Aplicación de PCA
# ============================================================

pca = PCA(n_components=2)
componentes = pca.fit_transform(X)

print("\nVarianza explicada por cada componente PCA:")
print(pca.explained_variance_ratio_)

print("\nVarianza total explicada por los dos primeros componentes:")
print(sum(pca.explained_variance_ratio_))

# Gráfico PCA
plt.figure(figsize=(8, 6))
plt.scatter(componentes[:, 0], componentes[:, 1], c=y, alpha=0.7)
plt.title("PCA de pacientes diabéticos")
plt.xlabel("Componente principal 1")
plt.ylabel("Componente principal 2")
plt.colorbar(label="Progresión de la enfermedad")
plt.grid(True)
plt.tight_layout()
plt.show()

# ============================================================
# 10. Agrupamiento mediante K-Means
# ============================================================

print("\nEvaluación de K-Means con coeficiente de silueta:")

for k in range(2, 6):
    modelo_kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    clusters = modelo_kmeans.fit_predict(X)
    silueta = silhouette_score(X, clusters)

    print(f"k = {k} | Coeficiente de silueta = {silueta:.3f}")

# Según el resultado, se usa k = 2
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=20
)

df["cluster"] = kmeans.fit_predict(X)

print("\nCantidad de pacientes por cluster:")
print(df["cluster"].value_counts())

print("\nProgresión promedio por cluster:")
print(df.groupby("cluster")["target"].agg(["count", "mean", "median", "min", "max"]))

# Gráfico de clusters usando PCA
plt.figure(figsize=(8, 6))
plt.scatter(
    componentes[:, 0],
    componentes[:, 1],
    c=df["cluster"],
    alpha=0.7
)
plt.title("Clusters de pacientes visualizados con PCA")
plt.xlabel("Componente principal 1")
plt.ylabel("Componente principal 2")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.tight_layout()
plt.show()

# Boxplot de progresión por cluster
datos_cluster_0 = df[df["cluster"] == 0]["target"]
datos_cluster_1 = df[df["cluster"] == 1]["target"]

plt.figure(figsize=(7, 5))
plt.boxplot([datos_cluster_0, datos_cluster_1], labels=["Cluster 0", "Cluster 1"])
plt.title("Distribución de progresión de diabetes por cluster")
plt.xlabel("Cluster")
plt.ylabel("Progresión de la enfermedad")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# ============================================================
# 11. Modelamiento predictivo
# ============================================================

# Se elimina target y cluster para entrenar los modelos
X_modelo = df.drop(columns=["target", "cluster"])
y_modelo = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X_modelo,
    y_modelo,
    test_size=0.2,
    random_state=42
)

modelos = {
    "Regresión lineal": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(
        n_estimators=500,
        random_state=42,
        max_depth=4
    )
}

resultados = []

for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    predicciones = modelo.predict(X_test)

    r2 = r2_score(y_test, predicciones)
    mae = mean_absolute_error(y_test, predicciones)
    rmse = np.sqrt(mean_squared_error(y_test, predicciones))

    resultados.append({
        "Modelo": nombre,
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse
    })

resultados_df = pd.DataFrame(resultados)

print("\nResultados de modelos predictivos:")
print(resultados_df)

# Gráfico comparativo de R2
plt.figure(figsize=(8, 5))
plt.bar(resultados_df["Modelo"], resultados_df["R2"])
plt.title("Comparación de modelos según R2")
plt.xlabel("Modelo")
plt.ylabel("R2")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# Gráfico comparativo de RMSE
plt.figure(figsize=(8, 5))
plt.bar(resultados_df["Modelo"], resultados_df["RMSE"])
plt.title("Comparación de modelos según RMSE")
plt.xlabel("Modelo")
plt.ylabel("RMSE")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# ============================================================
# 12. Importancia de variables usando Random Forest
# ============================================================

modelo_rf = modelos["Random Forest"]

importancias = pd.Series(
    modelo_rf.feature_importances_,
    index=X_modelo.columns
).sort_values(ascending=False)

print("\nImportancia de variables según Random Forest:")
print(importancias)

plt.figure(figsize=(10, 5))
importancias.plot(kind="bar")
plt.title("Importancia de variables según Random Forest")
plt.xlabel("Variable")
plt.ylabel("Importancia")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# ============================================================
# 13. Comparación de valores reales vs predichos
# ============================================================

pred_rf = modelo_rf.predict(X_test)

comparacion = pd.DataFrame({
    "Real": y_test.values,
    "Predicho": pred_rf
})

print("\nComparación entre valores reales y predichos:")
print(comparacion.head(15))

plt.figure(figsize=(7, 5))
plt.scatter(y_test, pred_rf, alpha=0.7)
plt.title("Valores reales vs valores predichos - Random Forest")
plt.xlabel("Valor real")
plt.ylabel("Valor predicho")
plt.grid(True)
plt.tight_layout()
plt.show()

# ============================================================
# 14. Interpretación automática básica de resultados
# ============================================================

print("\n================ INTERPRETACIÓN GENERAL ================")

print("""
1. La variable BMI presenta una de las mayores correlaciones con la progresión de la diabetes.
2. La variable S5 también tiene una relación importante con la progresión de la enfermedad.
3. La presión arterial promedio BP muestra una correlación positiva moderada.
4. La variable S3 presenta una correlación negativa, lo que indica una relación inversa con la progresión.
5. K-Means permitió separar a los pacientes en dos grupos generales.
6. El cluster con mayor promedio de target puede interpretarse como un grupo de mayor riesgo.
7. El modelo Random Forest obtuvo un desempeño predictivo moderado.
8. El análisis demuestra que las variables clínicas disponibles ayudan a explicar parte de la progresión de la diabetes, aunque no la explican completamente.
""")