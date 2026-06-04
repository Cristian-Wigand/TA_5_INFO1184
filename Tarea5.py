# ============================================================
# TAREA 5 - INFO1184 INTELIGENCIA DE NEGOCIOS
# Análisis de datos de salud: Dataset Diabetes
# ============================================================

import os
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
# 1. Crear carpeta para guardar imágenes
# ============================================================

carpeta_imagenes = "imagenes"
os.makedirs(carpeta_imagenes, exist_ok=True)

# ============================================================
# 2. Cargar dataset
# ============================================================

diabetes = load_diabetes(as_frame=True)
df = diabetes.frame

print("====================================================")
print("PRIMERAS FILAS DEL DATASET")
print("====================================================")
print(df.head())

print("\n====================================================")
print("TAMAÑO DEL DATASET")
print("====================================================")
print(df.shape)

print("\n====================================================")
print("INFORMACIÓN GENERAL")
print("====================================================")
print(df.info())

print("\n====================================================")
print("VALORES NULOS POR COLUMNA")
print("====================================================")
print(df.isnull().sum())

print("\n====================================================")
print("ESTADÍSTICAS DESCRIPTIVAS")
print("====================================================")
print(df.describe())

# ============================================================
# 3. Descripción de variables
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

print("\n====================================================")
print("DESCRIPCIÓN DE VARIABLES")
print("====================================================")
for variable, descripcion in descripcion_variables.items():
    print(f"{variable}: {descripcion}")

# ============================================================
# 4. Análisis de correlación
# ============================================================

correlacion = df.corr()

corr_target = correlacion["target"].drop("target").sort_values(
    key=abs,
    ascending=False
)

print("\n====================================================")
print("CORRELACIÓN DE VARIABLES CON TARGET")
print("====================================================")
print(corr_target)

# Guardar gráfico de correlación con target
plt.figure(figsize=(10, 5))
corr_target.plot(kind="bar")
plt.title("Correlación de variables clínicas con la progresión de diabetes")
plt.xlabel("Variable")
plt.ylabel("Correlación con target")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(f"{carpeta_imagenes}/01_correlacion_target.png", dpi=300)
plt.close()

# Guardar mapa de calor de correlaciones
plt.figure(figsize=(10, 8))
plt.imshow(correlacion, cmap="coolwarm", interpolation="nearest")
plt.colorbar(label="Correlación")
plt.xticks(range(len(correlacion.columns)), correlacion.columns, rotation=45)
plt.yticks(range(len(correlacion.columns)), correlacion.columns)
plt.title("Mapa de calor de correlaciones")
plt.tight_layout()
plt.savefig(f"{carpeta_imagenes}/02_mapa_calor_correlacion.png", dpi=300)
plt.close()

# ============================================================
# 5. Visualización de variables importantes
# ============================================================

# BMI vs Target
plt.figure(figsize=(7, 5))
plt.scatter(df["bmi"], df["target"], alpha=0.7)
plt.title("Relación entre BMI y progresión de diabetes")
plt.xlabel("BMI - Índice de masa corporal")
plt.ylabel("Progresión de la enfermedad")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{carpeta_imagenes}/03_bmi_target.png", dpi=300)
plt.close()

# S5 vs Target
plt.figure(figsize=(7, 5))
plt.scatter(df["s5"], df["target"], alpha=0.7)
plt.title("Relación entre S5 y progresión de diabetes")
plt.xlabel("S5")
plt.ylabel("Progresión de la enfermedad")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{carpeta_imagenes}/04_s5_target.png", dpi=300)
plt.close()

# BP vs Target
plt.figure(figsize=(7, 5))
plt.scatter(df["bp"], df["target"], alpha=0.7)
plt.title("Relación entre presión arterial y progresión de diabetes")
plt.xlabel("BP - Presión arterial promedio")
plt.ylabel("Progresión de la enfermedad")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{carpeta_imagenes}/05_bp_target.png", dpi=300)
plt.close()

# ============================================================
# 6. Separar variables predictoras y variable objetivo
# ============================================================

X = df.drop(columns=["target"])
y = df["target"]

# ============================================================
# 7. Aplicación de PCA
# ============================================================

pca = PCA(n_components=2)
componentes = pca.fit_transform(X)

print("\n====================================================")
print("PCA")
print("====================================================")
print("Varianza explicada por cada componente:")
print(pca.explained_variance_ratio_)
print("Varianza total explicada:")
print(sum(pca.explained_variance_ratio_))

plt.figure(figsize=(8, 6))
plt.scatter(componentes[:, 0], componentes[:, 1], c=y, alpha=0.7)
plt.title("PCA de pacientes diabéticos")
plt.xlabel("Componente principal 1")
plt.ylabel("Componente principal 2")
plt.colorbar(label="Progresión de la enfermedad")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{carpeta_imagenes}/06_pca_target.png", dpi=300)
plt.close()

# ============================================================
# 8. Agrupamiento mediante K-Means
# ============================================================

print("\n====================================================")
print("K-MEANS - COEFICIENTE DE SILUETA")
print("====================================================")

resultados_silueta = []

for k in range(2, 6):
    modelo_kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    clusters = modelo_kmeans.fit_predict(X)
    silueta = silhouette_score(X, clusters)

    resultados_silueta.append({
        "k": k,
        "silueta": silueta
    })

    print(f"k = {k} | Coeficiente de silueta = {silueta:.3f}")

resultados_silueta_df = pd.DataFrame(resultados_silueta)

# Se usa k = 2 porque suele entregar el mejor coeficiente de silueta
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=20
)

df["cluster"] = kmeans.fit_predict(X)

print("\n====================================================")
print("CANTIDAD DE PACIENTES POR CLUSTER")
print("====================================================")
print(df["cluster"].value_counts())

print("\n====================================================")
print("PROGRESIÓN PROMEDIO POR CLUSTER")
print("====================================================")
resumen_cluster = df.groupby("cluster")["target"].agg(
    ["count", "mean", "median", "min", "max"]
)
print(resumen_cluster)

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
plt.savefig(f"{carpeta_imagenes}/07_clusters_pca.png", dpi=300)
plt.close()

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
plt.savefig(f"{carpeta_imagenes}/08_boxplot_clusters.png", dpi=300)
plt.close()

# ============================================================
# 9. Modelamiento predictivo
# ============================================================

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

print("\n====================================================")
print("RESULTADOS DE MODELOS PREDICTIVOS")
print("====================================================")
print(resultados_df)

# Gráfico comparativo de R2
plt.figure(figsize=(8, 5))
plt.bar(resultados_df["Modelo"], resultados_df["R2"])
plt.title("Comparación de modelos según R2")
plt.xlabel("Modelo")
plt.ylabel("R2")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(f"{carpeta_imagenes}/09_modelos_r2.png", dpi=300)
plt.close()

# Gráfico comparativo de RMSE
plt.figure(figsize=(8, 5))
plt.bar(resultados_df["Modelo"], resultados_df["RMSE"])
plt.title("Comparación de modelos según RMSE")
plt.xlabel("Modelo")
plt.ylabel("RMSE")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(f"{carpeta_imagenes}/10_modelos_rmse.png", dpi=300)
plt.close()

# ============================================================
# 10. Importancia de variables usando Random Forest
# ============================================================

modelo_rf = modelos["Random Forest"]

importancias = pd.Series(
    modelo_rf.feature_importances_,
    index=X_modelo.columns
).sort_values(ascending=False)

print("\n====================================================")
print("IMPORTANCIA DE VARIABLES SEGÚN RANDOM FOREST")
print("====================================================")
print(importancias)

plt.figure(figsize=(10, 5))
importancias.plot(kind="bar")
plt.title("Importancia de variables según Random Forest")
plt.xlabel("Variable")
plt.ylabel("Importancia")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(f"{carpeta_imagenes}/11_importancia_variables.png", dpi=300)
plt.close()

# ============================================================
# 11. Comparación de valores reales vs predichos
# ============================================================

pred_rf = modelo_rf.predict(X_test)

comparacion = pd.DataFrame({
    "Real": y_test.values,
    "Predicho": pred_rf
})

print("\n====================================================")
print("COMPARACIÓN ENTRE VALORES REALES Y PREDICHOS")
print("====================================================")
print(comparacion.head(15))

plt.figure(figsize=(7, 5))
plt.scatter(y_test, pred_rf, alpha=0.7)
plt.title("Valores reales vs valores predichos - Random Forest")
plt.xlabel("Valor real")
plt.ylabel("Valor predicho")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{carpeta_imagenes}/12_real_vs_predicho.png", dpi=300)
plt.close()

# ============================================================
# 12. Guardar tablas en CSV para evidencias
# ============================================================

corr_target.to_csv("tabla_correlaciones_target.csv")
resultados_silueta_df.to_csv("tabla_silueta_kmeans.csv", index=False)
resumen_cluster.to_csv("tabla_resumen_clusters.csv")
resultados_df.to_csv("tabla_resultados_modelos.csv", index=False)
importancias.to_csv("tabla_importancia_variables.csv")

print("\n====================================================")
print("ANÁLISIS FINALIZADO")
print("====================================================")
print("Se guardaron las imágenes en la carpeta 'imagenes'.")
print("También se guardaron tablas CSV con resultados principales.")