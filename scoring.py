"""
LEAD SCORING PIPELINE
=====================
Modelo de priorización de leads educativos: predice probabilidad de compra
y asigna un score de 1 a 5 para priorizar el esfuerzo comercial.

    Score 1 = lead MÁS probable de comprar (prioridad más alta)
    Score 5 = lead MENOS probable de comprar (prioridad más baja)

METODOLOGÍA
-----------
Validación temporal: se entrena con las cosechas más antiguas y se evalúa
sobre la más reciente, replicando el uso real del modelo (scorear leads
futuros con información pasada). Un split aleatorio sobreestimaría el
rendimiento porque mezclaría periodos.

El modelo final que se despliega se reentrena con el 100% de la data,
pero las métricas reportadas provienen exclusivamente del set de test.

VARIABLES EXCLUIDAS A PROPÓSITO
-------------------------------
- 'segmento' (RFM): el snapshot disponible es un corte único aplicado igual
  a las 3 cosechas, lo que introduce leakage — "tener segmento" incluye
  matrículas ocurridas DENTRO de las ventanas que se quieren predecir.
  Reincorporable solo si se reconstruye el RFM con un corte propio por
  cosecha, anterior al inicio de cada periodo de consulta.
- 'PAIS_LIMPIO': ~92% nulo y casi sin varianza en los casos no nulos.

DESBALANCE
----------
La tasa de conversión es ~1%. Por eso:
  - class_weight='balanced' en el modelo
  - las métricas son AUC-ROC, Average Precision y lift por score
  - accuracy NO se reporta: un modelo trivial que prediga "no compra"
    para todos alcanza ~99% y no tiene valor operativo

INPUT  : un archivo por cosecha con el resumen agregado por lead
OUTPUT : leads_scoreados.xlsx, modelo_lead_scoring.pkl, metricas.txt
"""

import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

# ==================================================================
# 0. CONFIGURACIÓN
# ==================================================================
RUTA_ENTRADA = os.getenv("RUTA_ENTRADA", "./data/")
RUTA_SALIDA = os.getenv("RUTA_SALIDA", "./output/")

# Orden cronológico. Las primeras entrenan, la última evalúa.
COSECHAS = {
    "1": "resumen_cosecha_01.xlsx",
    "2": "resumen_cosecha_02.xlsx",
    "3": "resumen_cosecha_03.xlsx",
}
COSECHA_TEST = "3"

SENTINEL_DIAS = 400   # imputación de recencia cuando nunca hubo consulta del canal
RANDOM_STATE = 42

# Columnas con datos personales: se usan como llave interna pero NO se exportan.
COLS_PII = ["CELULAR", "NOMBRES_LIMPIO", "APELLIDOS_LIMPIO", "EMAIL_LIMPIO"]


# ==================================================================
# 1. CARGA
# ==================================================================
def cargar_cosechas(archivos=COSECHAS, ruta=RUTA_ENTRADA):
    """Apila las cosechas en un solo DataFrame, marcando el origen."""
    dfs = []
    for cosecha_id, nombre in archivos.items():
        d = pd.read_excel(os.path.join(ruta, nombre))
        d["COSECHA_ID"] = cosecha_id
        dfs.append(d)
        print(f"  Cosecha {cosecha_id}: {d.shape[0]:,} leads")
    df = pd.concat(dfs, ignore_index=True)
    print(f"Base consolidada: {df.shape[0]:,} filas x {df.shape[1]} columnas")
    return df


# ==================================================================
# 2. FEATURE ENGINEERING
# ==================================================================
def construir_features(df, sentinel=SENTINEL_DIAS):
    df = df.copy()

    df["TARGET"] = (df["COMPRO_O_NO"] == "Sí compró").astype(int)

    # DIAS_ULT_PAUTA / DIAS_ULT_ORG llegan NaN cuando el lead nunca tuvo una
    # consulta de ese canal. Se imputa con un centinela (peor recencia posible)
    # y se deja un flag explícito: "nunca tuvo" es información, no un vacío.
    df["NUNCA_PAUTA"] = df["DIAS_ULT_PAUTA"].isna().astype(int)
    df["NUNCA_ORG"] = df["DIAS_ULT_ORG"].isna().astype(int)
    df["DIAS_ULT_PAUTA_IMP"] = df["DIAS_ULT_PAUTA"].fillna(sentinel)
    df["DIAS_ULT_ORG_IMP"] = df["DIAS_ULT_ORG"].fillna(sentinel)

    cols_consultas = [
        "TOTAL_CONSULTAS_DIPLOMAS",
        "TOTAL_CONSULTAS_ESPEC",
        "TOTAL_CONSULTAS_MDP",
        "TOTAL_CONSULTAS_WEBINAR",
        "TOTAL_CONSULTAS_OTROS",
    ]
    df["TOTAL_CONSULTAS"] = df[cols_consultas].sum(axis=1)

    features = cols_consultas + [
        "TOTAL_CONSULTAS",
        "TOTAL_ORIGEN_FACEBOOK",
        "TOTAL_ORIGEN_INSTAGRAM",
        "TOTAL_ORIGEN_WHATSAPP",
        "TOTAL_ORIGEN_WEB_LANDING",
        "TOTAL_ORIGEN_EVENTOS_RETOS",
        "TOTAL_CONSULTAS_PAUTA",
        "TOTAL_CONSULTAS_ORG",
        "TOTAL_CODIGO_REFERIDO",
        "DIAS_ULT_CONS",
        "DIAS_ULT_PAUTA_IMP",
        "DIAS_ULT_ORG_IMP",
        "NUNCA_PAUTA",
        "NUNCA_ORG",
    ]

    # Flag de resolución de identidad (ver README, sección Limitaciones).
    if "IDENTIDAD_INCONSISTENTE" in df.columns:
        df["IDENTIDAD_INCONSISTENTE"] = df["IDENTIDAD_INCONSISTENTE"].fillna(0).astype(int)
        features.append("IDENTIDAD_INCONSISTENTE")

    faltantes = [c for c in features if c not in df.columns]
    if faltantes:
        raise KeyError(f"Faltan columnas esperadas en el input: {faltantes}")

    return df, features


# ==================================================================
# 3. MODELO
# ==================================================================
def crear_modelo():
    """Hiperparámetros conservadores a propósito: con ~1% de positivos,
    un modelo profundo memoriza el ruido de la clase minoritaria."""
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


# ==================================================================
# 4. SCORE 1-5
# ==================================================================
def asignar_score(proba, cortes=None):
    """Convierte probabilidad en score 1-5 (1 = más probable).

    Los cortes se calculan por quintiles SOBRE EL SET DE ENTRENAMIENTO y se
    reutilizan tal cual en test y en producción. Recalcularlos sobre datos
    nuevos rompería la comparabilidad entre corridas.
    """
    if cortes is None:
        _, cortes = pd.qcut(proba, 5, retbins=True, duplicates="drop")
        if len(cortes) < 6:
            print(f"  AVISO: quintiles colapsados ({len(cortes)-1} grupos). "
                  "Hay muchas probabilidades empatadas; los grupos no serán "
                  "de 20% cada uno.")
    score_creciente = np.clip(np.digitize(proba, cortes[1:-1]) + 1, 1, 5)
    return 6 - score_creciente, cortes   # invertido: 1 = más probable


# ==================================================================
# 5. EVALUACIÓN (solo sobre datos no vistos)
# ==================================================================
def tabla_lift(y_true, scores):
    """Tabla de Pareto: qué % de las ventas concentra cada score."""
    t = pd.DataFrame({"SCORE": scores, "TARGET": y_true})
    tabla = t.groupby("SCORE")["TARGET"].agg(ventas="sum", leads="count")
    tabla["conversion_%"] = (tabla["ventas"] / tabla["leads"] * 100).round(3)
    tabla["%_leads"] = (tabla["leads"] / tabla["leads"].sum() * 100).round(2)
    tabla["%_ventas"] = (tabla["ventas"] / tabla["ventas"].sum() * 100).round(2)
    tabla = tabla.sort_index()
    tabla["%_ventas_acum"] = tabla["%_ventas"].cumsum().round(2)
    tabla["%_leads_acum"] = tabla["%_leads"].cumsum().round(2)

    # Lift = cuántas veces mejor que elegir al azar
    tasa_base = y_true.mean() * 100
    tabla["lift"] = (tabla["conversion_%"] / tasa_base).round(2)
    return tabla


def evaluar(df, features, cosecha_test=COSECHA_TEST):
    """Entrena con las cosechas antiguas, evalúa sobre la más reciente."""
    train = df[df["COSECHA_ID"] != cosecha_test]
    test = df[df["COSECHA_ID"] == cosecha_test]

    print(f"\nTrain: {len(train):,} leads ({train['TARGET'].sum()} compras, "
          f"{train['TARGET'].mean()*100:.2f}%)")
    print(f"Test : {len(test):,} leads ({test['TARGET'].sum()} compras, "
          f"{test['TARGET'].mean()*100:.2f}%)")

    if test["TARGET"].sum() < 30:
        print("  AVISO: menos de 30 compras en test. Las métricas tendrán "
              "mucha varianza; interpretarlas con cautela.")

    modelo = crear_modelo()
    modelo.fit(train[features], train["TARGET"])

    proba_train = modelo.predict_proba(train[features])[:, 1]
    proba_test = modelo.predict_proba(test[features])[:, 1]

    auc_train = roc_auc_score(train["TARGET"], proba_train)
    auc_test = roc_auc_score(test["TARGET"], proba_test)
    ap_test = average_precision_score(test["TARGET"], proba_test)

    print(f"\n{'='*55}")
    print("MÉTRICAS SOBRE DATOS NO VISTOS")
    print(f"{'='*55}")
    print(f"AUC-ROC (train)      : {auc_train:.4f}")
    print(f"AUC-ROC (test)       : {auc_test:.4f}   <-- la que cuenta")
    print(f"Average Precision    : {ap_test:.4f}   (baseline: {test['TARGET'].mean():.4f})")
    print(f"Brecha train-test    : {auc_train - auc_test:.4f}")
    if auc_train - auc_test > 0.10:
        print("  AVISO: brecha alta, hay sobreajuste. Considerar reducir "
              "max_depth o subir min_samples_leaf.")

    _, cortes = asignar_score(proba_train)
    score_test, _ = asignar_score(proba_test, cortes)

    tabla = tabla_lift(test["TARGET"].values, score_test)
    print("\n=== Lift por score en test (score 1 = más probable) ===")
    print(tabla)

    importancias = (
        pd.Series(modelo.feature_importances_, index=features)
        .sort_values(ascending=False)
    )
    print("\n=== Top 10 variables ===")
    print(importancias.head(10).round(4))

    return {
        "auc_train": auc_train,
        "auc_test": auc_test,
        "average_precision": ap_test,
        "tabla_lift": tabla,
        "importancias": importancias,
    }


# ==================================================================
# 6. MODELO FINAL PARA PRODUCCIÓN
# ==================================================================
def entrenar_final(df, features):
    """Reentrena con toda la data disponible. Las métricas reportadas
    siguen siendo las de evaluar(), no las de este modelo."""
    modelo = crear_modelo()
    modelo.fit(df[features], df["TARGET"])
    proba = modelo.predict_proba(df[features])[:, 1]
    score, cortes = asignar_score(proba)
    return modelo, proba, score, cortes


# ==================================================================
# 7. EXPORTACIÓN
# ==================================================================
def exportar(df, metricas, ruta_salida=RUTA_SALIDA):
    os.makedirs(ruta_salida, exist_ok=True)

    cols_export = [c for c in ["LEAD_ID", "COSECHA_ID", "PROBABILIDAD",
                               "SCORE_1_5", "NRO_COMPRAS", "COMPRO_O_NO"]
                   if c in df.columns]
    df_export = df[cols_export].sort_values(["COSECHA_ID", "SCORE_1_5"])
    df_export["PROBABILIDAD"] = df_export["PROBABILIDAD"].round(4)

    ruta_excel = os.path.join(ruta_salida, "leads_scoreados.xlsx")
    with pd.ExcelWriter(ruta_excel, engine="openpyxl") as writer:
        df_export.to_excel(writer, index=False, sheet_name="Leads_Scoreados")
        metricas["tabla_lift"].to_excel(writer, sheet_name="Lift_Test")
        metricas["importancias"].to_frame("importancia").to_excel(
            writer, sheet_name="Importancias")
    print(f"\nExcel exportado: {ruta_excel}")

    ruta_txt = os.path.join(ruta_salida, "metricas.txt")
    with open(ruta_txt, "w", encoding="utf-8") as f:
        f.write(f"Ejecución: {datetime.now():%Y-%m-%d %H:%M}\n")
        f.write(f"scikit-learn: {sklearn.__version__}\n\n")
        f.write(f"AUC-ROC test      : {metricas['auc_test']:.4f}\n")
        f.write(f"AUC-ROC train     : {metricas['auc_train']:.4f}\n")
        f.write(f"Average Precision : {metricas['average_precision']:.4f}\n\n")
        f.write("Lift por score (test):\n")
        f.write(metricas["tabla_lift"].to_string())
    print(f"Métricas exportadas: {ruta_txt}")

    return ruta_excel


def guardar_modelo(modelo, features, cortes, metricas, ruta_salida=RUTA_SALIDA):
    """Guarda el modelo y todo lo necesario para scorear leads nuevos.

    Sin 'features' (orden de columnas) y 'cortes' el modelo es inutilizable.
    La versión de sklearn se guarda porque un pickle no es portable entre
    versiones distintas de la librería.
    """
    ruta = os.path.join(ruta_salida, "modelo_lead_scoring.pkl")
    with open(ruta, "wb") as f:
        pickle.dump({
            "modelo": modelo,
            "features": features,
            "cortes_quintiles": cortes,
            "sentinel_dias": SENTINEL_DIAS,
            "sklearn_version": sklearn.__version__,
            "auc_test": metricas["auc_test"],
            "fecha_entrenamiento": datetime.now().isoformat(),
        }, f)
    print(f"Modelo exportado: {ruta}")
    return ruta


# ==================================================================
# MAIN
# ==================================================================
if __name__ == "__main__":
    print("Cargando cosechas...")
    df = cargar_cosechas()

    df, FEATURES = construir_features(df)
    print(f"\nFeatures ({len(FEATURES)}): {FEATURES}")

    # Paso 1: medir honestamente sobre datos no vistos
    metricas = evaluar(df, FEATURES)

    # Paso 2: modelo final con toda la data (para producción)
    print(f"\n{'='*55}")
    print("Entrenando modelo final con el 100% de la data...")
    modelo, proba, score, cortes = entrenar_final(df, FEATURES)
    df["PROBABILIDAD"] = proba
    df["SCORE_1_5"] = score

    # LEAD_ID anónimo: permite trazabilidad sin exponer datos personales
    if "CELULAR" in df.columns:
        df["LEAD_ID"] = pd.util.hash_pandas_object(
            df["CELULAR"].astype(str), index=False).astype(str).str[:12]

    exportar(df, metricas)
    guardar_modelo(modelo, FEATURES, cortes, metricas)
    print("\nListo.")
