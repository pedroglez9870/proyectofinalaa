"""
Paso 2: ingeniería de características y variables objetivo.

Regla de oro: cada fila t solo puede usar información disponible al CIERRE
de la hora t. Los objetivos miran al futuro (t+1, ..., t+24) y por eso se
calculan con shift negativo; las características nunca.

Uso:
    python src/features.py
"""
import numpy as np
import pandas as pd

import config


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Relative Strength Index con suavizado de Wilder."""
    delta = close.diff()
    subida = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    bajada = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()

    rs = subida / bajada.replace(0, np.nan)
    indicador = 100 - 100 / (1 + rs)

    indicador = indicador.mask((bajada == 0) & (subida > 0), 100)
    indicador = indicador.mask((subida == 0) & (bajada > 0), 0)
    indicador = indicador.mask((subida == 0) & (bajada == 0), 50)

    return indicador


def construir_features(h: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=h.index)
    logc = np.log(h["Close"])
    r = logc.diff()                                  # retorno logarítmico horario
    f["ret_1h"] = r

    # Retornos pasados a varios horizontes (momentum)
    for k in [3, 6, 12, 24, 72, 168]:
        f[f"ret_{k}h"] = logc - logc.shift(k)
    # Retardos del retorno horario (para modelos tabulares)
    for k in range(1, 6):
        f[f"ret_lag{k}"] = r.shift(k)

    # Volatilidad realizada pasada (desviación típica de retornos horarios)
    for k in [6, 24, 168]:
        f[f"vol_{k}h"] = r.rolling(k).std()
    # Rango alto-bajo de la vela (estimador de Parkinson, por hora)
    f["rango_hl"] = np.log(h["High"] / h["Low"])
    f["rango_hl_24h"] = f["rango_hl"].rolling(24).mean()

    # Indicadores técnicos normalizados (para que no dependan del nivel de precio)
    f["rsi_14"] = rsi(h["Close"], 14) / 100.0
    ema12 = h["Close"].ewm(span=12, adjust=False).mean()
    ema26 = h["Close"].ewm(span=26, adjust=False).mean()
    f["macd_rel"] = (ema12 - ema26) / h["Close"]
    sma20 = h["Close"].rolling(20).mean()
    std20 = h["Close"].rolling(20).std()
    f["bollinger_b"] = (h["Close"] - (sma20 - 2 * std20)) / (4 * std20)
    for k in [24, 168]:
        f[f"dist_sma_{k}h"] = logc - np.log(h["Close"].rolling(k).mean())

    # Volumen: log y z-score respecto a la última semana
    logv = np.log1p(h["Volume"])
    f["log_vol"] = logv
    f["vol_z_168h"] = (logv - logv.rolling(168).mean()) / logv.rolling(168).std()

    # Calendario (codificación cíclica: las 23h están "cerca" de las 0h)
    hora = h.index.hour
    dia = h.index.dayofweek
    f["hora_sin"] = np.sin(2 * np.pi * hora / 24)
    f["hora_cos"] = np.cos(2 * np.pi * hora / 24)
    f["dia_sin"] = np.sin(2 * np.pi * dia / 7)
    f["dia_cos"] = np.cos(2 * np.pi * dia / 7)

    # ---------------- Objetivos (miran al futuro) ----------------
    r_fut = r.shift(-1)
    f["y_ret_sig"] = r_fut                          # retorno de la hora siguiente
    f["y_dir"] = (r_fut > 0).astype(float)          # 1 = sube, 0 = baja/igual
    f.loc[r_fut.isna(), "y_dir"] = np.nan
    # Volatilidad realizada de las próximas 24 h: sqrt(sum r_{t+1..t+24}^2)
    rv = (r ** 2).rolling(config.HORIZONTE_VOL).sum().shift(-config.HORIZONTE_VOL)
    f["y_vol"] = np.sqrt(rv)
    f["y_logvol"] = np.log(f["y_vol"])
    # Volatilidad realizada de las ÚLTIMAS 24 h (misma definición, para HAR y naive)
    f["rv_pasada_24h"] = np.sqrt((r ** 2).rolling(24).sum())
    f["log_rv_d"] = np.log(f["rv_pasada_24h"])
    # Componentes HAR (Corsi, 2009): media de la RV diaria en 1 semana y 1 mes
    f["log_rv_w"] = np.log(f["rv_pasada_24h"].rolling(24 * 7).mean())
    f["log_rv_m"] = np.log(f["rv_pasada_24h"].rolling(24 * 30).mean())
    return f


# Columnas que entran a los modelos tabulares (logística, lineal, SGD, MLP)
FEATURES_TABULARES = [
    "ret_1h", "ret_3h", "ret_6h", "ret_12h", "ret_24h", "ret_72h", "ret_168h",
    "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag4", "ret_lag5",
    "vol_6h", "vol_24h", "vol_168h", "rango_hl", "rango_hl_24h",
    "rsi_14", "macd_rel", "bollinger_b", "dist_sma_24h", "dist_sma_168h",
    "log_vol", "vol_z_168h", "hora_sin", "hora_cos", "dia_sin", "dia_cos",
    "log_rv_d", "log_rv_w", "log_rv_m",
]
# Columnas que ve la red recurrente EN CADA PASO de la ventana (la propia
# secuencia ya aporta los retardos, así que no hacen falta ret_lagk)
FEATURES_SECUENCIA = [
    "ret_1h", "rango_hl", "vol_24h", "rsi_14", "macd_rel", "bollinger_b",
    "dist_sma_24h", "vol_z_168h", "hora_sin", "hora_cos", "dia_sin", "dia_cos",
    "log_rv_d",
]
OBJETIVOS = ["y_ret_sig", "y_dir", "y_vol", "y_logvol"]


def periodos(idx: pd.DatetimeIndex):
    """Devuelve las fechas de corte train / validación / test."""
    fin = idx.max()
    ini_test = (fin - pd.DateOffset(months=config.MESES_TEST)).normalize()
    ini_val = ini_test - pd.DateOffset(months=config.MESES_VALIDACION)
    return pd.Timestamp(config.INICIO_MODELADO, tz="UTC"), ini_val, ini_test


if __name__ == "__main__":
    h = pd.read_parquet(config.PARQUET_HORAS)
    # Antes de 2018 hay horas sin movimiento -> log(0); se descartan después
    with np.errstate(divide="ignore"):
        f = construir_features(h)
    f = f[f.index >= pd.Timestamp(config.INICIO_MODELADO, tz="UTC")]
    # Quitamos filas sin objetivo (final de la serie) o con NaN en features
    f = f.replace([np.inf, -np.inf], np.nan)
    f = f.dropna(subset=FEATURES_TABULARES + OBJETIVOS)
    f.to_parquet(config.PARQUET_FEATURES)
    ini, ini_val, ini_test = periodos(f.index)
    print(f"Filas con features: {len(f):,}  ({f.index.min()} -> {f.index.max()})")
    print(f"Train: {ini.date()} -> {ini_val.date()} | Val: {ini_val.date()} -> "
          f"{ini_test.date()} | Test (reservado): {ini_test.date()} -> fin")
    print(f"% horas que suben: {100 * f['y_dir'].mean():.2f}")
