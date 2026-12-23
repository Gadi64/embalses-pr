"""
modelo_nuevo.py - Modelo de Aqualert CON VALIDACION.

Reemplaza core.entrenar y core.predecir (se conecta con 1 linea al final de core.py).
Cambios respecto a la version anterior:
  1. Minimiza el error absoluto (fue la mejor variante en las pruebas).
  2. Antes de guardar cada modelo, lo valida en orden cronologico (entrena con el
     pasado, prueba con el futuro) y lo compara con "el nivel no cambia".
  3. Solo se marca como 'confiable' si mejora a esa referencia en al menos
     MEJORA_MIN por ciento Y gana en al menos PLIEGUES_MIN de los 4 cortes.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

import core

MEJORA_MIN, PLIEGUES_MIN = 3.0, 4


def _nuevo():
    return XGBRegressor(n_estimators=200, learning_rate=0.02, max_depth=2, subsample=0.7,
                        colsample_bytree=0.8, random_state=42, objective="reg:absoluteerror")


def _peso(x, ref):
    return np.where(x["gage_height"] > ref["gage_height"].quantile(0.85), 8, 1)


def validar(d, feats, cortes=4):
    """Entrena con el pasado, prueba con el futuro, compara con 'el nivel no cambia'."""
    ys, ps, ganados, n = [], [], 0, 0
    for tr_i, te_i in TimeSeriesSplit(n_splits=cortes, gap=core.HORIZONTE).split(d):
        tr, te = d.iloc[tr_i], d.iloc[te_i]
        m = _nuevo().fit(tr[feats], tr["objetivo"], sample_weight=_peso(tr, tr))
        p, y = m.predict(te[feats]), te["objetivo"].to_numpy()
        ganados += int(np.mean(np.abs(y - p)) < np.mean(np.abs(y)))
        n += 1
        ys.append(y)
        ps.append(p)
    y, p = np.concatenate(ys), np.concatenate(ps)
    mae_mod, mae_base = float(np.mean(np.abs(y - p))), float(np.mean(np.abs(y)))
    mejora = 100 * (1 - mae_mod / mae_base) if mae_base else 0.0
    return {"mejora_pct": round(mejora, 1), "cortes_ganados": ganados, "cortes": n,
            "mae_modelo": round(mae_mod, 3), "mae_nochange": round(mae_base, 3)}


def entrenar(clave):
    d, feats = core.construir(core._leer(core._ruta(clave, "usgs")),
                              core._leer(core._ruta(clave, "meteo")), True)
    d = d.dropna()
    if len(d) < 500:
        raise ValueError(f"Solo {len(d)} horas utilizables; se necesitan al menos 500 (~3 semanas).")
    val = validar(d, feats)
    confiable = bool(val["mejora_pct"] >= MEJORA_MIN and val["cortes_ganados"] >= PLIEGUES_MIN)
    corte = int(len(d) * 0.8)
    tr, te = d.iloc[:corte], d.iloc[corte:]
    prueba = _nuevo().fit(tr[feats], tr["objetivo"], sample_weight=_peso(tr, tr))
    mae = float(mean_absolute_error(te["objetivo"], prueba.predict(te[feats])))
    final = _nuevo().fit(d[feats], d["objetivo"], sample_weight=_peso(d, tr))   # reentrena con todo
    joblib.dump({"modelo": final, "features": feats, "mae": mae, "fecha": str(core.ahora()),
                 "validacion": val, "confiable": confiable},
                core.MODELOS / f"{core.SITIOS[clave]['usgs']}.pkl")
    return {"horas": len(d), "mae_pies": round(mae, 3), "confiable": confiable, **val}


def predecir(clave):
    u = core._leer(core._ruta(clave, "usgs"))
    if u.empty or u["datetime"].max() < core.ahora() - pd.Timedelta(minutes=30):
        core.actualizar_sitio(clave)
        u = core._leer(core._ruta(clave, "usgs"))
    art = joblib.load(core.MODELOS / f"{core.SITIOS[clave]['usgs']}.pkl")   # FileNotFoundError si no hay modelo
    m = core._leer(core._ruta(clave, "meteo"))
    lim = core.ahora() - pd.Timedelta(days=7)
    d, _ = core.construir(u[u["datetime"] > lim], m[m["datetime"] > lim], False)
    d = d.dropna(subset=art["features"])
    if d.empty or d.index[-1] < core.ahora() - pd.Timedelta(hours=3):
        raise ValueError("Sin datos recientes suficientes (el sensor puede estar fuera de servicio).")
    fila = d.iloc[[-1]]
    delta = float(art["modelo"].predict(fila[art["features"]])[0])
    nivel = float(fila["gage_height"].iloc[0])
    val = art.get("validacion", {})
    return {"sitio": core.SITIOS[clave]["nombre"], "hora_medicion": str(fila.index[0]),
            "hora_objetivo": str(fila.index[0] + pd.Timedelta(hours=core.HORIZONTE)),
            "nivel_actual": round(nivel, 2), "nivel_predicho": round(nivel + delta, 2),
            "error_tipico": round(art["mae"], 2),
            "confiable": bool(val.get("mejora_pct", -999) >= MEJORA_MIN and val.get("cortes_ganados", 0) >= PLIEGUES_MIN),
            "mejora_validada_pct": val.get("mejora_pct"),
            "cortes_ganados": val.get("cortes_ganados"), "cortes": val.get("cortes")}
