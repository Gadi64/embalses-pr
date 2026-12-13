"""
evaluar.py - Evalua la precision del modelo de Aqualert contra lineas base.

Como usarlo (en la raiz del repositorio, junto a core.py y la carpeta data/):
    pip install matplotlib scikit-learn xgboost pandas
    python evaluar.py                 # todos los embalses
    python evaluar.py --sitio s50146073
    python evaluar.py --splits 5

Que hace:
  * Para cada embalse con datos suficientes, entrena el modelo con validacion
    cruzada en orden cronologico (siempre entrena con el pasado y prueba con el
    futuro; deja un hueco de HORIZONTE horas para que no se filtre informacion).
  * Compara el modelo contra dos lineas base:
      1) "No change": predice que el nivel no cambia.
      2) "Trend": extiende la tendencia de las ultimas 6 horas.
  * Reporta error en pies (MAE y RMSE), mejora sobre la linea base, precision
    al clasificar sube/baja/estable, y el error en horas de lluvia fuerte.
  * Guarda todo en la carpeta evaluacion/ (CSV, resumen en Markdown y graficas).

IMPORTANTE: los parametros de nuevo_modelo() deben ser los mismos que usa
core.entrenar. Si cambias uno, cambia el otro.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

try:
    import core
except Exception as e:  # pragma: no cover
    sys.exit(f"No pude importar core.py ({e}). Ejecuta este script desde la raiz del repositorio.")

UMBRAL = 0.2          # pies: cambio minimo para decir "sube" o "baja"
MIN_HORAS = 500       # igual que core.entrenar
PERCENTIL_PESO = 0.85  # igual que core.entrenar
PESO_ALTO = 8          # igual que core.entrenar
SALIDA = Path("evaluacion")


def nuevo_modelo():
    # COPIA AQUI los mismos parametros que usa core.entrenar
    return XGBRegressor(n_estimators=200, learning_rate=0.02, max_depth=2,
                        subsample=0.7, colsample_bytree=0.8, random_state=42)


def clase(x, u=UMBRAL):
    x = np.asarray(x, dtype=float)
    return np.where(x > u, "sube", np.where(x < -u, "baja", "estable"))


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def cargar(clave):
    """Usa las funciones de core.py para construir las mismas variables del modelo."""
    try:
        u = core._leer(core._ruta(clave, "usgs"))
        m = core._leer(core._ruta(clave, "meteo"))
        d, feats = core.construir(u, m, True)
    except AttributeError as e:
        sys.exit("Tu core.py no tiene alguna funcion que uso (_leer, _ruta o construir): "
                 f"{e}. Mandame core.py y lo ajusto.")
    return d.dropna(), feats


def evaluar_sitio(clave, splits):
    d, feats = cargar(clave)
    if len(d) < MIN_HORAS:
        return None, f"solo {len(d)} horas utilizables (minimo {MIN_HORAS})"
    h = int(getattr(core, "HORIZONTE", 24))

    pred = pd.Series(np.nan, index=d.index)
    for tr_idx, te_idx in TimeSeriesSplit(n_splits=splits, gap=h).split(d):
        tr, te = d.iloc[tr_idx], d.iloc[te_idx]
        w = np.where(tr["gage_height"] > tr["gage_height"].quantile(PERCENTIL_PESO), PESO_ALTO, 1)
        modelo = nuevo_modelo().fit(tr[feats], tr["objetivo"], sample_weight=w)
        pred.iloc[te_idx] = modelo.predict(te[feats])

    t = d[pred.notna()]
    p = pred[pred.notna()]
    y = t["objetivo"]                       # cambio real del nivel en h horas (pies)
    base0 = np.zeros(len(t))                # linea base 1: no cambia
    if "nivel_6h" in t.columns:             # linea base 2: tendencia de 6 h
        base1 = ((t["gage_height"] - t["nivel_6h"]) * (h / 6)).to_numpy()
    else:
        base1 = None

    r = {
        "site": clave,
        "name": core.SITIOS[clave]["nombre"],
        "test_hours": len(t),
        "horizon_h": h,
        "mae_model_ft": mae(y, p),
        "rmse_model_ft": rmse(y, p),
        "mae_nochange_ft": mae(y, base0),
        "mae_trend_ft": mae(y, base1) if base1 is not None else np.nan,
    }
    r["improve_vs_nochange_pct"] = 100 * (1 - r["mae_model_ft"] / r["mae_nochange_ft"]) if r["mae_nochange_ft"] else np.nan
    r["improve_vs_trend_pct"] = (100 * (1 - r["mae_model_ft"] / r["mae_trend_ft"])
                                 if base1 is not None and r["mae_trend_ft"] else np.nan)
    r["direction_acc_model"] = float(np.mean(clase(y) == clase(p)))
    r["direction_acc_nochange"] = float(np.mean(clase(y) == clase(base0)))

    # Horas de lluvia fuerte (10% con mas lluvia acumulada en 24 h)
    if "lluvia_acum_24h" in t.columns:
        fuerte = t["lluvia_acum_24h"] >= t["lluvia_acum_24h"].quantile(0.90)
        r["heavy_rain_hours"] = int(fuerte.sum())
        r["mae_model_heavy_rain_ft"] = mae(y[fuerte], p[fuerte])
        r["mae_nochange_heavy_rain_ft"] = mae(y[fuerte], base0[fuerte.to_numpy()])
    # Horas en que el nivel realmente se movio
    mov = y.abs() > UMBRAL
    r["moving_hours"] = int(mov.sum())
    if mov.any():
        r["mae_model_moving_ft"] = mae(y[mov], p[mov])
        r["mae_nochange_moving_ft"] = mae(y[mov], base0[mov.to_numpy()])
    return (r, (t, p, y)), None


def grafica(clave, nombre, t, p, y):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(y, p, s=6, alpha=0.4, color="#1565c0")
    lim = max(float(np.max(np.abs(y))), float(np.max(np.abs(p)))) * 1.05
    ax[0].plot([-lim, lim], [-lim, lim], "--", color="#2e7d32", label="perfect prediction")
    ax[0].set_xlabel("Actual change in level (ft)")
    ax[0].set_ylabel("Predicted change (ft)")
    ax[0].set_title("Predicted vs actual (out-of-sample)")
    ax[0].legend()
    ultimo = t.index[-1]
    ventana = t.index >= ultimo - pd.Timedelta(days=14)
    ax[1].plot(t.index[ventana], y[ventana], label="Actual change", color="#1565c0")
    ax[1].plot(t.index[ventana], p[ventana], label="Model", color="#2e7d32", linestyle="--")
    ax[1].set_title("Last 14 days of test data")
    ax[1].set_ylabel("Change in level over horizon (ft)")
    ax[1].legend()
    ax[1].tick_params(axis="x", rotation=30)
    fig.suptitle(nombre)
    fig.tight_layout()
    fig.savefig(SALIDA / f"{clave}.png", dpi=150)
    plt.close(fig)


def md_tabla(df):
    cols = [("name", "Reservoir"), ("test_hours", "Test hours"),
            ("mae_model_ft", "Model MAE (ft)"), ("mae_nochange_ft", "No-change MAE (ft)"),
            ("improve_vs_nochange_pct", "Improvement (%)"),
            ("direction_acc_model", "Rise/fall/stable accuracy")]
    lineas = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, f in df.iterrows():
        celdas = []
        for k, _n in cols:
            v = f[k]
            if k == "direction_acc_model":
                celdas.append(f"{100 * v:.0f}%")
            elif k == "improve_vs_nochange_pct":
                celdas.append(f"{v:.0f}%")
            elif isinstance(v, (float, np.floating)):
                celdas.append(f"{v:.2f}")
            else:
                celdas.append(str(v))
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sitio", help="clave de un solo embalse (por ejemplo s50146073)")
    ap.add_argument("--splits", type=int, default=4, help="numero de cortes cronologicos")
    a = ap.parse_args()
    SALIDA.mkdir(exist_ok=True)

    claves = [a.sitio] if a.sitio else list(core.SITIOS)
    filas, omitidos = [], []
    for k in claves:
        if k not in core.SITIOS:
            omitidos.append((k, "no esta en sitios.json"))
            continue
        try:
            res, motivo = evaluar_sitio(k, a.splits)
        except Exception as e:
            omitidos.append((k, f"error: {e}"))
            continue
        if res is None:
            omitidos.append((k, motivo))
            continue
        r, (t, p, y) = res
        filas.append(r)
        grafica(k, r["name"], t, p, y)
        print(f"[{k}] {r['name']}: modelo {r['mae_model_ft']:.2f} ft vs 'no cambia' "
              f"{r['mae_nochange_ft']:.2f} ft  ({r['improve_vs_nochange_pct']:+.0f}%)")

    if not filas:
        sys.exit("Ningun embalse tenia datos suficientes. Motivos: " + "; ".join(f"{k}: {m}" for k, m in omitidos))

    df = pd.DataFrame(filas).sort_values("improve_vs_nochange_pct", ascending=False)
    df.to_csv(SALIDA / "resultados.csv", index=False)

    mejor = int((df["improve_vs_nochange_pct"] > 0).sum())
    resumen = [
        "# Aqualert model evaluation",
        "",
        f"Chronological cross-validation ({a.splits} splits, {int(df['horizon_h'].iloc[0])} h gap), "
        "always training on the past and testing on the future.",
        "Baseline 'No-change' predicts that the level will not change.",
        "",
        md_tabla(df),
        "",
        f"The model beat the no-change baseline at {mejor} of {len(df)} reservoirs.",
        f"Median improvement: {df['improve_vs_nochange_pct'].median():.0f}%.",
        "",
    ]
    if omitidos:
        resumen += ["Skipped:", ""] + [f"- {k}: {m}" for k, m in omitidos] + [""]
    (SALIDA / "resumen.md").write_text("\n".join(resumen), encoding="utf-8")

    print(f"\nListo. Revisa la carpeta {SALIDA}/ (resultados.csv, resumen.md y una grafica por embalse).")
    print(f"El modelo supero a la linea base 'no cambia' en {mejor} de {len(df)} embalses.")
    for k, m in omitidos:
        print(f"  Omitido {k}: {m}")


if __name__ == "__main__":
    main()
