import json, sys, joblib, pandas as pd, core
from pathlib import Path

OUT = Path("docs/data"); (OUT / "historial").mkdir(parents=True, exist_ok=True)
desde = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None

def modelo_viejo(pkl):
    if not pkl.exists(): return True
    art = joblib.load(pkl)
    f = art.get("fecha")
    # Tambien reentrena si el modelo es de antes de la validacion
    return "confiable" not in art or f is None or core.ahora() - pd.Timestamp(f) > pd.Timedelta(days=7)

resumen = []
for k, s in core.SITIOS.items():
    item = {"id": k, "nombre": s["nombre"], "lat": s["lat"], "lon": s["lon"], "estado": "ok"}
    try:
        core.actualizar_sitio(k, desde)
        if modelo_viejo(core.MODELOS / f"{s['usgs']}.pkl"):
            core.entrenar(k)
        item.update(core.predecir(k))
        if not item["confiable"]:
            # Hay nivel actual, pero el modelo no demostro ganarle a "el nivel no cambia"
            item["estado"] = "sin_prediccion"
            for campo in ("nivel_predicho", "hora_objetivo", "error_tipico"):
                item.pop(campo, None)
        (OUT / "historial" / f"{k}.json").write_text(json.dumps(core.historial(k, 24)))
    except Exception as e:
        item.update(estado="sin_datos", detalle=str(e)[:150])
    resumen.append(item)

(OUT / "predicciones.json").write_text(
    json.dumps({"actualizado": str(core.ahora()), "sitios": resumen}, ensure_ascii=False))
n_ok = sum(i["estado"] == "ok" for i in resumen)
n_sp = sum(i["estado"] == "sin_prediccion" for i in resumen)
print(f"{n_ok} con prediccion validada, {n_sp} solo con nivel actual, "
      f"{len(resumen) - n_ok - n_sp} sin datos (de {len(resumen)} sitios)")
