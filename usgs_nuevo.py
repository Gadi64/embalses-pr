"""
usgs_nuevo.py - Descarga de datos de USGS con la API NUEVA (api.waterdata.usgs.gov).

USGS apaga el servicio viejo (waterservices.usgs.gov) el 22 de febrero de 2027 y ya
lo esta degradando. Este archivo reemplaza a core.descargar_usgs con la misma firma:
    descargar_usgs(site, desde=None, hasta=None)  ->  DataFrame[datetime, gage_height, discharge]
Las horas siguen siendo hora local de Puerto Rico (sin zona), igual que antes.

Clave de API (gratis, recomendada): https://api.waterdata.usgs.gov/signup
    PowerShell:  $env:USGS_API_KEY="tu_clave"
Sin clave sirve para pruebas, pero te limitan a pocas consultas por hora.

Prueba rapida:  python usgs_nuevo.py
"""
import os
import time

import numpy as np
import pandas as pd
import requests

URL = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items"
PRIORIDAD_NIVEL = ["00065", "72379"]   # igual que core.py
CAUDAL = "00060"
ZONA = "America/Puerto_Rico"
_TIEMPO = ["time", "datetime"]   # nombres posibles del parametro de tiempo; se recuerda el que funcione


def _get(url, params=None, intentos=4):
    headers = {"Accept": "application/json"}
    if os.environ.get("USGS_API_KEY"):
        headers["X-Api-Key"] = os.environ["USGS_API_KEY"]
    for i in range(intentos):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=90)
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r
        except (requests.ConnectionError, requests.Timeout):
            pass
        if i < intentos - 1:
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"Sin respuesta de {url.split('/')[2]} tras {intentos} intentos "
                       "(si ves 429, falta la clave USGS_API_KEY o pasaste el limite por hora)")


def _utc(ts):
    """Hora local de PR (sin zona) -> texto UTC para la API."""
    return pd.Timestamp(ts).tz_localize(ZONA).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _pedir(base, intervalo):
    """Primera pagina: prueba 'time' y, si la API responde 400, prueba 'datetime'."""
    for k, nombre in enumerate(_TIEMPO):
        p = dict(base)
        p[nombre] = intervalo
        try:
            j = _get(URL, p).json()
        except requests.HTTPError as e:
            r = e.response
            if r is not None and r.status_code == 400 and k < len(_TIEMPO) - 1:
                continue
            cuerpo = r.text[:400] if r is not None else ""
            raise RuntimeError(f"La API respondio {getattr(r, 'status_code', '?')}: {cuerpo}") from e
        if k:                                   # recuerda el nombre que si funciono
            _TIEMPO.remove(nombre)
            _TIEMPO.insert(0, nombre)
        return j
    raise RuntimeError("La API rechazo la consulta")


def _valores(site, parametro, desde, hasta):
    """Todos los valores de un parametro, siguiendo los enlaces 'next'."""
    if desde is None:
        intervalo = "PT72H"
    else:
        fin = hasta if hasta is not None else pd.Timestamp.now(tz=ZONA).tz_localize(None)
        intervalo = f"{_utc(desde)}/{_utc(fin)}"
    base = {"monitoring_location_id": f"USGS-{site}", "parameter_code": parametro,
            "limit": 10000, "f": "json", "skipGeometry": "TRUE"}
    j = _pedir(base, intervalo)
    filas = []
    while True:
        for f in j.get("features", []):
            p = f.get("properties", {})
            if p.get("time") is not None and p.get("value") is not None:
                filas.append((p["time"], p["value"]))
        url = next((l["href"] for l in j.get("links", []) if l.get("rel") == "next"), None)
        if not url:
            break
        time.sleep(0.3)
        j = _get(url).json()                   # el enlace 'next' ya trae todos los parametros
    if not filas:
        return pd.Series(dtype=float)
    t = pd.to_datetime([a for a, _ in filas], utc=True).tz_convert(ZONA).tz_localize(None)
    s = pd.Series(pd.to_numeric([b for _, b in filas], errors="coerce"), index=t)
    return s[~s.index.duplicated(keep="last")].sort_index()


def descargar_usgs(site, desde=None, hasta=None):
    vacio = pd.DataFrame(columns=["datetime", "gage_height", "discharge"])
    nivel = pd.Series(dtype=float)
    for par in PRIORIDAD_NIVEL:                 # primer parametro de nivel que tenga datos
        nivel = _valores(site, par, desde, hasta)
        if len(nivel):
            break
    if nivel.empty:
        return vacio
    caudal = _valores(site, CAUDAL, desde, hasta)
    df = pd.DataFrame({"gage_height": nivel})
    df["discharge"] = caudal.reindex(df.index) if len(caudal) else np.nan
    df = df.dropna(subset=["gage_height"]).rename_axis("datetime").reset_index()
    return df[["datetime", "gage_height", "discharge"]]


if __name__ == "__main__":
    # Autoprueba: ultimas 72 horas de Lago La Plata (50045000)
    d = descargar_usgs("50045000")
    print(f"Filas: {len(d)}")
    if len(d):
        print(d.head(3).to_string(index=False))
        print("...")
        print(d.tail(3).to_string(index=False))
        print(f"\nPrimera hora: {d['datetime'].min()}   Ultima hora: {d['datetime'].max()}  (hora de Puerto Rico)")
        print("OK: la API nueva responde.")
    else:
        print("La consulta no devolvio datos. Copia este mensaje y mandamelo.")