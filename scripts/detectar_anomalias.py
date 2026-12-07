"""Aplica la regla de alerta y deja los resultados listos para el tablero.

Es el detector. No calcula predicciones: toma las que ya generó
historial_residuales.py, les aplica el umbral por bloque, variable, distancia
y franja horaria, y escribe dos archivos pequenos que la aplicacion puede
leer sin esfuerzo.

  serie_vigilancia.csv.gz   Una fila cada 10 minutos con lo medido, lo
                            predicho corregido, el umbral y si hay alerta.
  eventos.csv               Una fila por alerta: cuando empezo, cuanto duro,
                            de que tamano fue y en que sentido.

La regla por omision es 2,5 sigma sostenido 60 minutos, con pausa de 30
minutos para no partir en pedazos una misma situacion.

Se corre desde la raiz del repositorio:

    python -m scripts.detectar_anomalias
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from scripts.calibrar_alertas import (cerrar_huecos, leer_residuales,  # noqa: E402
                                      rachas)
from scripts.historial_residuales import franja_de  # noqa: E402

CARPETA = os.path.join("resultados", "anomalias")


def preparar(carpeta, horizonte_util):
    """Une los residuales con su umbral y corrige el sesgo del modelo."""
    ruta_det = os.path.join(carpeta, "residuales.csv.gz")
    ruta_perfil = os.path.join(carpeta, "perfil_error.csv")
    for r in (ruta_det, ruta_perfil):
        if not os.path.isfile(r):
            raise SystemExit(f"Falta {r}. Corre antes "
                             f"scripts/historial_residuales.py")

    d = leer_residuales(ruta_det, horizonte_util)
    perfil = pd.read_csv(ruta_perfil)[
        ["bloque", "variable", "paso", "franja", "sesgo", "sigma"]]
    d["franja"] = franja_de(d["ts"]).astype(str)
    d = d.merge(perfil, on=["bloque", "variable", "paso", "franja"],
                how="left")

    # Lo que se compara es la prediccion corregida por el sesgo propio de ese
    # bloque, variable, distancia y franja. Si un bloque siempre se predice
    # bajo, eso es su normalidad y no una anomalia.
    d["pred_corregida"] = d["pred"] - d["sesgo"]
    d["desvio"] = (d["pred_corregida"] - d["real"]).abs()
    return d


def aplicar_regla(d, multiplo, minimo, pausa):
    """Marca cada punto como en alerta o no, segun la regla elegida."""
    d["umbral"] = multiplo * d["sigma"]
    partes = []
    for _, g in d.groupby(["bloque", "variable"], observed=True):
        g = g.sort_values("ts").copy()
        bandera = cerrar_huecos(g["desvio"] > g["umbral"], g["ts"], pausa)
        largo, _ = rachas(bandera, g["ts"])
        g["alerta"] = largo >= minimo
        partes.append(g)
    return pd.concat(partes, ignore_index=True)


def extraer_eventos(d):
    """Convierte los puntos en alerta en una lista de eventos.

    Un evento es un tramo continuo en alerta. Se guarda su tamano maximo y en
    que sentido ocurrio, porque consumir de mas y consumir de menos son
    noticias distintas para quien recibe el aviso.
    """
    filas = []
    for (b, var), g in d.groupby(["bloque", "variable"], observed=True):
        g = g.sort_values("ts").reset_index(drop=True)
        salto = g.ts.diff() != pd.Timedelta(minutes=10)
        grupo = (g.alerta.ne(g.alerta.shift()) | salto).cumsum()
        for _, e in g[g.alerta].groupby(grupo):
            pico = e.loc[e.desvio.idxmax()]
            filas.append({
                "bloque": b, "variable": var,
                "fecha": e.ts.iloc[0].date().isoformat(),
                "inicio": e.ts.iloc[0], "fin": e.ts.iloc[-1],
                "duracion_min": len(e) * 10,
                "desvio_max": float(e.desvio.max()),
                "veces_el_umbral": float((e.desvio / e.umbral).max()),
                "sentido": ("más de lo previsto"
                            if pico.real > pico.pred_corregida
                            else "menos de lo previsto"),
            })
    ev = pd.DataFrame(filas)
    if ev.empty:
        return ev
    ev["severidad"] = np.where(ev.veces_el_umbral >= 2, "alta",
                               np.where(ev.veces_el_umbral >= 1.4, "media",
                                        "baja"))
    return ev.sort_values(["inicio", "bloque"]).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description="Detector de anomalias de E-Visor")
    p.add_argument("--carpeta", default=CARPETA)
    p.add_argument("--multiplo", type=float, default=2.5)
    p.add_argument("--consecutivos", type=int, default=6)
    p.add_argument("--pausa", type=int, default=3)
    p.add_argument("--horizonte-util", type=int, default=6)
    args = p.parse_args()

    print("Leyendo las predicciones y su umbral...")
    d = preparar(args.carpeta, args.horizonte_util)
    print(f"  {len(d):,} puntos | {d.bloque.nunique()} bloques | "
          f"{d.variable.nunique()} variables")
    print(f"\nRegla: {args.multiplo} sigma sostenido {args.consecutivos} "
          f"puntos ({args.consecutivos * 10} min), pausa de "
          f"{args.pausa * 10} min\n")

    d = aplicar_regla(d, args.multiplo, args.consecutivos, args.pausa)
    eventos = extraer_eventos(d)

    salida = d[["bloque", "variable", "ts", "real", "pred_corregida",
                "umbral", "desvio", "alerta"]].copy()
    for col in ("real", "pred_corregida", "umbral", "desvio"):
        salida[col] = salida[col].round(2)
    ruta_serie = os.path.join(args.carpeta, "serie_vigilancia.csv.gz")
    salida.to_csv(ruta_serie, index=False, compression="gzip")
    mb = os.path.getsize(ruta_serie) / 1024 / 1024
    print(f"Serie guardada en {ruta_serie} ({len(salida):,} filas, "
          f"{mb:.1f} MB)")

    ruta_eventos = os.path.join(args.carpeta, "eventos.csv")
    eventos.to_csv(ruta_eventos, index=False)
    print(f"Eventos guardados en {ruta_eventos} ({len(eventos):,} alertas)")

    if eventos.empty:
        print("\nNingun evento con esta regla.")
        return

    print("\nAlertas por variable")
    print(eventos.groupby("variable").agg(
        alertas=("bloque", "size"),
        duracion_media_min=("duracion_min", "mean"),
        alta=("severidad", lambda x: (x == "alta").sum()),
    ).round(0).to_string())

    print("\nDias con mas bloques en alerta al tiempo")
    print("(son los candidatos a preguntarle a los lideres)\n")
    dias = (eventos.groupby(["variable", "fecha"])
            .agg(bloques=("bloque", "nunique"),
                 alertas=("bloque", "size"),
                 minutos=("duracion_min", "sum"))
            .reset_index()
            .sort_values(["bloques", "minutos"], ascending=False))
    print(dias.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
