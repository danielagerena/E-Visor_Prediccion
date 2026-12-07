"""Dibuja un dia completo: lo medido, lo predicho y donde saltaria la alerta.

Produce dos figuras:

  alerta_<bloque>_<fecha>.png   Un bloque, 24 horas. Arriba la curva real
                                contra la predicha con su banda de tolerancia
                                y las franjas de alerta. Abajo la desviacion
                                frente al umbral.

  alertas_campus_<fecha>.png    Los 16 bloques a la vez, para ver si una
                                desviacion es de un edificio o de todo el
                                campus.

Lee lo que produjeron historial_residuales.py y calibrar_alertas.py. Se corre
desde la raiz del repositorio:

    python -m scripts.figura_alertas
    python -m scripts.figura_alertas --bloque B10_ARQ --fecha 2026-08-14
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from scripts.calibrar_alertas import (cerrar_huecos, leer_residuales,  # noqa: E402
                                      rachas)
from scripts.historial_residuales import franja_de  # noqa: E402

CARPETA = os.path.join("resultados", "anomalias")

# Paleta validada con el script del sistema de diseno. El naranja se descarto
# porque junto al rojo de alerta no se distingue con vision normal.
AZUL = "#2a78d6"        # lo medido
VERDE = "#1baf7a"       # lo predicho
ROJO = "#d03b3b"        # alerta
GRIS = "#52514e"        # texto secundario
GRIS_CLARO = "#d8d7d4"  # rejilla y fondo sin alerta

UNIDADES = {"activepower": "W", "totalpowerfactor": "", "voltaje_promedio": "V"}


def marcar_alertas(d, multiplo, minimo, pausa=3):
    """Agrega la columna 'alerta' a cada fila.

    Una fila esta en alerta si pertenece a una racha de al menos `minimo`
    puntos seguidos por encima del umbral.
    """
    partes = []
    for _, g in d.groupby(["bloque", "variable"], observed=True):
        g = g.sort_values("ts").copy()
        bandera = g["abs_residual"] > (multiplo * g["sigma"])
        bandera = cerrar_huecos(bandera, g["ts"], pausa)
        largo, _ = rachas(bandera, g["ts"])
        g["alerta"] = largo >= minimo
        partes.append(g)
    return pd.concat(partes, ignore_index=True)


def tramos(ts, bandera):
    """Devuelve los pares (inicio, fin) de cada tramo continuo en alerta."""
    salida, inicio = [], None
    for t, b in zip(ts, bandera):
        if b and inicio is None:
            inicio = t
        elif not b and inicio is not None:
            salida.append((inicio, t))
            inicio = None
    if inicio is not None:
        salida.append((inicio, ts.iloc[-1]))
    return salida


def figura_bloque(g, bloque, fecha, variable, multiplo, minimo, ruta):
    """Un dia de un bloque: medido, predicho, banda de tolerancia y alertas."""
    unidad = UNIDADES.get(variable, "")
    # Se reindexa sobre el dia completo para que los tramos sin prediccion
    # queden como vacio y la linea se corte, en vez de unirlos con una recta
    # que nadie midio
    rejilla = pd.date_range(f"{fecha} 00:00", f"{fecha} 23:50", freq="10min")
    g = g.sort_values("ts").set_index("ts").reindex(rejilla)
    g["alerta"] = g["alerta"].fillna(False).astype(bool)
    g = g.rename_axis("ts").reset_index()
    t = g.ts
    umbral = multiplo * g.sigma

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.5), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})

    # --- arriba: lo medido contra lo predicho -----------------------------
    ax1.fill_between(t, g.pred_corregida - umbral,
                     g.pred_corregida + umbral, color=VERDE,
                     alpha=0.13, linewidth=0,
                     label=f"Tolerancia ({multiplo} sigma)")
    ax1.plot(t, g.pred_corregida, color=VERDE, lw=2,
             label="Predicho (corregido)")
    ax1.plot(t, g.real, color=AZUL, lw=2, label="Medido")

    for a, b in tramos(t, g.alerta):
        ax1.axvspan(a, b, color=ROJO, alpha=0.16, linewidth=0, zorder=0)
        ax2.axvspan(a, b, color=ROJO, alpha=0.16, linewidth=0, zorder=0)

    # Etiqueta directa al final de cada curva: la banda verde queda por
    # debajo del contraste minimo y necesita texto que la identifique
    for serie, color, nombre in ((g.real, AZUL, "Medido"),
                                 (g.pred_corregida, VERDE, "Predicho")):
        v = serie.dropna()
        if len(v):
            ax1.annotate(nombre, (t.iloc[v.index[-1]], v.iloc[-1]),
                         xytext=(6, 0), textcoords="offset points",
                         color=color, fontsize=9, va="center")

    ax1.set_ylabel(f"{variable}" + (f" ({unidad})" if unidad else ""),
                   fontsize=9, color=GRIS)
    ax1.set_title(f"{bloque} · {fecha}", fontsize=12, loc="left")
    ax1.legend(loc="upper left", fontsize=8, frameon=False, ncol=3)

    # --- abajo: la desviacion contra el umbral ----------------------------
    ax2.plot(t, g.abs_residual, color=GRIS, lw=1.2, label="Desviación")
    ax2.plot(t, umbral, color=ROJO, lw=1.5, ls="--",
             label=f"Umbral ({multiplo} sigma)")
    sobre = g[g.abs_residual > umbral]
    ax2.scatter(sobre.ts, sobre.abs_residual, s=14, color=ROJO, zorder=3,
                label="Por encima")
    ax2.set_ylabel("Desviación" + (f" ({unidad})" if unidad else ""),
                   fontsize=9, color=GRIS)
    ax2.legend(loc="upper left", fontsize=8, frameon=False, ncol=3)

    n_alertas = len(tramos(t, g.alerta))
    pie = (f"Una alerta exige {minimo} puntos seguidos por encima del umbral "
           f"({minimo * 10} minutos). Este día habría dado {n_alertas} "
           f"alerta{'s' if n_alertas != 1 else ''}.\n"
           "La curva predicha va corregida por el sesgo del modelo en ese "
           "bloque y franja horaria, que es lo que el detector compara.")
    fig.text(0.01, -0.01, pie, fontsize=8, color=GRIS)

    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRIS_CLARO, lw=0.6)
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        ax.tick_params(labelsize=8, colors=GRIS)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax2.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax2.set_xlabel("Hora del día", fontsize=9, color=GRIS)

    fig.savefig(ruta, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return n_alertas


def figura_campus(d, fecha, variable, multiplo, minimo, ruta):
    """Los 16 bloques en una sola franja temporal."""
    bloques = sorted(d.bloque.unique())
    rejilla = pd.date_range(f"{fecha} 00:00", f"{fecha} 23:50", freq="10min")

    m = np.full((len(bloques), len(rejilla)), np.nan)
    for i, b in enumerate(bloques):
        g = d[d.bloque == b].set_index("ts").reindex(rejilla)
        m[i] = np.where(g.alerta.isna(), np.nan,
                        np.where(g.alerta.fillna(False), 1.0, 0.0))

    cmap = matplotlib.colors.ListedColormap([GRIS_CLARO, ROJO])
    cmap.set_bad("white")

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=1,
              interpolation="nearest",
              extent=[0, len(rejilla), len(bloques) - 0.5, -0.5])
    # Separacion blanca entre filas para que cada bloque se lea aparte
    for i in range(len(bloques) - 1):
        ax.axhline(i + 0.5, color="white", lw=2)
    ax.set_yticks(range(len(bloques)), bloques, fontsize=8)
    pos = range(0, len(rejilla), 12)
    ax.set_xticks(list(pos), [rejilla[i].strftime("%H:%M") for i in pos],
                  fontsize=8, rotation=0)
    ax.set_title(f"Alertas de {variable} · {fecha}", fontsize=12, loc="left")
    ax.tick_params(colors=GRIS)
    for lado in ("top", "right", "left", "bottom"):
        ax.spines[lado].set_visible(False)

    manijas = [plt.Rectangle((0, 0), 1, 1, color=ROJO),
               plt.Rectangle((0, 0), 1, 1, color=GRIS_CLARO),
               plt.Rectangle((0, 0), 1, 1, color="white", ec=GRIS_CLARO)]
    ax.legend(manijas, ["En alerta", "Normal", "Sin predicción"],
              loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3,
              fontsize=8, frameon=False)

    fig.savefig(ruta, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Dibuja las alertas de un dia")
    p.add_argument("--carpeta", default=CARPETA)
    p.add_argument("--variable", default="activepower")
    p.add_argument("--bloque", default=None)
    p.add_argument("--fecha", default=None, help="AAAA-MM-DD")
    p.add_argument("--multiplo", type=float, default=2.5)
    p.add_argument("--consecutivos", type=int, default=6)
    p.add_argument("--horizonte-util", type=int, default=6)
    p.add_argument("--pausa", type=int, default=3)
    args = p.parse_args()

    ruta_det = os.path.join(args.carpeta, "residuales.csv.gz")
    ruta_perfil = os.path.join(args.carpeta, "perfil_error.csv")
    for r in (ruta_det, ruta_perfil):
        if not os.path.exists(r):
            raise SystemExit(f"Falta {r}. Corre antes "
                             f"scripts/historial_residuales.py")

    print("Leyendo los residuales...")
    d = leer_residuales(ruta_det, args.horizonte_util)
    d = d[d.variable == args.variable]
    perfil = pd.read_csv(ruta_perfil)[
        ["bloque", "variable", "paso", "franja", "sesgo", "sigma"]]
    d["franja"] = franja_de(d["ts"]).astype(str)
    d = d.merge(perfil, on=["bloque", "variable", "paso", "franja"],
                how="left")
    # Lo que el detector compara es la prediccion ya corregida por el sesgo
    # del modelo en ese bloque, variable, distancia y franja horaria
    d["pred_corregida"] = d["pred"] - d["sesgo"]
    d["abs_residual"] = (d["pred_corregida"] - d["real"]).abs()
    d = marcar_alertas(d, args.multiplo, args.consecutivos, args.pausa)
    d["fecha"] = d.ts.dt.date.astype(str)

    if args.fecha is None:
        conteo = d.groupby("fecha").alerta.sum()
        args.fecha = conteo.idxmax()
        print(f"  dia elegido: {args.fecha}, el de mas alertas del mes")
    dia = d[d.fecha == args.fecha]
    if dia.empty:
        raise SystemExit(f"No hay datos para {args.fecha}")

    if args.bloque is None:
        args.bloque = dia.groupby("bloque", observed=True).alerta.sum().idxmax()
        print(f"  bloque elegido: {args.bloque}, el de mas alertas ese dia")

    g = dia[dia.bloque == args.bloque]
    if g.empty:
        raise SystemExit(f"No hay datos de {args.bloque} el {args.fecha}")

    r1 = os.path.join(args.carpeta,
                      f"alerta_{args.bloque}_{args.fecha}.png")
    n = figura_bloque(g, args.bloque, args.fecha, args.variable,
                      args.multiplo, args.consecutivos, r1)
    print(f"\n{r1}  ({n} alertas ese dia en ese bloque)")

    r2 = os.path.join(args.carpeta, f"alertas_campus_{args.fecha}.png")
    figura_campus(dia, args.fecha, args.variable, args.multiplo,
                  args.consecutivos, r2)
    print(f"{r2}")

    resumen = (dia.groupby("bloque", observed=True)
               .agg(minutos_en_alerta=("alerta", lambda x: int(x.sum()) * 10))
               .sort_values("minutos_en_alerta", ascending=False))
    print(f"\nMinutos en alerta ese dia, por bloque")
    print(resumen[resumen.minutos_en_alerta > 0].to_string())


if __name__ == "__main__":
    main()
