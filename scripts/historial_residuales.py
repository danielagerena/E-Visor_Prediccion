"""Arma el historial de aciertos y errores del modelo sobre el mes de prueba.

Es el insumo de la deteccion de anomalias. Para cada instante de agosto
compara lo que el modelo predijo contra lo que realmente ocurrio, y guarda las
dos cosas juntas.

Usa el modelo del EXPERIMENTO (modelo_global), que no vio agosto. Con el de
produccion los errores saldrian artificialmente pequenos, porque ese mes lo
tiene memorizado, y el umbral de alerta quedaria demasiado estrecho.

Genera un origen de prediccion cada hora, no cada dia. Con uno por dia
quedarian unas 30 comparaciones por cada paso del horizonte, que es poco para
decir cuanto es normal equivocarse a esa distancia. Con uno por hora quedan
unas 740.

Escribe dos archivos:

  residuales.csv.gz  El detalle punto a punto: predicho, real y regla trivial
  perfil_error.csv   Resumen por bloque, variable y distancia de pronostico,
                     con los cuantiles del error. Es la tabla con la que se
                     calibra el umbral de alerta.

Se corre desde la raiz del repositorio:

    python -m scripts.historial_residuales
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src import evisor_lstm as E  # noqa: E402

PRUEBA = ("2026-08-01", "2026-09-01")
PASO_ORIGENES = 6          # 6 pasos de 10 minutos = un origen por hora
CARPETA = os.path.join("resultados", "anomalias")

# Decimales con los que se guarda cada variable. Mas que esto es ruido del
# instrumento y solo infla el archivo.
DECIMALES = {"activepower": 1, "totalpowerfactor": 4, "voltaje_promedio": 2}
CUANTILES = [0.50, 0.75, 0.90, 0.95, 0.99]

# El error del modelo no es parejo a lo largo del dia: en las horas de
# transicion se equivoca mucho mas que de madrugada. Por eso el umbral se
# calcula por franja horaria y no uno solo para las 24 horas.
FRANJAS = [(0, 6, "madrugada"), (6, 12, "manana"),
           (12, 18, "jornada"), (18, 24, "noche")]


def franja_de(marcas):
    """Franja horaria de cada instante, segun la hora que se predice."""
    cortes = [f[0] for f in FRANJAS] + [24]
    nombres = [f[2] for f in FRANJAS]
    return pd.cut(pd.DatetimeIndex(marcas).hour, bins=cortes, labels=nombres,
                  right=False, ordered=True)


def predecir_bloque(modelo, tabla, lim, bloque, indice_bloque, rango, paso):
    """Devuelve el detalle punto a punto de un bloque.

    Para cada origen valido arma las tres entradas del modelo, predice las 24
    horas siguientes y las pone al lado de lo que realmente paso.
    """
    mn, rango_esc = lim
    pos = E.origenes_validos(tabla, rango[0], rango[1], paso)
    if len(pos) == 0:
        return pd.DataFrame()

    pasado, semana, ctx, real, orig = E.ventanas(tabla, pos)
    if len(real) == 0:
        return pd.DataFrame()

    if indice_bloque is not None:
        ident = np.zeros((len(ctx), len(indice_bloque)), "float32")
        ident[:, indice_bloque[bloque]] = 1.0
        ctx = np.hstack([ctx, ident])

    pred = modelo.predict({"pasado": E.escalar(pasado, mn, rango_esc),
                           "semana": E.escalar(semana, mn, rango_esc),
                           "contexto": ctx}, verbose=0)
    pred = E.desescalar(pred, mn, rango_esc)

    n, h, _ = real.shape
    pasos = np.tile(np.arange(1, h + 1), n)
    origenes = np.repeat(tabla.index[orig], h)
    marcas = origenes + pd.to_timedelta(pasos * 10, unit="m")

    partes = []
    for j, var in enumerate(E.VARIABLES):
        d = pd.DataFrame({
            "bloque": bloque, "variable": var,
            "origen": origenes, "paso": pasos, "ts": marcas,
            "real": real[:, :, j].ravel(),
            "pred": pred[:, :, j].ravel(),
            "ingenuo": semana[:, :, j].ravel(),
        })
        dec = DECIMALES[var]
        d[["real", "pred", "ingenuo"]] = d[["real", "pred", "ingenuo"]].round(dec)
        partes.append(d)
    return pd.concat(partes, ignore_index=True)


def perfil_error(detalle):
    """Cuanto se equivoca el modelo normalmente, por bloque, variable y paso.

    Es la tabla que define el umbral. Un error solo es sospechoso cuando
    supera lo que el modelo suele equivocarse a esa misma distancia, en ese
    bloque y en esa variable.

    El umbral principal sigue el criterio de Oviedo et al. (2025): dos veces
    la desviacion estandar del error de prediccion de esa serie. Se usa 2
    sigma y no 3 porque interesa detectar desviaciones pequenas antes de que
    se conviertan en fallas, aun a costa de alguna falsa alarma. Se guardan
    tambien los cuantiles para poder comparar los dos criterios con datos.
    """
    d = detalle.copy()
    d["residual"] = d["pred"] - d["real"]
    d["abs_residual"] = d["residual"].abs()
    d["abs_ingenuo"] = (d["ingenuo"] - d["real"]).abs()
    d["franja"] = franja_de(d["ts"])

    claves = ["bloque", "variable", "paso", "franja"]
    g = d.groupby(claves, observed=True)
    resumen = g.agg(
        n=("real", "size"),
        real_medio=("real", "mean"),
        error_medio=("abs_residual", "mean"),
        error_medio_ingenuo=("abs_ingenuo", "mean"),
        sesgo=("residual", "mean"),
        sigma=("residual", "std"),
    )
    resumen["umbral_2sigma"] = 2 * resumen["sigma"]
    for q in CUANTILES:
        resumen[f"p{int(q * 100)}"] = g["abs_residual"].quantile(q)

    # El umbral se mide desde el sesgo, no desde cero. Si el modelo se queda
    # corto 4.000 W de forma sistematica en un bloque, eso es su
    # comportamiento normal y no una anomalia; lo anomalo es apartarse de ahi.
    ref = resumen[["sesgo", "sigma"]].rename(
        columns={"sesgo": "sesgo_g", "sigma": "sigma_g"})
    d = d.join(ref, on=claves)
    desvio = (d["residual"] - d["sesgo_g"]).abs()
    resumen["pct_sobre_umbral"] = (
        (desvio > 2 * d["sigma_g"])
        .groupby([d.bloque, d.variable, d.paso, d.franja],
                 observed=True).mean() * 100)
    return resumen.reset_index()


def calidad_modelo(detalle):
    """Metricas de calidad por bloque y variable, en el formato del articulo.

    Oviedo et al. (2025) evaluan con MAE, MAPE y R2, y ponen como criterio de
    exito R2 mayor que 0,8. Se agregan aqui para poder comparar, con una
    advertencia: alli los modelos reconstruyen el valor presente y aqui se
    pronostica hasta 24 horas adelante, que es un problema mucho mas dificil.
    Por eso se reporta tambien la calidad a un paso de distancia, que si es
    comparable.
    """
    filas = []
    for (b, var), g in detalle.groupby(["bloque", "variable"], observed=True):
        for etiqueta, d in (("24 horas", g), ("10 minutos", g[g.paso == 1])):
            if d.empty:
                continue
            real, pred = d.real.to_numpy(), d.pred.to_numpy()
            resid = pred - real
            ss_res = float((resid ** 2).sum())
            ss_tot = float(((real - real.mean()) ** 2).sum())
            nz = real != 0
            filas.append({
                "bloque": b, "variable": var, "horizonte": etiqueta,
                "n": len(d),
                "mae": float(np.abs(resid).mean()),
                "mape": float(np.abs(resid[nz] / real[nz]).mean() * 100),
                "wape": float(np.abs(resid).sum() / np.abs(real).sum() * 100),
                "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            })
    return pd.DataFrame(filas)


def main():
    p = argparse.ArgumentParser(
        description="Historial de aciertos y errores para detectar anomalias")
    p.add_argument("--artefactos", default="modelos/v4")
    p.add_argument("--nombre", default="modelo_global")
    p.add_argument("--csv", default="datos/datos_preprocesados_10min.csv")
    p.add_argument("--desde", default=PRUEBA[0])
    p.add_argument("--hasta", default=PRUEBA[1])
    p.add_argument("--paso", type=int, default=PASO_ORIGENES,
                   help="separacion entre origenes, en pasos de 10 minutos")
    p.add_argument("--carpeta", default=CARPETA)
    p.add_argument("--sin-detalle", action="store_true",
                   help="escribe solo el perfil de error, no el punto a punto")
    args = p.parse_args()
    warnings.filterwarnings("ignore")

    modelo, lims, ficha = E.cargar_artefactos(args.artefactos, args.nombre)
    if "produccion" in str(ficha.get("version", "")):
        print("AVISO: este es el modelo de produccion, que ya vio agosto. "
              "Los errores que salgan no sirven para calibrar. Usa "
              "modelo_global.")
    E.LARGO_ENTRADA = ficha.get("largo_entrada", E.LARGO_ENTRADA)
    E.HORIZONTE = ficha.get("horizonte", E.HORIZONTE)
    print(f"Modelo {args.nombre} | version {ficha.get('version')} | "
          f"entrada {E.LARGO_ENTRADA} pasos | horizonte {E.HORIZONTE}")

    df = E.cargar_datos(args.csv)
    bloques = [b for b in sorted(df.bloque.unique()) if b in lims]
    print(f"Datos: {len(df):,} filas | {len(bloques)} bloques")
    print(f"Rango evaluado: {args.desde} a {args.hasta} | "
          f"un origen cada {args.paso * 10} minutos\n")

    os.makedirs(args.carpeta, exist_ok=True)
    ruta_detalle = os.path.join(args.carpeta, "residuales.csv.gz")
    ruta_perfil = os.path.join(args.carpeta, "perfil_error.csv")
    if os.path.exists(ruta_detalle):
        os.remove(ruta_detalle)

    perfiles, calidades, total, origenes_totales = [], [], 0, 0
    for i, b in enumerate(bloques, 1):
        tabla = E.tabla_bloque(df, b)
        detalle = predecir_bloque(modelo, tabla, lims[b], b,
                                  ficha.get("indice_bloque"),
                                  (args.desde, args.hasta), args.paso)
        if detalle.empty:
            print(f"  {i:2d}/{len(bloques)} {b:<10} sin origenes validos")
            continue

        n_orig = detalle.origen.nunique()
        origenes_totales += n_orig
        total += len(detalle)
        perfiles.append(perfil_error(detalle))
        calidades.append(calidad_modelo(detalle))

        if not args.sin_detalle:
            # Se escribe bloque por bloque para no tener todo en memoria
            detalle.to_csv(ruta_detalle, mode="a", index=False,
                           header=not os.path.exists(ruta_detalle),
                           compression="gzip")
        print(f"  {i:2d}/{len(bloques)} {b:<10} {n_orig:>4} predicciones | "
              f"{len(detalle):>9,} comparaciones")

    if not perfiles:
        raise SystemExit("No se pudo evaluar ningun bloque.")

    perfil = pd.concat(perfiles, ignore_index=True)
    perfil.round(4).to_csv(ruta_perfil, index=False)

    calidad = pd.concat(calidades, ignore_index=True)
    ruta_calidad = os.path.join(args.carpeta, "calidad_modelo.csv")
    calidad.round(4).to_csv(ruta_calidad, index=False)

    print(f"\nTotal: {origenes_totales:,} predicciones | "
          f"{total:,} comparaciones")
    print(f"Perfil de error guardado en {ruta_perfil} "
          f"({len(perfil):,} filas)")
    print(f"Calidad del modelo guardada en {ruta_calidad} "
          f"({len(calidad):,} filas)")
    if not args.sin_detalle:
        mb = os.path.getsize(ruta_detalle) / 1024 / 1024
        print(f"Detalle guardado en {ruta_detalle} ({mb:.1f} MB)")

    # Muestra lo que mas va a usar la deteccion: cuanto crece el error con la
    # distancia, en la variable principal
    print("\nError medio de la potencia activa segun la distancia del "
          "pronostico")
    pot = perfil[perfil.variable == "activepower"]
    horas = [1, 3, 6, 12, 18, 24]
    filas = []
    for h in horas:
        d = pot[pot.paso == h * 6]
        if d.empty:
            continue
        filas.append({"horas": h,
                      "error_medio_W": d.error_medio.mean(),
                      "p95_W": d.p95.mean(),
                      "ingenuo_W": d.error_medio_ingenuo.mean()})
    print(pd.DataFrame(filas).round(0).to_string(index=False))

    print("\nError relativo por bloque a 24 horas de distancia")
    d24 = (pot[pot.paso == E.HORIZONTE]
           .groupby("bloque", observed=True)[["real_medio", "error_medio"]]
           .mean().reset_index())
    d24["error_relativo_pct"] = 100 * d24.error_medio / d24.real_medio
    orden = d24.sort_values("error_relativo_pct")[
        ["bloque", "real_medio", "error_medio", "error_relativo_pct"]]
    orden = orden.astype({"real_medio": float, "error_medio": float})
    if len(orden) > 8:
        orden = pd.concat([orden.head(4), orden.tail(4)])
    print(orden.round(1).to_string(index=False))
    print("\nEl error relativo es lo que decide donde la deteccion va a "
          "servir y donde no.")

    print("\nCalidad segun el criterio de Oviedo et al. (R2 > 0,8), "
          "potencia activa")
    c = calidad[calidad.variable == "activepower"]
    comp = c.pivot_table(index="bloque", columns="horizonte",
                         values="r2").round(3)
    comp["cumple_a_10min"] = np.where(comp.get("10 minutos", 0) > 0.8,
                                      "si", "no")
    print(comp.to_string())
    print("\nA 10 minutos el problema es comparable al del articulo. A 24 "
          "horas no lo es: alli se reconstruye el presente y aqui se "
          "pronostica el futuro.")

    print("\nFrecuencia con que se superaria el umbral de 2 sigma en datos "
          "sin anomalias conocidas")
    sobre = perfil.groupby("variable")["pct_sobre_umbral"].mean().round(2)
    print(sobre.to_string())
    print("Si alguna variable se aparta mucho del 5 %, su umbral hay que "
          "revisarlo.")


if __name__ == "__main__":
    main()
