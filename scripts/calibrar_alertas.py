"""Decide la regla de alerta midiendo cuantas avisaria sobre datos limpios.

Una desviacion suelta no significa nada: el umbral de 2 sigma se supera en un
8 % de los puntos aunque no pase nada. Por eso una alerta exige varios puntos
seguidos por encima del umbral. Este script prueba combinaciones de umbral y
de puntos consecutivos, y para cada una cuenta cuantas alertas habria en
agosto, que es un mes sin anomalias confirmadas.

Simula la operacion real: el pronostico se regenera cada hora, asi que de
cada prediccion solo se usan los primeros pasos, hasta que la siguiente la
reemplaza. Asi no se cuenta varias veces el mismo instante.

Tambien compara el modelo contra la persistencia, que es repetir el ultimo
valor medido. Si la persistencia iguala al modelo a corta distancia, el
detector no necesita el modelo y conviene saberlo antes de montar nada.

Lee lo que produjo scripts/historial_residuales.py. Se corre desde la raiz:

    python -m scripts.calibrar_alertas
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src import config  # noqa: E402
from scripts.historial_residuales import FRANJAS, franja_de  # noqa: E402

CARPETA = os.path.join("resultados", "anomalias")
MULTIPLOS = [1.5, 2.0, 2.5, 3.0]
CONSECUTIVOS = [1, 2, 3, 6, 12]
PREFIJO = "SmartMeter_SM_"


def leer_residuales(ruta, hasta_paso, paso_entre_origenes=6):
    """Lee solo los primeros pasos de cada prediccion, por bloques de filas.

    El archivo completo son millones de filas. Filtrando al leer, lo que
    queda en memoria es una fraccion pequena.

    Se conservan unicamente los origenes separados entre si por el mismo
    numero de pasos que se van a usar de cada prediccion. Asi cada instante
    aparece una sola vez: si se mezclaran predicciones solapadas, un mismo
    minuto estaria repetido decenas de veces y el conteo de rachas no
    significaria nada.
    """
    tipos = {"bloque": "category", "variable": "category",
             "paso": "int16", "real": "float32", "pred": "float32",
             "ingenuo": "float32"}
    partes = []
    for trozo in pd.read_csv(ruta, dtype=tipos, parse_dates=["origen", "ts"],
                             chunksize=500_000):
        partes.append(trozo[trozo.paso <= hasta_paso])
    d = pd.concat(partes, ignore_index=True)

    cada = max(1, hasta_paso // paso_entre_origenes)
    if cada > 1:
        validos = sorted(d.origen.unique())[::cada]
        d = d[d.origen.isin(validos)]
    return d.sort_values(["bloque", "variable", "ts"]).reset_index(drop=True)


def agregar_persistencia(d, ruta_csv):
    """Agrega el ultimo valor medido antes de predecir.

    Es la referencia mas exigente a corta distancia: a diez minutos, repetir
    el valor actual suele ser dificil de superar.
    """
    g = pd.read_csv(ruta_csv, parse_dates=["timestamp"])
    g["bloque"] = g[config.COL_EDIFICIO].str.replace(PREFIJO, "", regex=False)
    largo = g.melt(id_vars=["bloque", "timestamp"],
                   value_vars=[v for v in d.variable.unique() if v in g.columns],
                   var_name="variable", value_name="persistencia")
    largo = largo.rename(columns={"timestamp": "origen"})
    return d.merge(largo, on=["bloque", "origen", "variable"], how="left")


def rachas(bandera, ts):
    """Largo de la racha de valores True a la que pertenece cada punto.

    Una racha se corta cuando la bandera cambia o cuando hay un salto en el
    tiempo, para que un vacio de datos no una dos tramos distintos.
    """
    salto = ts.diff() != pd.Timedelta(minutes=10)
    grupo = (bandera.ne(bandera.shift()) | salto).cumsum()
    largo = bandera.groupby(grupo).transform("sum")
    return largo.where(bandera, 0), grupo


def cerrar_huecos(bandera, ts, pausa):
    """Une dos tramos en alerta separados por una pausa corta.

    Sin esto, una desviacion que dura toda la tarde pero baja del umbral un
    par de veces se reporta como cinco o seis alertas distintas. Para quien
    las recibe es un solo evento.
    """
    if pausa <= 0:
        return bandera
    largo, _ = rachas(~bandera, ts)
    corta = (~bandera) & (largo <= pausa)
    # Una pausa solo se cierra si tiene alerta a ambos lados
    antes = bandera.shift(fill_value=False)
    despues = bandera.shift(-1, fill_value=False)
    cerrada = corta & (antes | despues)
    for _ in range(pausa):
        cerrada = cerrada & (bandera.shift(fill_value=False) |
                             cerrada.shift(fill_value=False) |
                             bandera.shift(-1, fill_value=False) |
                             cerrada.shift(-1, fill_value=False))
    return bandera | cerrada


def contar_alertas(d, multiplo, minimo, col_error="abs_residual", pausa=0):
    """Cuantas alertas se dispararian con esa combinacion.

    Una alerta es una racha de al menos `minimo` puntos seguidos por encima
    del umbral. La racha completa cuenta como un solo aviso, no como uno por
    punto: al operador se le avisa una vez por evento.
    """
    eventos, puntos = 0, 0
    for _, g in d.groupby(["bloque", "variable"], observed=True):
        bandera = g[col_error] > (multiplo * g["sigma"])
        bandera = cerrar_huecos(bandera, g["ts"], pausa)
        largo, grupo = rachas(bandera, g["ts"])
        buenas = largo >= minimo
        eventos += int(grupo[buenas].nunique())
        puntos += int(buenas.sum())
    return eventos, puntos


def main():
    p = argparse.ArgumentParser(
        description="Calibra la regla de alerta sobre datos limpios")
    p.add_argument("--carpeta", default=CARPETA)
    p.add_argument("--csv", default="datos/datos_preprocesados_10min.csv")
    p.add_argument("--horizonte-util", type=int, default=6,
                   help="pasos que se usan de cada prediccion antes de que la "
                        "siguiente la reemplace (6 = una hora)")
    p.add_argument("--variable", default="activepower")
    p.add_argument("--pausa", type=int, default=3,
                   help="puntos por debajo del umbral que no cortan una "
                        "alerta en curso (3 = media hora)")
    args = p.parse_args()

    ruta_det = os.path.join(args.carpeta, "residuales.csv.gz")
    ruta_perfil = os.path.join(args.carpeta, "perfil_error.csv")
    for r in (ruta_det, ruta_perfil):
        if not os.path.exists(r):
            raise SystemExit(f"Falta {r}. Corre antes "
                             f"scripts/historial_residuales.py")

    # Decimales y unidad con que se muestra cada variable
    formato = {"activepower": (0, "W"), "totalpowerfactor": (4, ""),
               "voltaje_promedio": (2, "V")}
    dec, unidad = formato.get(args.variable, (2, ""))

    print("Leyendo los residuales...")
    d = leer_residuales(ruta_det, args.horizonte_util)
    perfil = pd.read_csv(ruta_perfil)[
        ["bloque", "variable", "paso", "franja", "sesgo", "sigma"]]
    d["franja"] = franja_de(d["ts"]).astype(str)
    d = d.merge(perfil, on=["bloque", "variable", "paso", "franja"],
                how="left")
    # La desviacion se mide desde el sesgo del modelo, no desde cero: si un
    # bloque siempre se predice 4.000 W por debajo, eso es su normalidad.
    d["abs_residual"] = (d["pred"] - d["real"] - d["sesgo"]).abs()
    d["abs_ingenuo"] = (d["ingenuo"] - d["real"]).abs()

    dias = (d.ts.max() - d.ts.min()).total_seconds() / 86400
    print(f"  {len(d):,} puntos | {d.bloque.nunique()} bloques | "
          f"{dias:.0f} dias cubiertos")
    print(f"  se usan los primeros {args.horizonte_util} pasos de cada "
          f"prediccion ({args.horizonte_util * 10} minutos)")
    repetidos = d.duplicated(["bloque", "variable", "ts"]).sum()
    if repetidos:
        raise SystemExit(
            f"Hay {repetidos:,} instantes repetidos: las predicciones se "
            "solapan y el conteo de rachas no seria valido.")
    print()

    # ---------------------------------------------------------------- 1
    print("=" * 70)
    print("1. EL MODELO CONTRA LA PERSISTENCIA A CORTA DISTANCIA")
    print("=" * 70)
    d = agregar_persistencia(d, args.csv)
    d["abs_persistencia"] = (d["persistencia"] - d["real"]).abs()
    comp = d[d.variable == args.variable].groupby("paso", observed=True).agg(
        modelo=("abs_residual", "mean"),
        persistencia=("abs_persistencia", "mean"),
        semana_anterior=("abs_ingenuo", "mean"))
    comp.insert(0, "minutos", comp.index * 10)
    comp["gana"] = np.where(comp.modelo < comp.persistencia,
                            "modelo", "persistencia")
    etiqueta = f" en {unidad}" if unidad else ""
    print(f"\nError medio en {args.variable}{etiqueta}\n")
    print(comp.round(dec).to_string(index=False))

    mejor = (comp.modelo < comp.persistencia).mean()
    if mejor < 0.5:
        print("\nAVISO: la persistencia iguala o supera al modelo en la "
              "mayoria de los pasos.\nPara el detector conviene usar la "
              "persistencia, que no necesita modelo.")
    else:
        print("\nEl modelo supera a la persistencia. Usarlo en el detector "
              "esta justificado.")

    # ---------------------------------------------------------------- 2
    print("\n" + "=" * 70)
    print("2. CUANTAS ALERTAS DARIA CADA REGLA EN UN MES SIN ANOMALIAS")
    print("=" * 70)
    sub = d[d.variable == args.variable].copy()
    n_bloques = sub.bloque.nunique()

    filas = []
    for m in MULTIPLOS:
        for c in CONSECUTIVOS:
            eventos, puntos = contar_alertas(sub, m, c,
                                             pausa=args.pausa)
            filas.append({
                "umbral_sigma": m, "puntos_seguidos": c,
                "minutos_seguidos": c * 10,
                "alertas_mes": eventos,
                "alertas_bloque_dia": eventos / n_bloques / dias,
                "pct_tiempo_en_alerta": 100 * puntos / len(sub),
            })
    tabla = pd.DataFrame(filas)
    print(f"\nVariable {args.variable}, {n_bloques} bloques, "
          f"{dias:.0f} dias\n")
    print(tabla.round(2).to_string(index=False))

    ruta_regla = os.path.join(args.carpeta, "regla_alerta.csv")
    tabla.round(4).to_csv(ruta_regla, index=False)
    print(f"\nGuardado en {ruta_regla}")

    # ---------------------------------------------------------------- 3
    print("\n" + "=" * 70)
    print("3. REGLAS CON UNA CARGA DE AVISOS RAZONABLE")
    print("=" * 70)
    print("\nUna alerta por bloque cada varios dias es manejable. Varias al "
          "dia, no.\n")
    razonables = tabla[(tabla.alertas_bloque_dia >= 0.03) &
                       (tabla.alertas_bloque_dia <= 0.5)]
    if razonables.empty:
        print("Ninguna combinacion cae en ese rango. Revisar el rango de "
              "multiplos o de puntos consecutivos.")
    else:
        print(razonables.round(2).to_string(index=False))
        # Se exige al menos media hora: un punto suelto es ruido del modelo,
        # como mostro la frecuencia con que se cruza el umbral
        con_permanencia = razonables[razonables.puntos_seguidos >= 3]
        base = con_permanencia if not con_permanencia.empty else razonables
        elegida = base.sort_values(
            ["puntos_seguidos", "alertas_bloque_dia"]).iloc[-1]
        print(f"\nLa mas sensible entre las que exigen permanencia: umbral "
              f"de {elegida.umbral_sigma} sigma sostenido "
              f"{int(elegida.puntos_seguidos)} puntos "
              f"({int(elegida.minutos_seguidos)} minutos), que daria "
              f"{elegida.alertas_bloque_dia:.2f} alertas por bloque y dia.")

        # Reparto por bloque de esa regla
        print("\nComo se repartirian esas alertas entre bloques")
        reparto = []
        for b, g in sub.groupby("bloque", observed=True):
            ev, _ = contar_alertas(g.assign(bloque=b),
                                   elegida.umbral_sigma,
                                   int(elegida.puntos_seguidos),
                                   pausa=args.pausa)
            reparto.append({"bloque": b, "alertas_mes": ev,
                            "valor_medio": g.real.mean()})
        r = pd.DataFrame(reparto).sort_values("alertas_mes", ascending=False)
        print(r.round(dec).to_string(index=False))
        print("\nUn bloque que concentre casi todas las alertas no esta "
              "fallando: su modelo es malo. Ese caso se trata aparte.")


    # ---------------------------------------------------------------- 4
    print("\n" + "=" * 70)
    print("4. EL ERROR SEGUN LA HORA DEL DIA")
    print("=" * 70)
    print("\nSi el error es mucho mayor a unas horas que a otras, un umbral "
          "unico\npara todo el dia alerta de mas en las horas movidas y se "
          "queda sordo\nen las quietas.\n")

    sub = sub.copy()
    sub["hora"] = sub.ts.dt.hour
    por_hora = sub.groupby("hora").agg(
        error_medio=("abs_residual", "mean"),
        sigma_hora=("abs_residual", "std"),
        pct_sobre_umbral=("abs_residual",
                          lambda x: 0.0),
    )
    # El porcentaje se calcula contra el umbral vigente, que no es por hora
    sub["supera"] = sub.abs_residual > (2.5 * sub.sigma)
    por_hora["pct_sobre_umbral"] = sub.groupby("hora")["supera"].mean() * 100
    por_hora["valor_medio"] = sub.groupby("hora")["real"].mean()
    print(por_hora.round(dec).to_string())

    sub["franja"] = pd.Categorical(sub["franja"],
                                   categories=[f[2] for f in FRANJAS],
                                   ordered=True)
    por_franja = sub.groupby("franja", observed=True).agg(
        n=("abs_residual", "size"),
        error_medio=("abs_residual", "mean"),
        sigma=("abs_residual", "std"),
        pct_sobre_umbral=("supera", "mean"))
    por_franja["pct_sobre_umbral"] *= 100
    print("\nAgrupado en cuatro franjas\n")
    print(por_franja.round(dec).to_string())

    razon = por_franja.sigma.max() / por_franja.sigma.min()
    print(f"\nLa franja mas ruidosa tiene un error {razon:.1f} veces mas "
          f"disperso que la mas tranquila. Eso es lo que justifica calcular "
          f"el\numbral por franja, cosa que el perfil de error ya hace.")

    # Lo que importa ahora no es la dispersion cruda sino si el umbral quedo
    # parejo: el mismo porcentaje de tiempo por encima en todas las franjas
    alto = por_franja.pct_sobre_umbral.max()
    bajo = por_franja.pct_sobre_umbral.min()
    print(f"\nCon el umbral por franja ya aplicado, el tiempo por encima va "
          f"del {bajo:.1f} % al {alto:.1f} %.")
    if alto - bajo <= 2:
        print("Estan equilibradas. Las cuatro franjas son suficientes.")
    else:
        print(f"Sigue desequilibrado: '{por_franja.pct_sobre_umbral.idxmax()}'"
              f" alerta mucho mas que el resto.\nConviene partir esa franja "
              f"en dos o usar el percentil empirico en vez de sigma.")


if __name__ == "__main__":
    main()
