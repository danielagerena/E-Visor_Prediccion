"""E-Visor - vigilancia de desviaciones.

Tercera página del tablero. Igual que las otras, NO calcula nada: lee lo que
dejó scripts/detectar_anomalias.py en resultados/anomalias/.

Está pensada para que alguien que no trabajó en el análisis pueda encontrar
rápido las fechas en que algo se salió de lo previsto, y mirarlas en detalle.

Va en app/pages/2_Vigilancia.py
"""
import os

import altair as alt
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
CARPETA = "resultados/anomalias"
RUTA_SERIE = f"{CARPETA}/serie_vigilancia.csv.gz"
RUTA_EVENTOS = f"{CARPETA}/eventos.csv"
RUTA_LOGO = "app/logo_upb.png"

# ---------------------------------------------------------------------------
# Colores, los mismos de las demás páginas
# ---------------------------------------------------------------------------
AZUL_UPB = "#12284c"
GRIS_UPB = "#6b7280"
TINTA = "#52514e"
REJILLA = "#e1e0d9"

MEDIDO = "#2a78d6"
PREDICHO = "#1baf7a"
ALERTA = "#d03b3b"

# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------
POT, FP, VOL = "activepower", "totalpowerfactor", "voltaje_promedio"

NOMBRES = {POT: "Potencia activa", FP: "Factor de potencia",
           VOL: "Voltaje promedio"}
UNIDAD = {POT: "W", FP: "", VOL: "V"}
FORMATO = {POT: ",.0f", FP: ".3f", VOL: ".1f"}

QUE_SIGNIFICA = {
    POT: "El edificio consumió distinto de lo que el modelo esperaba.",
    FP: "La calidad de la energía se apartó de lo habitual en ese edificio.",
    VOL: "Las condiciones de voltaje se salieron de lo previsto. Como todos "
         "los bloques comparten la red, suele afectar a varios a la vez.",
}

st.set_page_config(page_title="E-Visor - Vigilancia", layout="wide")


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
@st.cache_data(ttl=600)
def cargar_serie(ruta):
    if not os.path.isfile(ruta):
        return None
    d = pd.read_csv(ruta, parse_dates=["ts"])
    d["fecha"] = d.ts.dt.date.astype(str)
    d["ts_fin"] = d.ts + pd.Timedelta(minutes=10)
    return d


@st.cache_data(ttl=600)
def cargar_eventos(ruta):
    if not os.path.isfile(ruta):
        return None
    return pd.read_csv(ruta, parse_dates=["inicio", "fin"])


serie = cargar_serie(RUTA_SERIE)
eventos = cargar_eventos(RUTA_EVENTOS)

cab1, cab2 = st.columns([1, 6])
with cab1:
    if os.path.isfile(RUTA_LOGO):
        st.image(RUTA_LOGO, width=110)
with cab2:
    st.markdown(
        f"<h1 style='color:{AZUL_UPB};margin-bottom:0'>Vigilancia</h1>"
        f"<p style='color:{GRIS_UPB};margin-top:0'>Cuándo el consumo real se "
        f"apartó de lo que el modelo esperaba</p>",
        unsafe_allow_html=True)

if serie is None or eventos is None:
    st.error(
        f"No se encontró **{RUTA_SERIE}** o **{RUTA_EVENTOS}**.\n\n"
        "Los genera el detector. Corre desde la raíz del repositorio:\n\n"
        "```\npython -m scripts.historial_residuales\n"
        "python -m scripts.detectar_anomalias\n```")
    st.stop()


# ---------------------------------------------------------------------------
# Idea principal
# ---------------------------------------------------------------------------
st.info(
    "**Una alerta no es una falla: es una pregunta.** El sistema predice cuánto "
    "debería consumir cada bloque y lo compara con lo que de verdad consumió. "
    "Cuando la diferencia es mayor de lo que el modelo suele equivocarse en "
    "ese edificio, a esa hora del día, y se sostiene durante una hora, queda "
    "marcada para que alguien la mire.")

periodo = f"{serie.fecha.min()} a {serie.fecha.max()}"
st.caption(f"Período analizado: {periodo}. Es el mes que el modelo no vio "
           "durante su entrenamiento, así que sus aciertos y errores aquí son "
           "los que cabe esperar en operación.")

var = st.radio("Variable", [POT, FP, VOL], horizontal=True,
               format_func=lambda v: NOMBRES[v])
st.caption(QUE_SIGNIFICA[var])

s = serie[serie.variable == var].copy()
e = eventos[eventos.variable == var].copy()

if e.empty:
    st.success("No hubo ninguna desviación sostenida en esta variable.")
    st.stop()


# ---------------------------------------------------------------------------
# 1. Días para preguntar
# ---------------------------------------------------------------------------
st.subheader("Días para preguntar")
st.caption("Cuando varios bloques se desvían el mismo día, lo más probable es "
           "que haya pasado algo en el campus y no en un edificio suelto. "
           "Estos son los días que vale la pena consultar con quien conoce la "
           "operación.")

dias = (e.groupby("fecha")
        .agg(bloques=("bloque", "nunique"),
             alertas=("bloque", "size"),
             minutos=("duracion_min", "sum"))
        .reset_index()
        .sort_values(["bloques", "minutos"], ascending=False))
dias["edificios"] = dias.fecha.map(
    lambda f: ", ".join(sorted(e[e.fecha == f].bloque.unique())))

c1, c2 = st.columns([3, 2])
with c1:
    st.dataframe(
        dias.head(10).rename(columns={
            "fecha": "Fecha", "bloques": "Edificios",
            "alertas": "Alertas", "minutos": "Minutos",
            "edificios": "Cuáles"}),
        hide_index=True, use_container_width=True)
with c2:
    top = dias.iloc[0]
    st.metric("Día con más edificios a la vez", top.fecha,
              f"{int(top.bloques)} de {serie.bloque.nunique()} edificios")
    st.caption("Una frase para preguntar: *¿pasó algo en el campus el "
               f"{top.fecha}? Varios edificios consumieron distinto de lo "
               "previsto ese día.*")


# ---------------------------------------------------------------------------
# 2. Mapa del mes
# ---------------------------------------------------------------------------
st.subheader("El mes completo")
st.caption("Cada casilla es un edificio en un día. Las casillas vacías son "
           "días sin ninguna desviación sostenida. Entre más roja, más tiempo "
           "estuvo ese edificio apartado de lo previsto. Varias casillas "
           "rojas en la misma columna señalan un día de interés.")

mapa = (e.groupby(["bloque", "fecha"]).duracion_min.sum()
        .reset_index(name="minutos"))
todas = pd.MultiIndex.from_product(
    [sorted(s.bloque.unique()), sorted(s.fecha.unique())],
    names=["bloque", "fecha"]).to_frame(index=False)
mapa = todas.merge(mapa, on=["bloque", "fecha"], how="left").fillna(
    {"minutos": 0})
mapa["dia"] = mapa.fecha.str.slice(8, 10)

alto = max(360, 26 * mapa.bloque.nunique())
eje_y = alt.Y("bloque:N", title=None, sort="ascending",
              axis=alt.Axis(labelFontSize=10, labelOverlap=False))
eje_x = alt.X("dia:O", title="Día del mes",
              axis=alt.Axis(labelAngle=0, labelFontSize=10))

# Dos capas a propósito: el día sin alertas tiene que verse vacío, no de un
# rojo tenue. Con una sola escala continua, cero minutos pinta igual que una
# desviación pequeña y el mapa entero parece encendido.
fondo = alt.Chart(mapa).mark_rect(
    stroke="white", strokeWidth=1, color="#f4f3f0").encode(
    x=eje_x, y=eje_y)

encima = alt.Chart(mapa[mapa.minutos > 0]).mark_rect(
    stroke="white", strokeWidth=1).encode(
    x=eje_x, y=eje_y,
    color=alt.Color("minutos:Q", title="Minutos en alerta",
                    scale=alt.Scale(scheme="reds",
                                    domain=[0, float(mapa.minutos.max())]),
                    legend=alt.Legend(orient="top")),
    tooltip=[alt.Tooltip("bloque:N", title="Edificio"),
             alt.Tooltip("fecha:O", title="Fecha"),
             alt.Tooltip("minutos:Q", title="Minutos en alerta")])

st.altair_chart(
    alt.layer(fondo, encima).properties(height=alto)
    .configure_view(strokeWidth=0),
    use_container_width=True)


# ---------------------------------------------------------------------------
# 3. Un día en detalle
# ---------------------------------------------------------------------------
st.subheader("Un día en detalle")

cf, cb = st.columns([2, 5])
with cf:
    fecha = st.selectbox("Fecha", dias.fecha.tolist(), index=0)
dia = s[s.fecha == fecha].copy()
ev_dia = e[e.fecha == fecha]

st.caption(f"{int(ev_dia.bloque.nunique())} edificios con alerta el {fecha}. "
           "Las franjas rojas marcan cuándo.")

st.altair_chart(
    alt.Chart(dia).mark_rect().encode(
        x=alt.X("ts:T", title="Hora del día",
                axis=alt.Axis(format="%H:%M", tickCount=12)),
        x2="ts_fin:T",
        y=alt.Y("bloque:N", title=None, sort="ascending",
                axis=alt.Axis(labelFontSize=10, labelOverlap=False)),
        color=alt.Color("alerta:N", title=None,
                        scale=alt.Scale(domain=[False, True],
                                        range=[REJILLA, ALERTA]),
                        legend=alt.Legend(
                            orient="top",
                            labelExpr="datum.label == 'true' ? "
                                      "'En alerta' : 'Normal'")),
        tooltip=[alt.Tooltip("bloque:N", title="Edificio"),
                 alt.Tooltip("ts:T", title="Hora", format="%H:%M"),
                 alt.Tooltip("real:Q", title="Medido",
                             format=FORMATO[var]),
                 alt.Tooltip("pred_corregida:Q", title="Esperado",
                             format=FORMATO[var])],
    ).properties(height=max(360, 26 * dia.bloque.nunique()))
    .configure_view(strokeWidth=0),
    use_container_width=True)

if not ev_dia.empty:
    st.dataframe(
        ev_dia.assign(
            Desde=ev_dia.inicio.dt.strftime("%H:%M"),
            Hasta=ev_dia.fin.dt.strftime("%H:%M"))[
            ["bloque", "Desde", "Hasta", "duracion_min", "sentido",
             "severidad"]].rename(columns={
                "bloque": "Edificio", "duracion_min": "Minutos",
                "sentido": "Consumió", "severidad": "Tamaño"}),
        hide_index=True, use_container_width=True)


# ---------------------------------------------------------------------------
# 4. Un edificio en detalle
# ---------------------------------------------------------------------------
st.subheader("Qué pasó en ese edificio")
st.caption("La línea azul es lo que el medidor registró. La verde es lo que "
           "el modelo esperaba, ya corregida por la desviación habitual de "
           "ese edificio a esa hora. La banda es la tolerancia.")

con_alerta = sorted(ev_dia.bloque.unique()) if not ev_dia.empty else []
opciones = con_alerta + [b for b in sorted(dia.bloque.unique())
                         if b not in con_alerta]
bloque = st.selectbox("Edificio", opciones, index=0)

g = dia[dia.bloque == bloque].copy()
g["inferior"] = g.pred_corregida - g.umbral
g["superior"] = g.pred_corregida + g.umbral
unidad = f" ({UNIDAD[var]})" if UNIDAD[var] else ""

base = alt.Chart(g).encode(
    x=alt.X("ts:T", title="Hora del día",
            axis=alt.Axis(format="%H:%M", tickCount=12)))

banda = base.mark_area(opacity=0.15, color=PREDICHO).encode(
    y=alt.Y("inferior:Q", title=NOMBRES[var] + unidad,
            scale=alt.Scale(zero=False)),
    y2="superior:Q")

capas = [banda]
ev_bloque = ev_dia[ev_dia.bloque == bloque]
if not ev_bloque.empty:
    capas.append(
        alt.Chart(ev_bloque).mark_rect(opacity=0.18, color=ALERTA).encode(
            x="inicio:T", x2="fin:T"))

capas += [
    base.mark_line(strokeWidth=2, color=PREDICHO).encode(
        y=alt.Y("pred_corregida:Q", scale=alt.Scale(zero=False))),
    base.mark_line(strokeWidth=2, color=MEDIDO).encode(
        y=alt.Y("real:Q", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("ts:T", title="Hora", format="%H:%M"),
                 alt.Tooltip("real:Q", title="Medido", format=FORMATO[var]),
                 alt.Tooltip("pred_corregida:Q", title="Esperado",
                             format=FORMATO[var]),
                 alt.Tooltip("desvio:Q", title="Diferencia",
                             format=FORMATO[var])]),
]

st.altair_chart(
    alt.layer(*capas).properties(height=320).configure_view(strokeWidth=0),
    use_container_width=True)

l1, l2, l3 = st.columns(3)
for col, color, texto in ((l1, MEDIDO, "Medido"),
                          (l2, PREDICHO, "Esperado por el modelo"),
                          (l3, ALERTA, "En alerta")):
    col.markdown(
        f"<span style='color:{color};font-size:20px'>&#9632;</span> "
        f"<span style='color:{TINTA}'>{texto}</span>",
        unsafe_allow_html=True)

st.divider()
st.caption(
    f"Fuente: `{RUTA_EVENTOS}` y `{RUTA_SERIE}`, generados por "
    "`scripts/detectar_anomalias.py`. El bloque B8_CPA aparece en los datos "
    "pero su medidor tiene problemas confirmados, así que sus alertas no son "
    "comparables con las de los demás.")
