"""
Demo público: generador de ductos HVAC (sin LLM).

Se corre desde la raíz del proyecto con:   streamlit run demo/app.py
La lógica está en demo/nucleo.py; aquí solo van los widgets y la figura 3D.
"""
import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nucleo  # noqa: E402

st.set_page_config(page_title="HVAC duct generator (demo)", layout="wide")

COLOR_TIPO = {"termico": "#d1495b", "electrico": "#edae49", "neutro": "#8d99ae"}
CAJA_TRIANGULOS = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1),
                   (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]


# ---- estado de sesión y callbacks (los callbacks corren antes del rerun, por eso pueden cambiar keys de widgets) ----
def _iniciar() -> None:
    d = nucleo.PARAMETROS_DEFECTO
    valores = {"ix": d["inicio"][0], "iy": d["inicio"][1], "iz": d["inicio"][2],
               "fx": d["fin"][0], "fy": d["fin"][1], "fz": d["fin"][2],
               "ancho": d["ancho"], "alto": d["alto"], "espesor": d["espesor"], "r_min": d["r_min"],
               "area_min": d["area_min"], "area_max": d["area_max"], "aspecto": d["aspecto"],
               "fin_distinta": d["fin_distinta"], "ancho_fin": d["ancho_fin"], "alto_fin": d["alto_fin"],
               "ley": d["ley"], "escena": d["escena"]}
    for k, v in valores.items():
        st.session_state.setdefault(k, v)


def _aceptar_r_min(valor: float) -> None:
    st.session_state["r_min"] = float(valor)
    st.session_state["auto_run"] = True


def _generar_igual() -> None:
    st.session_state["auto_run"] = True
    st.session_state["igual"] = True


def _entrada() -> dict:
    s = st.session_state
    return {"inicio": [s["ix"], s["iy"], s["iz"]], "fin": [s["fx"], s["fy"], s["fz"]],
            "ancho": s["ancho"], "alto": s["alto"], "espesor": s["espesor"], "r_min": s["r_min"],
            "area_min": s["area_min"], "area_max": s["area_max"], "aspecto": s["aspecto"],
            "fin_distinta": s["fin_distinta"], "ancho_fin": s["ancho_fin"], "alto_fin": s["alto_fin"],
            "ley": s["ley"], "escena": s["escena"]}


def _correr(generar_igual: bool) -> None:
    with st.spinner("Routing, building the centerline and the duct..."):
        st.session_state["resultado"] = nucleo.ejecutar(_entrada(), generar_igual=generar_igual)


# ---- figura ----
def _figura(r: dict) -> go.Figure:
    fig = go.Figure()
    tri = r["triangulos"].reshape(-1, 3)
    n = len(tri)
    fig.add_trace(go.Mesh3d(x=tri[:, 0], y=tri[:, 1], z=tri[:, 2], i=np.arange(0, n, 3), j=np.arange(1, n, 3),
                            k=np.arange(2, n, 3), color="#2a9d8f", flatshading=True, name="duct", hoverinfo="name"))
    for b in r["bloques"]:
        (x0, y0, z0), (x1, y1, z1) = b["min"], b["max"]
        xs, ys, zs = [x0, x1, x1, x0, x0, x1, x1, x0], [y0, y0, y1, y1, y0, y0, y1, y1], [z0, z0, z0, z0, z1, z1, z1, z1]
        i, j, k = zip(*CAJA_TRIANGULOS)
        fig.add_trace(go.Mesh3d(x=xs, y=ys, z=zs, i=i, j=j, k=k, opacity=0.35, color=COLOR_TIPO.get(b["tipo"], "#8d99ae"),
                                name=f"{b['nombre']} ({nucleo.ETIQUETA_TIPO.get(b['tipo'], b['tipo'])})", hoverinfo="name"))
    c = r["curva"]
    fig.add_trace(go.Scatter3d(x=c[:, 0], y=c[:, 1], z=c[:, 2], mode="lines", line={"color": "#264653", "width": 4},
                               name="centerline", hoverinfo="name"))
    fig.update_layout(scene={"aspectmode": "data", "xaxis_title": "x (mm)", "yaxis_title": "y (mm)", "zaxis_title": "z (mm)"},
                      margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=520, showlegend=True,
                      legend={"orientation": "h", "y": -0.05})
    return fig


# ---- página ----
_iniciar()
st.title("Automotive HVAC duct generator")
st.caption("Lightweight demo of a research prototype: 3D A* routing, exact-radius bends and a hollow rectangular duct. "
           "No language model is involved here.")

with st.expander("Read this first", expanded=False):
    st.markdown(
        "- The scenes are **synthetic**; nothing here comes from a real vehicle or customer.\n"
        "- The default limits (minimum radius, flow area, aspect ratio) are **placeholders**, not real requirements.\n"
        "- Cross-sections are plain rectangles. Rounded corners, flanges and draft angles are not modelled.\n"
        "- This is not a design tool: do not use the output for engineering decisions.\n"
        "- Your inputs are not stored. One job runs at a time, so a busy server may make you wait a moment."
    )

with st.sidebar:
    st.header("Inputs (mm)")
    st.selectbox("Scene", list(nucleo.ESCENAS), key="escena")
    st.caption("Start point")
    c1, c2, c3 = st.columns(3)
    c1.number_input("x", key="ix", step=50.0, format="%.0f")
    c2.number_input("y", key="iy", step=50.0, format="%.0f")
    c3.number_input("z", key="iz", step=50.0, format="%.0f")
    st.caption("End point")
    c1, c2, c3 = st.columns(3)
    c1.number_input("x ", key="fx", step=50.0, format="%.0f")
    c2.number_input("y ", key="fy", step=50.0, format="%.0f")
    c3.number_input("z ", key="fz", step=50.0, format="%.0f")
    st.caption("Cross-section (outer)")
    c1, c2, c3 = st.columns(3)
    c1.number_input("width", key="ancho", step=5.0, format="%.1f")
    c2.number_input("height", key="alto", step=5.0, format="%.1f")
    c3.number_input("wall", key="espesor", step=0.5, format="%.1f")
    st.checkbox("Different section at the end port", key="fin_distinta")
    c1, c2 = st.columns(2)
    c1.number_input("end width", key="ancho_fin", step=5.0, format="%.1f")
    c2.number_input("end height", key="alto_fin", step=5.0, format="%.1f")
    st.selectbox("Transition law", list(nucleo.ducto.LEYES_TRANSICION), key="ley")
    st.caption("Design limits (placeholders)")
    st.number_input("Minimum bend radius R_min", key="r_min", step=5.0, format="%.0f")
    c1, c2 = st.columns(2)
    c1.number_input("Min flow area (mm2)", key="area_min", step=50.0, format="%.0f")
    c2.number_input("Max flow area (mm2)", key="area_max", step=50.0, format="%.0f")
    st.number_input("Max aspect ratio", key="aspecto", step=0.5, format="%.1f")
    if st.button("Generate duct", type="primary"):
        _correr(False)

if st.session_state.pop("auto_run", False):
    _correr(bool(st.session_state.pop("igual", False)))

r = st.session_state.get("resultado")
if r is None:
    st.info("Set the inputs on the left and press **Generate duct**. The defaults route a duct around an engine block.")
elif r["estado"] == "ok":
    if r.get("violaciones"):
        st.warning("You chose to generate this duct anyway: it does NOT meet the minimum bend radius.")
    else:
        st.success(f"{r['mensaje']} ({r['tiempo_s']} s)")
    st.plotly_chart(_figura(r))
    st.subheader("Checks")
    st.table([{"Check": f["campo"], "Value": f["valor"],
               "Result": "n/a" if f["ok"] is None else ("OK" if f["ok"] else "FAIL")} for f in r["resumen"]])
    if r["modo_cad"] == "preview":
        st.info("CadQuery is not installed on this server, so the file below is a preview mesh "
                "(straight between stations). STEP export is only available when CadQuery is present.")
    c1, c2 = st.columns(2)
    c1.download_button("Download STL", data=r["stl"], file_name="duct.stl", mime="model/stl")
    if r["step"]:
        c2.download_button("Download STEP", data=r["step"], file_name="duct.step", mime="application/step")
    with st.expander("Full report (JSON)"):
        st.code(json.dumps(r["reporte"], indent=2, default=str), language="json")
elif r["estado"] == "infactible":
    st.warning(r["mensaje"])
    st.write("The system will not decide for you. Choose how to proceed:")
    for prop in r.get("propuestas", []):
        if prop["id"] == "bajar_r_min" and prop.get("r_min_mm") is not None:
            st.button(f"Accept R_min = {prop['r_min_mm']:g} mm and generate", on_click=_aceptar_r_min,
                      args=(prop["r_min_mm"],), key="p_bajar")
            st.caption(prop["texto"])
        elif prop["id"] == "generar_igual":
            st.button("Generate anyway (does not meet R_min)", on_click=_generar_igual, key="p_igual")
            st.caption(prop["texto"])
        else:
            st.caption(prop["texto"])
    if r.get("bloques"):
        st.caption("Scene blocks: " + ", ".join(b["nombre"] for b in r["bloques"]))
else:
    st.error(r["mensaje"])

st.divider()
st.caption("Research prototype. Source and documentation: see the project README.")
