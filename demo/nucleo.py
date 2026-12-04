"""
Núcleo del demo público (sin LLM): el pipeline determinista que está detrás de la página de Streamlit.

    escena (bloques sintéticos) -> A* en 3D -> línea central con arcos de radio exacto -> ducto rectangular hueco

Reusa los módulos del proyecto (src/cad y src/herramientas/ruteo_astar.py) y no cambia nada en ellos.

Como la página es pública:
  - Las escenas son sintéticas y están definidas aquí. No se lee nada del disco y no se puede subir nada.
  - Todas las entradas se revisan contra un rango (LIMITES) antes de calcular.
  - Corre un trabajo a la vez (con un lock), porque el ruteador y el módulo CAD guardan estado global.
  - CadQuery es opcional. Con él salen STEP y STL; sin él la página sigue funcionando con una malla de vista previa
    hecha con numpy (mismas estaciones que el loft, pero recta entre estaciones) y solo ofrece STL.

Aquí no hay nada de Streamlit, así que se puede probar sin él (tests/test_demo_nucleo.py).
"""
from __future__ import annotations

import contextlib
import math
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
for _p in (RAIZ / "src", RAIZ / "src" / "herramientas"):   # ruteo_astar.py hace `import` sin paquete
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ruteo_astar  # noqa: E402
from cad import curva_ruta, ducto  # noqa: E402

_BLOQUEO = threading.Lock()

# (nombre, centro [x, y, z], tamaño [x, y, z], tipo, valor), todo en mm
ESCENAS: dict[str, list[tuple]] = {
    "Open space (no obstacles)": [],
    "Four synthetic blocks": [
        ("Engine", [1200, 0, 500], [600, 500, 500], "termico", 100),
        ("Battery", [600, 300, 300], [300, 200, 200], "electrico", 60),
        ("Beam", [1800, -250, 200], [800, 100, 100], "neutro", 0),
        ("Dashboard", [2000, 200, 600], [300, 400, 300], "neutro", 0),
    ],
}
ESCENA_DEFECTO = "Four synthetic blocks"
ETIQUETA_TIPO = {"termico": "heat source", "electrico": "electrical", "neutro": "neutral"}

# rangos que acepta la página pública (mm, salvo que diga otra cosa)
LIMITES = {
    "x": (-500.0, 3500.0), "y": (-1000.0, 1000.0), "z": (0.0, 1500.0),
    "ancho": (10.0, 200.0), "alto": (10.0, 120.0), "espesor": (0.8, 6.0),
    "r_min": (20.0, 2000.0),
    "area_min": (0.0, 20000.0), "area_max": (1.0, 50000.0), "aspecto": (1.0, 10.0),
}
DISTANCIA_MIN_MM = 100.0
MAX_NODOS_ASTAR = 400_000     # para que el A* no se tarde de más en un servidor compartido

PARAMETROS_DEFECTO = {
    "inicio": [0.0, 0.0, 500.0], "fin": [2300.0, 0.0, 500.0],
    "ancho": 50.0, "alto": 20.0, "espesor": 2.0,
    "r_min": 45.0, "area_min": 333.0, "area_max": 1000.0, "aspecto": 3.0,
    "fin_distinta": False, "ancho_fin": 80.0, "alto_fin": 30.0, "ley": "suave",
    "escena": ESCENA_DEFECTO,
}


# ---- validación de la entrada -------------------------------------------------------------------------------------
def _num(valor, nombre: str, rango: tuple[float, float]) -> float:
    try:
        v = float(valor)
    except (TypeError, ValueError):
        raise ValueError(f"{nombre} must be a number.") from None
    if not math.isfinite(v):
        raise ValueError(f"{nombre} must be a finite number.")
    if not rango[0] <= v <= rango[1]:
        raise ValueError(f"{nombre} must be between {rango[0]:g} and {rango[1]:g} (got {v:g}).")
    return v


def validar_entrada(e: dict) -> dict:
    """Limpia y revisa los valores del formulario. Si algo está mal lanza ValueError con un mensaje para el usuario."""
    e = {**PARAMETROS_DEFECTO, **(e or {})}
    if e["escena"] not in ESCENAS:
        raise ValueError("Unknown scene.")
    if e["ley"] not in ducto.LEYES_TRANSICION:
        raise ValueError("Unknown transition law.")
    p: dict = {"escena": e["escena"], "ley": e["ley"], "fin_distinta": bool(e["fin_distinta"])}
    for clave in ("inicio", "fin"):
        try:
            xyz = list(e[clave])
        except TypeError:
            raise ValueError(f"The {clave} point needs three coordinates.") from None
        if len(xyz) != 3:
            raise ValueError(f"The {clave} point needs three coordinates.")
        p[clave] = [_num(v, f"{clave} {eje}", LIMITES[eje]) for v, eje in zip(xyz, "xyz")]
    if math.dist(p["inicio"], p["fin"]) < DISTANCIA_MIN_MM:
        raise ValueError(f"Start and end must be at least {DISTANCIA_MIN_MM:g} mm apart.")
    for clave in ("ancho", "alto", "espesor", "r_min", "area_min", "area_max", "aspecto"):
        p[clave] = _num(e[clave], clave.replace("_", " "), LIMITES[clave])
    if p["area_min"] > p["area_max"]:
        raise ValueError("The minimum flow area cannot exceed the maximum.")
    if p["fin_distinta"]:
        p["ancho_fin"] = _num(e["ancho_fin"], "end width", LIMITES["ancho"])
        p["alto_fin"] = _num(e["alto_fin"], "end height", LIMITES["alto"])
    else:
        p["ancho_fin"] = p["alto_fin"] = None
    menor = min(p["ancho"], p["alto"], p["ancho_fin"] or p["ancho"], p["alto_fin"] or p["alto"])
    if p["espesor"] >= menor / 2.0:
        raise ValueError("The wall thickness must be less than half of the smallest section dimension.")
    return p


# ---- estado global (el lock lo toma `ejecutar`) -------------------------------------------------------------------
@contextlib.contextmanager
def _entorno_temporal(bloques: list[tuple]):
    """Apunta el ruteador a un archivo temporal con los bloques de la escena y al salir deja la ruta como estaba."""
    anterior = ruteo_astar.RUTA_ENTORNO
    with tempfile.TemporaryDirectory() as tmp:
        try:
            ruteo_astar.configurar_ruta_entorno(Path(tmp) / "entorno.json")
            ruteo_astar.limpiar_entorno()
            for b in bloques:
                ruteo_astar.agregar_bloque(*b)
            yield
        finally:
            ruteo_astar.configurar_ruta_entorno(anterior)


class _VistaPrevia:
    """Hace el papel del sólido de CadQuery cuando no está instalado (solo lo que le pide generar_ducto)."""

    def __init__(self, triangulos: np.ndarray):
        self.triangulos = triangulos

    def Volume(self) -> float:  # noqa: N802 - mismo nombre que el método de CadQuery
        return volumen_de_malla(self.triangulos)

    def isValid(self) -> bool:  # noqa: N802
        return True


def hay_cadquery() -> bool:
    try:
        import cadquery  # noqa: F401
    except Exception:
        return False
    return True


@contextlib.contextmanager
def _capturar_cad(carpeta: Path, usar_cadquery: bool):
    """Envuelve ducto.construir_ducto un rato para guardar los argumentos exactos que usó el pipeline y, si no hay
    CadQuery, devolver la malla de numpy en vez del sólido. También manda ducto.ruta_cad (donde se escriben STEP y
    STL) a `carpeta`. Al salir todo vuelve a como estaba."""
    original, ruta_anterior = ducto.construir_ducto, ducto.ruta_cad
    captura: dict = {}

    def reemplazo(*args, **kw):
        captura["args"], captura["kw"] = args, kw
        if usar_cadquery:
            return original(*args, **kw)
        return _VistaPrevia(ducto.malla_numpy(*args, **kw))

    ducto.construir_ducto, ducto.ruta_cad = reemplazo, carpeta
    try:
        yield captura
    finally:
        ducto.construir_ducto, ducto.ruta_cad = original, ruta_anterior


# ---- mallas -------------------------------------------------------------------------------------------------------
def volumen_de_malla(tri: np.ndarray) -> float:
    """Volumen (mm3) de una malla cerrada de triángulos (n, 3, 3), sumando tetraedros con signo."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def stl_binario(tri: np.ndarray) -> bytes:
    """STL binario a partir de un arreglo de triángulos (n, 3, 3)."""
    tri = np.asarray(tri, dtype="<f4")
    normales = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    largo = np.linalg.norm(normales, axis=1, keepdims=True)
    normales = np.where(largo > 0, normales / np.where(largo > 0, largo, 1.0), 0.0).astype("<f4")
    registro = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    registro["n"], registro["v"] = normales, tri
    return b"nucleo_demo".ljust(80, b" ") + struct.pack("<I", len(tri)) + registro.tobytes()


def malla_de_bloques(bloques: list[dict]) -> list[dict]:
    """Los bloques como dicts simples para graficar: nombre, tipo, esquina mínima y esquina máxima."""
    salida = []
    for b in bloques:
        c, s = b["centro"], b["size"]
        lo = [c["x"] - s["x"] / 2, c["y"] - s["y"] / 2, c["z"] - s["z"] / 2]
        hi = [c["x"] + s["x"] / 2, c["y"] + s["y"] / 2, c["z"] + s["z"] / 2]
        salida.append({"nombre": b["nombre"], "tipo": b["tipo"], "min": lo, "max": hi})
    return salida


# ---- textos de la página en inglés (el pipeline reporta en español) -----------------------------------------------
def _propuestas_en(rep: dict) -> list[dict]:
    salida = []
    for p in rep.get("propuestas") or []:
        if p.get("id") == "bajar_r_min":
            r = (p.get("parametros") or {}).get("r_min_mm")
            texto = (f"Lower R_min to {r:g} mm, the largest that fits in this scene. This relaxes a design requirement, "
                     "so it needs your approval.") if r is not None else "Lower R_min."
            salida.append({"id": "bajar_r_min", "texto": texto, "r_min_mm": r})
        elif p.get("id") == "mover_entorno":
            salida.append({"id": "mover_entorno", "texto": "Move the start/end points or change the scene to leave more room to turn."})
        elif p.get("id") == "generar_igual":
            salida.append({"id": "generar_igual", "texto": "Generate it anyway, with the largest radius that fits at each corner. It does NOT meet R_min."})
    return salida


def _resumen_en(rep: dict, p: dict) -> list[dict]:
    """Filas (etiqueta, valor, ok) para la tabla de resultados. ok es True/False/None (None = solo informativo)."""
    filas = []
    rc = rep.get("radio_curvatura") or {}
    if rc.get("radio_minimo_mm") is not None:
        filas.append({"campo": "Minimum bend radius", "valor": f"{rc['radio_minimo_mm']:g} mm (limit {p['r_min']:g})",
                      "ok": rc.get("cumple") if isinstance(rc.get("cumple"), bool) else None})
    for etiqueta, clave in (("start", "seccion"), ("end", "seccion_fin")):
        s = rep.get(clave)
        if s:
            filas.append({"campo": f"Flow area at {etiqueta} (inner)", "valor": f"{s['area_mm2']:g} mm2 (limits {p['area_min']:g} to {p['area_max']:g})",
                          "ok": s["area_ok"] if isinstance(s.get("area_ok"), bool) else None})
            filas.append({"campo": f"Aspect ratio at {etiqueta}", "valor": f"{s['relacion_aspecto']:g} (limit {p['aspecto']:g})",
                          "ok": s["aspecto_ok"] if isinstance(s.get("aspecto_ok"), bool) else None})
    filas.append({"campo": "Centerline length", "valor": f"{rep.get('longitud_mm', 0):g} mm", "ok": None})
    filas.append({"campo": "Material volume", "valor": f"{rep.get('volumen_mm3', 0):,.0f} mm3", "ok": None})
    return filas


def _router_en(mensaje: str) -> str:
    """El ruteador responde en español: aquí se traducen los casos que el usuario puede provocar y el resto
    recibe un texto genérico."""
    import re
    m = re.search(r"El punto de (inicio|fin) est.* bloque '(.+)'", mensaje or "")
    if m:
        punto = "start" if m.group(1) == "inicio" else "end"
        return f"The {punto} point is inside (or too close to) the block '{m.group(2)}'. Move it away from the obstacle."
    if "sin_ruta" in (mensaje or "") or "no hay ruta" in (mensaje or "").lower() or "No se encontr" in (mensaje or ""):
        return "The router found no free path between these points in this scene."
    return "The router could not find a valid route for these inputs."


# ---- punto de entrada ---------------------------------------------------------------------------------------------
def ejecutar(entrada: dict, generar_igual: bool = False) -> dict:
    """Corre todo el pipeline con los valores del formulario. Nunca lanza: devuelve un dict con `estado`
    ('ok', 'infactible', 'sin_ruta', 'error' o 'entrada_invalida') y lo que la página necesita para dibujar.
    generar_igual=True es la decisión explícita de la persona de construir el ducto aunque no se pueda cumplir R_min."""
    t0 = time.time()
    try:
        p = validar_entrada(entrada)
    except ValueError as ex:
        return {"estado": "entrada_invalida", "mensaje": str(ex)}

    usar_cq = hay_cadquery()
    parametros = {"r_min_mm": p["r_min"], "area_min_mm2": p["area_min"], "area_max_mm2": p["area_max"],
                  "aspect_ratio_max": p["aspecto"]}
    with _BLOQUEO, _entorno_temporal(ESCENAS[p["escena"]]), tempfile.TemporaryDirectory() as tmp_cad:
        carpeta = Path(tmp_cad)
        with _capturar_cad(carpeta, usar_cq) as cap:
            try:
                rep = curva_ruta.ducto_desde_entorno(
                    p["inicio"], p["fin"], p["ancho"], p["alto"], p["espesor"], parametros=parametros, nombre="demo",
                    opciones_astar={"max_nodos": MAX_NODOS_ASTAR}, exportar_archivos=usar_cq,
                    generar_si_infactible=bool(generar_igual), ancho_fin_mm=p["ancho_fin"], alto_fin_mm=p["alto_fin"],
                    ley_transicion=p["ley"])
            except ValueError as ex:
                return {"estado": "error", "mensaje": f"Invalid combination of values: {ex}"}
            except Exception as ex:  # noqa: BLE001 - en una página pública no se enseña el traceback
                return {"estado": "error", "mensaje": f"Unexpected error ({type(ex).__name__}). Try other values."}

        bloques = malla_de_bloques(ruteo_astar.listar_bloques())
        if rep.get("estado") == "infactible":
            diag = rep.get("diagnostico") or {}
            n_mal, n_col = len(diag.get("esquinas_no_factibles") or []), len(diag.get("colisiones") or [])
            return {"estado": "infactible", "bloques": bloques, "tiempo_s": round(time.time() - t0, 2),
                    "mensaje": (f"R_min = {p['r_min']:g} mm cannot be met on this route: {n_mal} corner(s) do not fit "
                                f"and {n_col} block(s) collide. No CAD was generated."),
                    "propuestas": _propuestas_en(rep)}
        if rep.get("estado") != "ok":
            return {"estado": rep.get("estado", "error"), "bloques": bloques,
                    "mensaje": f"Router: {_router_en(rep.get('mensaje', ''))}", "detalle": rep.get("mensaje", "")}

        args, kw = cap["args"], cap["kw"]
        triangulos = ducto.malla_numpy(*args, **kw)               # mismas estaciones que el loft; es la vista previa
        step = stl = None
        if usar_cq and rep.get("archivos"):
            stl = (carpeta / rep["archivos"]["stl"]).read_bytes()
            step = (carpeta / rep["archivos"]["step"]).read_bytes()
        if stl is None:
            stl = stl_binario(triangulos)

    return {
        "estado": "ok", "mensaje": "Duct generated.", "bloques": bloques,
        "curva": np.asarray(args[0], dtype=float), "triangulos": triangulos,
        "resumen": _resumen_en(rep, p), "reporte": rep, "violaciones": bool(generar_igual and not (rep.get("curva") or {}).get("factible", True)),
        "modo_cad": "cadquery" if usar_cq else "preview", "stl": stl, "step": step,
        "tiempo_s": round(time.time() - t0, 2),
    }
