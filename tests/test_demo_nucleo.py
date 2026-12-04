"""
Pruebas del núcleo del demo (demo/nucleo.py). No hace falta Streamlit. Sirven con o sin CadQuery: sin él el núcleo
arma una malla de vista previa con numpy, con él salen el STEP y el STL de verdad.
Desde la raíz del proyecto:  pytest tests/test_demo_nucleo.py -v
"""
import numpy as np
import pytest

from demo import nucleo as nu
from cad import ducto
import ruteo_astar


def _entrada(**cambios):
    return {**nu.PARAMETROS_DEFECTO, **cambios}


def _ejecutar(entrada, generar_igual=False, con_cadquery=False):
    """Corre el núcleo en modo vista previa (malla de numpy) para que las pruebas sean rápidas y no dependan de CadQuery."""
    original = nu.hay_cadquery
    nu.hay_cadquery = (lambda: True) if con_cadquery else (lambda: False)
    try:
        return nu.ejecutar(entrada, generar_igual=generar_igual)
    finally:
        nu.hay_cadquery = original


# ---- validación de la entrada ----
def test_los_valores_por_defecto_son_validos():
    p = nu.validar_entrada(nu.PARAMETROS_DEFECTO)
    assert p["ancho"] == 50.0 and p["ancho_fin"] is None


@pytest.mark.parametrize("cambio, texto", [
    ({"ancho": 5000}, "ancho"),
    ({"alto": -3}, "alto"),
    ({"espesor": 0}, "espesor"),
    ({"r_min": float("nan")}, "finite"),
    ({"r_min": "abc"}, "number"),
    ({"inicio": [0, 0]}, "three"),
    ({"inicio": [0, 0, 99999]}, "z"),
    ({"fin": [10, 0, 500], "inicio": [0, 0, 500]}, "apart"),
    ({"escena": "no existe"}, "scene"),
    ({"ley": "rara"}, "law"),
    ({"area_min": 900, "area_max": 100}, "cannot exceed"),
    ({"espesor": 6.0, "alto": 10.0}, "half"),
])
def test_entradas_malas_se_rechazan_con_un_mensaje_claro(cambio, texto):
    with pytest.raises(ValueError) as e:
        nu.validar_entrada(_entrada(**cambio))
    assert texto.lower() in str(e.value).lower()


def test_ejecutar_con_entrada_mala_no_lanza():
    r = _ejecutar(_entrada(ancho=-1))
    assert r["estado"] == "entrada_invalida" and r["mensaje"]


# ---- el pipeline ----
def test_espacio_libre_da_un_ducto_recto_valido():
    r = _ejecutar(_entrada(escena="Open space (no obstacles)"))
    assert r["estado"] == "ok" and r["modo_cad"] == "preview"
    assert r["reporte"]["longitud_mm"] == pytest.approx(2300.0, rel=0.01)
    assert r["triangulos"].ndim == 3 and r["triangulos"].shape[1:] == (3, 3)
    assert nu.volumen_de_malla(r["triangulos"]) > 0
    # STL: encabezado de 80 bytes + contador de 4 + 50 bytes por triángulo
    assert len(r["stl"]) == 84 + 50 * len(r["triangulos"]) and r["step"] is None


def test_con_bloques_la_ruta_rodea_y_cumple_r_min():
    r = _ejecutar(_entrada())
    assert r["estado"] == "ok"
    assert r["reporte"]["radio_curvatura"]["cumple"] is True
    assert r["reporte"]["curva"]["factible"] is True
    assert r["reporte"]["longitud_mm"] > 2300.0                       # no es la recta: rodea el motor
    assert r["curva"].shape[1] == 3 and len(r["curva"]) > 10
    assert len(r["bloques"]) == 4
    campos = {f["campo"] for f in r["resumen"]}
    assert "Minimum bend radius" in campos and "Centerline length" in campos


def test_el_volumen_de_la_malla_coincide_con_el_del_reporte_en_modo_preview():
    r = _ejecutar(_entrada(escena="Open space (no obstacles)"))
    assert nu.volumen_de_malla(r["triangulos"]) == pytest.approx(r["reporte"]["volumen_mm3"], rel=0.01)


def test_un_r_min_demasiado_grande_es_infactible_y_propone_bajarlo():
    r = _ejecutar(_entrada(r_min=1500.0))
    assert r["estado"] == "infactible" and "No CAD was generated" in r["mensaje"]
    ids = [p["id"] for p in r["propuestas"]]
    assert "bajar_r_min" in ids and "generar_igual" in ids
    baja = next(p for p in r["propuestas"] if p["id"] == "bajar_r_min")
    assert 0 < baja["r_min_mm"] < 1500.0
    assert "triangulos" not in r and "stl" not in r                    # no se construye nada hasta que la persona decida
    # la persona acepta el R_min más bajo y ahora sí es factible
    ok = _ejecutar(_entrada(r_min=float(baja["r_min_mm"])))
    assert ok["estado"] == "ok"


def test_generar_igual_construye_el_ducto_aunque_no_cumpla():
    r = _ejecutar(_entrada(r_min=1500.0), generar_igual=True)
    assert r["estado"] == "ok" and r["violaciones"] is True


def test_transicion_de_seccion_aparece_en_el_resumen():
    r = _ejecutar(_entrada(escena="Open space (no obstacles)", fin_distinta=True, ancho_fin=80.0, alto_fin=30.0))
    assert r["estado"] == "ok"
    assert any("end" in f["campo"] for f in r["resumen"])


def test_inicio_dentro_de_un_bloque_da_un_mensaje_y_no_una_excepcion():
    r = _ejecutar(_entrada(inicio=[1200.0, 0.0, 500.0]))             # dentro del bloque del motor
    assert r["estado"] in ("error", "sin_ruta") and "Router" in r["mensaje"]
    assert "Engine" in r["mensaje"] and "start" in r["mensaje"]          # viene traducido y nombra el bloque


# ---- el estado global se restaura ----
def test_el_estado_global_se_restaura_tras_cada_corrida():
    ruta0, construir0, cad0 = ruteo_astar.RUTA_ENTORNO, ducto.construir_ducto, ducto.ruta_cad
    _ejecutar(_entrada())
    _ejecutar(_entrada(ancho=-1))
    _ejecutar(_entrada(r_min=1500.0))
    assert ruteo_astar.RUTA_ENTORNO == ruta0
    assert ducto.construir_ducto is construir0 and ducto.ruta_cad == cad0


def test_el_stl_binario_tiene_el_tamano_correcto_y_normales_unitarias():
    tri = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 1], [1, 0, 1], [0, 1, 1]]], dtype=float)
    b = nu.stl_binario(tri)
    assert len(b) == 84 + 100
    n = np.frombuffer(b[84:84 + 12], dtype="<f4")
    assert np.allclose(n, [0, 0, 1])


def test_con_cadquery_real_se_generan_step_y_stl():
    """Solo hace algo donde está CadQuery (mi máquina); en los demás lados pasa de largo."""
    if not nu.hay_cadquery():
        return
    r = _ejecutar(_entrada(escena="Open space (no obstacles)"), con_cadquery=True)
    assert r["estado"] == "ok" and r["modo_cad"] == "cadquery"
    assert r["step"] and r["stl"] and r["reporte"]["solido_valido"] is True
