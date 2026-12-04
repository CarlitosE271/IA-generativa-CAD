# IA_Generativa_CAD

**AI-assisted CAD generation for automotive HVAC air ducts.**

A research prototype that turns a few design inputs (start and end ports, cross-sections, minimum bend radius) into a validated, manufacturable-looking 3D duct (STEP/STL). A local language model helps a human operator through a chat, but **it never decides design values and it never generates geometry by itself**: every action goes through human approval, and the CAD is produced by a deterministic pipeline that can be tested on its own.

> **Status:** research prototype, not production software. Design limits shipped in the code are placeholders until real, citable values are agreed with the domain experts (see [Limitations](#limitations)).

## Live demo

**Try it online: https://hvac-duct-demo.streamlit.app**

A lightweight version of the pipeline, with no language model: choose a synthetic scene, set the ports, the cross-section and the minimum bend radius, and get a routed duct in 3D with its checks and an STL download. The online version has no CadQuery, so it builds a preview mesh and offers STL only; STEP export needs a local install. It runs on a free plan, so it may take a moment to wake up after a period without visits. The scenes are synthetic: nothing in the demo comes from a real vehicle or customer.

To run it locally: `streamlit run demo/app.py` (it only needs `streamlit`, `numpy` and `plotly`, see `demo/requirements.txt`).

## What it does

```
chat / forms ──► agent (LangGraph + local LLM via Ollama)
                      │   human approval (approve / edit / reject) + audit log
                      ▼
          obstacle blocks ──► A* routing in 3D (optional learned cost field)
                      ▼
          centerline with exact-radius arcs (R >= R_min), collision check
                      ▼
          CadQuery loft: outer solid − inner solid = hollow rectangular duct
          (variable cross-section, straight stubs at the ports)
                      ▼
          STEP + STL + validation report (R_min, flow area, aspect ratio)
```

Main features:

- **Human in the loop.** Changing a design parameter or generating a duct pauses for approval. Values the user never typed are flagged. Every decision is written to a JSONL audit log (operator, AI proposal, final values, rejection reason).
- **Exact minimum bend radius.** The A* route is simplified and every corner is replaced by a circular arc whose radius is at least `R_min`. If it does not fit, the system reports *infeasible*, explains why and proposes options (lower `R_min`, move the environment, generate anyway); it does not decide for you.
- **Variable cross-section.** Two-section transitions (smooth or linear), or a per-station profile interpolated with monotone cubic PCHIP (no overshoot), plus constant-section straight stubs at the ports.
- **Validation on the flow area.** Area and aspect ratio are checked on the *inner* section (where the air actually passes), not on the outer one.
- **Measurement tools for reference ducts.** Scripts that measure a duct mesh (centerline, section profile, bend radius, ports) and compare a generated duct against a reference.
- **Optional learned cost field (C_NN).** A small TensorFlow model that biases the router away from heat sources. It is trained on synthetic labels (see Limitations).

## Repository layout

```
src/
  cad/            duct geometry: sections, frames, loft, centerline with arcs, report texts
  herramientas/   mesh ingestion, duct measurement, metrics, evaluation protocol, A* routing, audit log
  LLM/            the agent (tools, human-in-the-loop interrupts)
  interfaz/       Streamlit app
  costos/         learned cost field (TensorFlow)
demo/             lightweight public demo (Streamlit, no language model)
scripts/          command-line tools (example scene, measurement, evaluation, end-to-end test)
tests/            pytest suite (309 tests)
```

Folder and variable names are in Spanish (the project started in Spanish); code comments are too.

## Requirements

- Python 3.11+
- [CadQuery](https://github.com/CadQuery/cadquery) (CAD kernel)
- [Ollama](https://ollama.com) with a local model for the chat agent (`llama3.1` by default; change `NOMBRE_MODELO_LLM` in `src/LLM/agente.py`)
- TensorFlow (only for the optional cost field)

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.1
```

`requirements.txt` lists the direct dependencies. `requirements-lock.txt` is a full `pip freeze` of the development environment, if you need to reproduce it exactly.

## Usage

### 1. Chat interface

```bash
streamlit run src/interfaz/app.py
```

Typical session: register the design parameters (approve them), ask for the blocks in the environment, ask for a raw route, then ask for a duct, e.g.

> Generate a duct from [300, 0, 500] to [2300, 0, 500], width 50, height 20, wall 2

The result includes a validation report, a route image and STEP/STL downloads. The chat is in Spanish; the underlying tools are language-independent.

### 2. Try it with the synthetic example scene

```bash
python scripts/crear_escena_ejemplo.py          # builds a synthetic scene (engine, battery, bracket, dashboard)
python scripts/cargar_escena.py ejemplo --activar
streamlit run src/interfaz/app.py               # then ask for a duct between [300, 0, 500] and [2300, 0, 500]
```

`--activar` replaces the active environment file (a backup is kept in `data/entorno/`).

### 3. End-to-end check without the LLM

```bash
python scripts/probar_entorno_ducto.py
```

Runs blocks → A* → exact-radius curve → CAD with real CadQuery and writes `data/cad/ducto_entorno.step/.stl`. **Warning:** it clears the active environment and loads four hard-coded blocks.

### 4. Tests

```bash
pytest
```

Most tests are pure numerics (no CadQuery, no LLM) so they run anywhere; CadQuery-dependent parts are exercised by the end-to-end script above.

## Evaluating against reference ducts

`scripts/ficha_ducto.py` measures a duct mesh (centerline, section profile, bend radius, ports) and `scripts/evaluar_referencias.py` rebuilds each reference with the pipeline and compares the profile, ports and (optionally) the route. **No reference meshes are included in this repository**; you need your own STL files. The protocol is deliberately honest about what it proves:

- It tests **reproduction fidelity** of the CAD generator, not design capability: the profile (and, in route-given mode, the route) comes from the same piece it is compared against.
- It does not evaluate routing among obstacles.
- Measurement uncertainty is about 10 % on area; port position along the port axis carries about ±15 mm of instrument slack.

## Limitations

- Cross-sections are always rectangles. Rounded corners, flanges and ears of real parts are not modelled.
- Draft angle, pressure loss and CFD are not computed; rectangular → circular transitions and section twist are not implemented.
- The design limits in the examples (minimum radius, area range, aspect ratio) are **placeholders**, not real requirements.
- The learned cost field is trained on labels produced by a formula we wrote, so it demonstrates the pipeline, not physics.
- The local 8B model sometimes fails to call tools correctly. That is why the design does not rely on it: human approval sits in front of every action and the geometry comes from a deterministic generator.
- Routing with obstacles has only been exercised on synthetic scenes.


## Video demo

[Watch the demo on YouTube](https://youtu.be/GSrkQpZD_Mc): narrated in Spanish, with English subtitles. 

The sample document shown in the retrieval step is *ANSI/ASHRAE Addendum q to Standard 62.1-2007* (© ASHRAE, publicly available at ashrae.org). It is not included in this repository and is used only to demonstrate document retrieval. The design parameters and the 3D scene shown are synthetic.

## Privacy and data

Everything runs locally (local LLM, local files). The `data/` folder (documents, meshes, generated CAD, audit log, session state) is git-ignored and is not part of the repository.

## License

No license has been chosen yet. Until one is added, default copyright applies and the code may not be reused without permission from the authors.

## Authors

Developed by Carlos Franco with collaborators Fernando Ramirez and Miguel Estrada. The A* routing and block-environment modules (`ruteo_astar.py`, `visualizar_ruteo.py`) were written by a teammate (Fernando Ramirez).
