"""Genera y audita la copia pública de GitHub a partir del notebook privado ejecutado."""

from __future__ import annotations

import argparse
import copy
import html
import json
import re
from pathlib import Path
from typing import Any, Dict, List

def _cargar_patrones_sensibles() -> List[re.Pattern[str]]:
    patrones = [
        re.compile(r"C:\\\\?proyecto_reconocimiento_personas", re.IGNORECASE),
        re.compile(r"/content/drive/MyDrive/[^\s\"']+", re.IGNORECASE),
    ]
    ruta_priv = Path("config/nombres_privados.json")
    if ruta_priv.is_file():
        try:
            nombres = json.loads(ruta_priv.read_text(encoding="utf-8"))
            if isinstance(nombres, dict):
                for nombre in nombres.values():
                    if isinstance(nombre, str) and nombre.strip():
                        patrones.append(re.compile(re.escape(nombre.strip()), re.IGNORECASE))
        except Exception:
            pass
    return patrones


PATRONES_SENSIBLES = _cargar_patrones_sensibles()


def limpiar_salida(output: Dict[str, Any]) -> Dict[str, Any] | None:
    """Elimina imágenes incrustadas (png/jpeg/svg) y conserva texto numérico seguro."""
    out_type = output.get("output_type")
    if out_type == "stream":
        texto = "".join(output.get("text", []))
        for pat in PATRONES_SENSIBLES:
            texto = pat.sub("[RUTA_O_DATO_PRIVADO]", texto)
        copia = copy.deepcopy(output)
        copia["text"] = texto.splitlines(keepends=True)
        return copia

    if out_type in {"display_data", "execute_result"}:
        data = output.get("data", {})
        # Si contiene imagen (rostros o Grad-CAM superpuesto a rostros reales), se omite por privacidad
        claves_imagen = [k for k in data.keys() if k.startswith("image/")]
        if claves_imagen:
            return {
                "output_type": "stream",
                "name": "stdout",
                "text": [
                    "[Salida gráfica omitida en la copia pública de GitHub para proteger "
                    "la privacidad de los participantes; disponible en la copia privada ejecutada.]\n"
                ],
            }
        copia = copy.deepcopy(output)
        if "text/plain" in copia.get("data", {}):
            texto = "".join(copia["data"]["text/plain"])
            for pat in PATRONES_SENSIBLES:
                texto = pat.sub("[RUTA_O_DATO_PRIVADO]", texto)
            copia["data"]["text/plain"] = texto.splitlines(keepends=True)
        return copia

    return copy.deepcopy(output)


def sanitizar_notebook(
    ruta_privada: Path,
    ruta_publica: Path,
    conservar_salidas_seguras: bool = True,
    conservar_graficas_sin_rostros: bool = False,
) -> Dict[str, Any]:
    """Produce copia pública limpia sin imágenes de rostros ni rutas/identidades privadas."""
    if not ruta_privada.is_file():
        raise FileNotFoundError(f"No existe el notebook origen: {ruta_privada}")

    with ruta_privada.open("r", encoding="utf-8") as fh:
        nb = json.load(fh)

    nb_pub = copy.deepcopy(nb)
    imagenes_eliminadas = 0
    patron_asignacion = re.compile(r'MODO_PUBLICO\s*=\s*False')

    for celda in nb_pub.get("cells", []):
        src = "".join(celda.get("source", []))
        if patron_asignacion.search(src):
            src = patron_asignacion.sub("MODO_PUBLICO = True", src)
            celda["source"] = src.splitlines(keepends=True)

        if celda.get("cell_type") == "code":
            if not conservar_salidas_seguras:
                celda["outputs"] = []
                celda["execution_count"] = None
            else:
                tiene_rostros = any(tok in src for tok in ("MODO_PUBLICO", "GradCAM", "imshow"))
                omitir_imagenes = (not conservar_graficas_sin_rostros) or tiene_rostros
                nuevas_salidas: List[Dict[str, Any]] = []
                for out in celda.get("outputs", []):
                    data = out.get("data", {})
                    if omitir_imagenes and any(k.startswith("image/") for k in data):
                        imagenes_eliminadas += 1
                        limpia = limpiar_salida(out)
                        if limpia is not None:
                            nuevas_salidas.append(limpia)
                    elif any(k.startswith("image/") for k in data):
                        nuevas_salidas.append(copy.deepcopy(out))
                    else:
                        limpia = limpiar_salida(out)
                        if limpia is not None:
                            nuevas_salidas.append(limpia)
                celda["outputs"] = nuevas_salidas

    ruta_publica.parent.mkdir(parents=True, exist_ok=True)
    with ruta_publica.open("w", encoding="utf-8") as fh:
        json.dump(nb_pub, fh, indent=1, ensure_ascii=False)

    # Auditar JSON resultante para garantizar 0 imágenes base64 incrustadas
    contenido_texto = ruta_publica.read_text(encoding="utf-8")
    tiene_imagenes = '"image/png"' in contenido_texto or '"image/jpeg"' in contenido_texto
    return {
        "ruta_privada": str(ruta_privada),
        "ruta_publica": str(ruta_publica),
        "imagenes_eliminadas": imagenes_eliminadas,
        "contiene_imagenes_en_json": tiene_imagenes,
    }


def exportar_html(ruta_privada: Path, ruta_html: Path) -> Path:
    """Exporta la copia privada ejecutada a un archivo HTML autocontenido para revisión del docente."""
    with ruta_privada.open("r", encoding="utf-8") as fh:
        nb = json.load(fh)

    try:
        from markdown_it import MarkdownIt
        md_renderer = MarkdownIt("commonmark").enable("table")
    except Exception:
        md_renderer = None

    bloques: List[str] = []
    for idx, celda in enumerate(nb.get("cells", [])):
        ctype = celda.get("cell_type")
        src = "".join(celda.get("source", []))
        if ctype == "markdown":
            cuerpo_md = md_renderer.render(src) if md_renderer is not None else f'<pre class="md-src">{html.escape(src)}</pre>'
            bloques.append(f'<section class="cell md">{cuerpo_md}</section>')
        elif ctype == "code":
            ec = celda.get("execution_count")
            label = f"In [{ec if ec is not None else ' '}]:"
            partes_out: List[str] = []
            for out in celda.get("outputs", []):
                otype = out.get("output_type")
                if otype == "stream":
                    txt = "".join(out.get("text", []))
                    partes_out.append(f'<pre class="out-text">{html.escape(txt)}</pre>')
                elif otype in {"display_data", "execute_result"}:
                    data = out.get("data", {})
                    if "text/html" in data:
                        partes_out.append(f'<div class="out-html">{"".join(data["text/html"])}</div>')
                    elif "image/png" in data:
                        b64 = "".join(data["image/png"]).replace("\n", "")
                        partes_out.append(f'<img class="out-img" src="data:image/png;base64,{b64}" alt="Salida {idx}"/>')
                    elif "image/jpeg" in data:
                        b64 = "".join(data["image/jpeg"]).replace("\n", "")
                        partes_out.append(f'<img class="out-img" src="data:image/jpeg;base64,{b64}" alt="Salida {idx}"/>')
                    elif "text/plain" in data:
                        txt = "".join(data["text/plain"])
                        partes_out.append(f'<pre class="out-text">{html.escape(txt)}</pre>')
            bloques.append(
                f'<section class="cell code">'
                f'<div class="in-label">{html.escape(label)}</div>'
                f'<pre class="code-src">{html.escape(src)}</pre>'
                f'<div class="outputs">{"".join(partes_out)}</div>'
                f'</section>'
            )

    doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<title>Notebook Privado Ejecutado - Reconocimiento de Personas</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; max-width: 1080px; margin: 24px auto; padding: 0 16px; background: #f8fafc; color: #0f172a; line-height: 1.55; }}
  .cell {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 18px; margin-bottom: 16px; }}
  .md h1, .md h2, .md h3 {{ margin-top: 0.4em; margin-bottom: 0.5em; color: #0f172a; }}
  .md code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 0.9em; }}
  .md blockquote {{ border-left: 4px solid #3b82f6; margin: 10px 0; padding: 6px 14px; background: #eff6ff; color: #1e293b; border-radius: 0 6px 6px 0; }}
  .md table, .out-html table {{ border-collapse: collapse; margin: 10px 0; font-size: 13.5px; width: 100%; }}
  .md th, .md td, .out-html th, .out-html td {{ border: 1px solid #cbd5e1; padding: 7px 10px; text-align: left; }}
  .md th, .out-html th {{ background: #f1f5f9; font-weight: 600; }}
  .md-src {{ white-space: pre-wrap; font-family: inherit; margin: 0; line-height: 1.5; }}
  .in-label {{ font-size: 12px; font-weight: 600; color: #475569; margin-bottom: 6px; }}
  .code-src {{ background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 13px; }}
  .out-text {{ background: #f1f5f9; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 12.5px; }}
  .out-img {{ max-width: 100%; height: auto; display: block; margin: 10px 0; border-radius: 4px; }}
</style>
</head>
<body>
<h1>Notebook Privado Ejecutado (Google Colab T4) — Copia para el Docente</h1>
{''.join(bloques)}
</body>
</html>"""
    ruta_html.parent.mkdir(parents=True, exist_ok=True)
    ruta_html.write_text(doc, encoding="utf-8")
    return ruta_html


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sanitiza el notebook privado ejecutado para publicación segura en GitHub."
    )
    parser.add_argument(
        "--privado",
        type=Path,
        default=Path("notebooks/privado/entrenamiento_ejecutado.ipynb"),
    )
    parser.add_argument(
        "--publico",
        type=Path,
        default=Path("notebooks/entrenamiento.ipynb"),
    )
    parser.add_argument(
        "--html",
        type=Path,
        default=None,
        help="Ruta opcional para exportar la copia privada ejecutada a HTML autocontenido (Drive).",
    )
    parser.add_argument(
        "--conservar-graficas",
        action="store_true",
        help="Conserva gráficas métricas sin rostros (curvas A/B, matriz de confusión, FAR/FRR) y elimina solo imágenes con rostros.",
    )
    parser.add_argument(
        "--sin-salidas",
        action="store_true",
        help="Vacía por completo todas las salidas de código en la copia pública.",
    )
    args = parser.parse_args()

    resumen = sanitizar_notebook(
        args.privado,
        args.publico,
        conservar_salidas_seguras=not args.sin_salidas,
        conservar_graficas_sin_rostros=args.conservar_graficas,
    )
    if args.html is not None:
        html_out = exportar_html(args.privado, args.html)
        resumen["ruta_html"] = str(html_out)
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    if (not args.conservar_graficas) and resumen["contiene_imagenes_en_json"]:
        raise RuntimeError("Fallo de auditoría: la copia pública aún contiene imágenes incrustadas.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
