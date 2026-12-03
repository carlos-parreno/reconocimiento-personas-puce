"""Extracción de rostros desde videos (PyAV), fotos o carpetas de sesión con YOLOv8n-face ONNX (sin cv2)."""

from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import av
from PIL import Image, ImageOps

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.auditoria import (
    EXTENSIONES_IMAGEN,
    auditar_dataset,
    calcular_nitidez_laplaciano,
    escribir_manifiesto_asignaciones,
    guardar_reporte_auditoria,
    leer_manifiesto_videos,
    validar_y_asignar_sesiones,
)
from src.config import (
    CLASES_PREVISTAS,
    DEFAULT_CROP_MARGIN,
    DEFAULT_DETECTOR_PATH,
    DEFAULT_NOMBRES_PRIVADOS_PATH,
    STORAGE_SIZE,
)
from src.detector import DetectorRostrosYOLO, recortar_rostro_con_margen

EXTENSIONES_VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def iterar_fotogramas_pyav(ruta_video: Path, intervalo_segundos: float = 0.35):
    """Decodifica cuadros espaciados en el tiempo usando PyAV y retorna (indice, t_seg, Image)."""
    with av.open(str(ruta_video)) as contenedor:
        stream = contenedor.streams.video[0]
        stream.thread_type = "AUTO"
        ultimo_t = -1e9
        for idx, frame in enumerate(contenedor.decode(stream)):
            if frame.pts is not None and frame.time_base is not None:
                t_seg = float(frame.pts * frame.time_base)
            else:
                fps = float(stream.average_rate) if stream.average_rate else 30.0
                t_seg = idx / max(1.0, fps)
            if t_seg - ultimo_t < intervalo_segundos:
                continue
            ultimo_t = t_seg
            yield idx, t_seg, frame.to_image().convert("RGB")


def iterar_fuente_multimedia(
    ruta_fuente: Path,
    intervalo_segundos: float = 0.35,
) -> Iterator[Tuple[int, float, Image.Image, Path]]:
    """Itera imágenes desde un video (PyAV), una foto individual o una carpeta de sesión."""
    if ruta_fuente.is_file():
        suf = ruta_fuente.suffix.lower()
        if suf in EXTENSIONES_IMAGEN:
            with Image.open(ruta_fuente) as im:
                im_corr = ImageOps.exif_transpose(im).convert("RGB")
                yield 0, 0.0, im_corr, ruta_fuente
        elif suf in EXTENSIONES_VIDEO:
            for idx, t_seg, img in iterar_fotogramas_pyav(ruta_fuente, intervalo_segundos):
                yield idx, t_seg, img, ruta_fuente
        return

    if ruta_fuente.is_dir():
        contador = 0
        for archivo in sorted(ruta_fuente.rglob("*")):
            if not archivo.is_file():
                continue
            suf = archivo.suffix.lower()
            if suf in EXTENSIONES_IMAGEN:
                with Image.open(archivo) as im:
                    im_corr = ImageOps.exif_transpose(im).convert("RGB")
                    yield contador, 0.0, im_corr, archivo
                contador += 1
            elif suf in EXTENSIONES_VIDEO:
                for idx, t_seg, img in iterar_fotogramas_pyav(archivo, intervalo_segundos):
                    yield contador + idx, t_seg, img, archivo
                contador += 10000


def generar_manifiesto_desde_carpeta(
    raiz: Path,
    ruta_salida_csv: Path,
    autorizado: bool = False,
) -> Path:
    """Genera un manifiesto CSV por sesiones a partir de carpetas `<raiz>/<persona>/<sesion>/`."""
    if not raiz.is_dir():
        raise FileNotFoundError(f"No existe la carpeta raíz a escanear: {raiz}")

    filas: List[Dict[str, str]] = []
    aut_str = "true" if autorizado else "false"

    for persona_dir in sorted(d for d in raiz.iterdir() if d.is_dir()):
        nombre = persona_dir.name
        if nombre.lower() in {"desconocidos", "unknowns"}:
            for part in ("calibracion", "prueba"):
                p_dir = persona_dir / part
                if not p_dir.is_dir():
                    continue
                sub_sesiones = sorted(d for d in p_dir.iterdir() if d.is_dir())
                if sub_sesiones:
                    for ses_dir in sub_sesiones:
                        filas.append(
                            {
                                "ruta_video": str(ses_dir),
                                "id_persona": ses_dir.name,
                                "id_sesion": f"u_{part}_{ses_dir.name}",
                                "particion": part,
                                "autorizado": aut_str,
                                "es_registrado": "false",
                                "notas": "Autodescubierto desde carpeta de desconocidos",
                            }
                        )
                else:
                    filas.append(
                        {
                            "ruta_video": str(p_dir),
                            "id_persona": f"desconocido_{part}",
                            "id_sesion": f"u_{part}",
                            "particion": part,
                            "autorizado": aut_str,
                            "es_registrado": "false",
                            "notas": "Autodescubierto desde carpeta de desconocidos",
                        }
                    )
            continue

        sesiones = sorted(d for d in persona_dir.iterdir() if d.is_dir())
        for idx_s, ses_dir in enumerate(sesiones):
            if len(sesiones) >= 3:
                if idx_s == len(sesiones) - 2:
                    part = "val"
                elif idx_s == len(sesiones) - 1:
                    part = "test"
                else:
                    part = "train"
            else:
                part = ("train", "val", "test")[idx_s % 3]
            filas.append(
                {
                    "ruta_video": str(ses_dir),
                    "id_persona": nombre,
                    "id_sesion": ses_dir.name,
                    "particion": part,
                    "autorizado": aut_str,
                    "es_registrado": "true",
                    "notas": "Autodescubierto desde carpeta de sesion",
                }
            )

    ruta_salida_csv.parent.mkdir(parents=True, exist_ok=True)
    with ruta_salida_csv.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(
            fh,
            fieldnames=[
                "ruta_video",
                "id_persona",
                "id_sesion",
                "particion",
                "autorizado",
                "es_registrado",
                "notas",
            ],
        )
        escritor.writeheader()
        escritor.writerows(filas)
    return ruta_salida_csv


def empaquetar_dataset_para_colab(
    dir_faces: Path,
    dir_unknowns: Path,
    dir_privado: Path,
    ruta_zip: Path,
    ruta_nombres_privados: Optional[Path] = DEFAULT_NOMBRES_PRIVADOS_PATH,
) -> Path:
    """Crea un ZIP privado listo para subir a Google Colab / Drive."""
    ruta_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ruta_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for base_dir, prefijo in [(dir_faces, "data/faces"), (dir_unknowns, "data/unknowns")]:
            if not base_dir.is_dir():
                continue
            for archivo in sorted(base_dir.rglob("*")):
                if archivo.is_file() and archivo.suffix.lower() in EXTENSIONES_IMAGEN:
                    arcname = Path(prefijo) / archivo.relative_to(base_dir)
                    zf.write(archivo, arcname=str(arcname).replace("\\", "/"))

        for nombre_meta in ("manifiesto_recortes.csv", "manifiesto_asignaciones_privado.csv", "reporte_auditoria.json"):
            p_meta = dir_privado / nombre_meta
            if p_meta.is_file():
                zf.write(p_meta, arcname=f"data/privado/{nombre_meta}")

        if ruta_nombres_privados is not None and ruta_nombres_privados.is_file():
            zf.write(ruta_nombres_privados, arcname="config/nombres_privados.json")
        p_ejemplo = ROOT_DIR / "config" / "nombres_ejemplo.json"
        if p_ejemplo.is_file():
            zf.write(p_ejemplo, arcname="config/nombres_ejemplo.json")
    return ruta_zip


def extraer_desde_manifiesto(
    manifiesto_csv: Path,
    dir_faces: Path,
    dir_unknowns: Path,
    dir_privado: Path,
    ruta_detector: Path,
    intervalo_segundos: float = 0.35,
    margen: float = DEFAULT_CROP_MARGIN,
    tamano_guardado: int = STORAGE_SIZE,
    umbral_conf: float = 0.50,
    umbral_nitidez: float = 45.0,
    max_por_clip: int = 0,
    modo_multicara: str = "revisar",
    permitir_provisional: bool = False,
    empaquetar_colab: bool = False,
) -> Dict[str, object]:
    """Ejecuta validación de sesiones, extracción con PyAV/PIL y auditoría final."""
    entradas = leer_manifiesto_videos(manifiesto_csv, base_dir=ROOT_DIR)
    validacion = validar_y_asignar_sesiones(
        entradas,
        permitir_provisional=permitir_provisional,
    )

    ruta_asignaciones = dir_privado / "manifiesto_asignaciones_privado.csv"
    escribir_manifiesto_asignaciones(
        validacion["entradas_autorizadas"],
        ruta_asignaciones,
        es_provisional=validacion["es_division_provisional"],
    )

    detector = DetectorRostrosYOLO(ruta_detector, umbral_conf=umbral_conf)
    registros_recortes: List[Dict[str, str]] = []
    descartados_sin_rostro = 0
    descartados_multicara = 0
    descartados_borrosos = 0

    for clip_idx, ent in enumerate(validacion["entradas_autorizadas"], start=1):
        if not ent.ruta_video.exists():
            print(f"[AVISO] Fuente no encontrada, se omite: {ent.ruta_video}")
            continue

        if ent.es_registrado:
            destino_dir = dir_faces / ent.particion / ent.id_persona
        else:
            destino_dir = dir_unknowns / ent.particion / ent.id_persona
        destino_dir.mkdir(parents=True, exist_ok=True)

        guardados_clip = 0
        for frame_idx, t_seg, img_pil, archivo_origen in iterar_fuente_multimedia(
            ent.ruta_video, intervalo_segundos=intervalo_segundos
        ):
            detecciones = detector.detectar(img_pil, umbral_conf=umbral_conf)
            if len(detecciones) == 0:
                descartados_sin_rostro += 1
                continue

            if len(detecciones) > 1:
                descartados_multicara += 1
                if modo_multicara == "revisar":
                    rev_dir = dir_privado / "revision_multicara" / ent.id_persona / ent.id_sesion
                    rev_dir.mkdir(parents=True, exist_ok=True)
                    for d_idx, det in enumerate(detecciones):
                        rec_cand = recortar_rostro_con_margen(
                            img_pil, det.caja, margen=margen, tamano_guardado=tamano_guardado
                        )
                        if rec_cand is not None:
                            rec_cand.save(
                                rev_dir / f"clip{clip_idx:03d}_f{frame_idx:05d}_c{d_idx}.jpg",
                                format="JPEG",
                                quality=92,
                            )
                continue

            det = detecciones[0]
            recorte = recortar_rostro_con_margen(
                img_pil,
                det.caja,
                margen=margen,
                tamano_guardado=tamano_guardado,
            )
            if recorte is None:
                continue

            nitidez = calcular_nitidez_laplaciano(recorte)
            if nitidez < umbral_nitidez:
                descartados_borrosos += 1
                continue

            nombre_archivo = (
                f"{ent.id_persona}_{ent.id_sesion}_c{clip_idx:03d}_f{frame_idx:05d}.jpg"
            )
            ruta_salida = destino_dir / nombre_archivo
            recorte.save(ruta_salida, format="JPEG", quality=95)
            guardados_clip += 1

            registros_recortes.append(
                {
                    "ruta_recorte": str(ruta_salida),
                    "id_persona": ent.id_persona,
                    "id_sesion": ent.id_sesion,
                    "particion": ent.particion,
                    "es_registrado": str(ent.es_registrado).lower(),
                    "division_provisional": str(ent.div_provisional).lower(),
                    "ruta_video": str(archivo_origen),
                    "frame_idx": str(frame_idx),
                    "tiempo_s": f"{t_seg:.3f}",
                    "conf_detector": f"{det.confianza:.4f}",
                    "nitidez": f"{nitidez:.2f}",
                }
            )
            if max_por_clip > 0 and guardados_clip >= max_por_clip:
                break

    ruta_manifiesto_recortes = dir_privado / "manifiesto_recortes.csv"
    ruta_manifiesto_recortes.parent.mkdir(parents=True, exist_ok=True)
    campos_rec = [
        "ruta_recorte",
        "id_persona",
        "id_sesion",
        "particion",
        "es_registrado",
        "division_provisional",
        "ruta_video",
        "frame_idx",
        "tiempo_s",
        "conf_detector",
        "nitidez",
    ]
    with ruta_manifiesto_recortes.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=campos_rec)
        escritor.writeheader()
        escritor.writerows(registros_recortes)

    reporte = auditar_dataset(
        dir_faces=dir_faces,
        dir_unknowns=dir_unknowns,
        ruta_manifiesto_recortes=ruta_manifiesto_recortes,
        umbral_nitidez=umbral_nitidez,
        ruta_muestras_privadas=dir_privado / "auditoria_muestras_privadas.png",
        clases_esperadas=list(CLASES_PREVISTAS.keys()),
    )
    reporte["validacion_manifiesto"] = {
        "omitidas_no_autorizadas": validacion["omitidas_no_autorizadas"],
        "rutas_duplicadas": validacion["rutas_duplicadas"],
        "es_division_provisional": validacion["es_division_provisional"],
        "advertencias": validacion["advertencias"],
        "descartados_sin_rostro": descartados_sin_rostro,
        "descartados_multicara": descartados_multicara,
        "descartados_borrosos": descartados_borrosos,
        "total_recortes_guardados": len(registros_recortes),
    }
    guardar_reporte_auditoria(reporte, dir_privado / "reporte_auditoria.json")

    if empaquetar_colab and registros_recortes:
        zip_path = dir_privado / "dataset_para_colab.zip"
        empaquetar_dataset_para_colab(dir_faces, dir_unknowns, dir_privado, zip_path)
        reporte["dataset_colab_zip"] = str(zip_path)

    return reporte


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extrae rostros desde videos (PyAV), fotos o carpetas de sesión con YOLOv8-face ONNX."
    )
    parser.add_argument(
        "--manifiesto",
        type=Path,
        default=ROOT_DIR / "data" / "privado" / "manifiesto_sesiones_plantilla.csv",
    )
    parser.add_argument(
        "--autodescubrir-raiz",
        type=Path,
        default=None,
        help="Escanea `<raiz>/<id_persona>/<id_sesion>/` (+ `desconocidos/{calibracion,prueba}`) y genera el manifiesto.",
    )
    parser.add_argument(
        "--autorizar-autodescubiertos",
        action="store_true",
        help="Marca `autorizado=true` en el manifiesto autodescubierto (solo si ya cuentan con consentimientos firmados).",
    )
    parser.add_argument("--dir-faces", type=Path, default=ROOT_DIR / "data" / "faces")
    parser.add_argument("--dir-unknowns", type=Path, default=ROOT_DIR / "data" / "unknowns")
    parser.add_argument("--dir-privado", type=Path, default=ROOT_DIR / "data" / "privado")
    parser.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR_PATH)
    parser.add_argument("--intervalo-segundos", type=float, default=0.35)
    parser.add_argument("--margen", type=float, default=DEFAULT_CROP_MARGIN)
    parser.add_argument("--tamano-guardado", type=int, default=STORAGE_SIZE)
    parser.add_argument("--umbral-conf", type=float, default=0.50)
    parser.add_argument("--umbral-nitidez", type=float, default=45.0)
    parser.add_argument("--max-por-clip", type=int, default=0)
    parser.add_argument(
        "--modo-multicara",
        choices=["descartar", "revisar"],
        default="revisar",
        help="Si aparecen >1 caras en un cuadro: descartar o guardar en revision_multicara.",
    )
    parser.add_argument(
        "--permitir-provisional",
        action="store_true",
        help="Permite extraer aunque falten sesiones, marcando la división como provisional.",
    )
    parser.add_argument(
        "--empaquetar-colab",
        action="store_true",
        help="Empaqueta data/faces, data/unknowns y manifiestos en data/privado/dataset_para_colab.zip.",
    )
    args = parser.parse_args()

    manifiesto_a_usar = args.manifiesto
    if args.autodescubrir_raiz is not None:
        manifiesto_a_usar = args.dir_privado / "manifiesto_autodescubierto.csv"
        generar_manifiesto_desde_carpeta(
            args.autodescubrir_raiz,
            manifiesto_a_usar,
            autorizado=args.autorizar_autodescubiertos,
        )
        print(f"Manifiesto autodescubierto guardado en: {manifiesto_a_usar}")

    reporte = extraer_desde_manifiesto(
        manifiesto_csv=manifiesto_a_usar,
        dir_faces=args.dir_faces,
        dir_unknowns=args.dir_unknowns,
        dir_privado=args.dir_privado,
        ruta_detector=args.detector,
        intervalo_segundos=args.intervalo_segundos,
        margen=args.margen,
        tamano_guardado=args.tamano_guardado,
        umbral_conf=args.umbral_conf,
        umbral_nitidez=args.umbral_nitidez,
        max_por_clip=args.max_por_clip,
        modo_multicara=args.modo_multicara,
        permitir_provisional=args.permitir_provisional,
        empaquetar_colab=args.empaquetar_colab,
    )

    print("=== RESUMEN DE AUDITORÍA DE EXTRACCIÓN ===")
    for fila in reporte["tabla_clases"]:
        print(
            f"{fila['id_persona']:<12} | ses(tr/va/te): {fila['sesiones_train']}/{fila['sesiones_val']}/{fila['sesiones_test']} "
            f"| img(tr/va/te): {fila['train']}/{fila['val']}/{fila['test']} (total {fila['total']}) "
            f"| >=80: {fila['cumple_minimo_80']}"
        )
    print("Desconocidos:", reporte["desconocidos"])
    print("Cruces de sesiones:", len(reporte["cruces_sesiones"]))
    print("Casi idénticos entre particiones:", len(reporte["casi_identicos_entre_particiones"]))
    if "dataset_colab_zip" in reporte:
        print("ZIP listo para Google Colab T4:", reporte["dataset_colab_zip"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
