"""Auditoría de sesiones, calidad de recortes y detección de fugas entre particiones."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.config import (
    MIN_CLASES_REQUERIDAS,
    MIN_DESCONOCIDOS,
    MIN_IMAGENES_POR_PERSONA,
)

PARTICIONES_REGISTRADAS = ("train", "val", "test")
PARTICIONES_DESCONOCIDOS = ("calibracion", "prueba")
EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def es_verdadero(valor: Any) -> bool:
    if isinstance(valor, bool):
        return valor
    texto = str(valor or "").strip().lower()
    return texto in {"1", "true", "si", "sí", "yes", "y", "s", "autorizado"}


def calcular_nitidez_laplaciano(imagen_pil: Image.Image) -> float:
    """Calcula la varianza de un filtro Laplaciano 3x3 sobre escala de grises en NumPy."""
    gris = np.asarray(imagen_pil.convert("L"), dtype=np.float32)
    if gris.shape[0] < 3 or gris.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gris[1:-1, 1:-1]
        + gris[:-2, 1:-1]
        + gris[2:, 1:-1]
        + gris[1:-1, :-2]
        + gris[1:-1, 2:]
    )
    return float(np.var(lap))


def calcular_dhash(imagen_pil: Image.Image, hash_size: int = 8) -> int:
    """Calcula un difference hash (dHash) de 64 bits en PIL + NumPy."""
    gris = imagen_pil.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.BILINEAR
    )
    arr = np.asarray(gris, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    valor = 0
    for b in bits:
        valor = (valor << 1) | int(bool(b))
    return valor


def distancia_hamming(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def calcular_sha256_bytes(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as fh:
        for bloque in iter(lambda: fh.read(65536), b""):
            h.update(bloque)
    return h.hexdigest()


@dataclass
class EntradaManifiesto:
    ruta_video: Path
    id_persona: str
    id_sesion: str
    particion: str
    autorizado: bool
    es_registrado: bool
    notas: str = ""
    div_provisional: bool = False


def leer_manifiesto_videos(ruta_csv: Path, base_dir: Optional[Path] = None) -> List[EntradaManifiesto]:
    """Lee el CSV de entrada con rutas de videos, personas, sesiones y autorización."""
    if not ruta_csv.is_file():
        raise FileNotFoundError(f"No se encontró el manifiesto de videos: {ruta_csv}")

    base = base_dir or Path.cwd()
    entradas: List[EntradaManifiesto] = []
    with ruta_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        lector = csv.DictReader(fh)
        columnas_req = {"ruta_video", "id_persona", "id_sesion", "particion", "autorizado"}
        faltantes = columnas_req - set(lector.fieldnames or [])
        if faltantes:
            raise ValueError(
                f"El manifiesto {ruta_csv} debe incluir las columnas {sorted(columnas_req)}; "
                f"faltan {sorted(faltantes)}."
            )
        for fila in lector:
            ruta_raw = (fila.get("ruta_video") or "").strip()
            if not ruta_raw:
                continue
            ruta_p = Path(ruta_raw)
            if not ruta_p.is_absolute():
                ruta_p = (base / ruta_p).resolve()
            es_reg = es_verdadero(fila.get("es_registrado", "true"))
            entradas.append(
                EntradaManifiesto(
                    ruta_video=ruta_p,
                    id_persona=(fila.get("id_persona") or "").strip(),
                    id_sesion=(fila.get("id_sesion") or "").strip(),
                    particion=(fila.get("particion") or "").strip().lower(),
                    autorizado=es_verdadero(fila.get("autorizado")),
                    es_registrado=es_reg,
                    notas=(fila.get("notas") or "").strip(),
                )
            )
    return entradas


def validar_y_asignar_sesiones(
    entradas: Sequence[EntradaManifiesto],
    permitir_provisional: bool = False,
) -> Dict[str, Any]:
    """Valida autorización, consistencia clip-sesión y separación de sesiones antes de extraer."""
    autorizadas: List[EntradaManifiesto] = []
    omitidas_no_autorizadas: List[Dict[str, str]] = []
    rutas_vistas: Dict[str, str] = {}
    rutas_duplicadas: List[str] = []

    for ent in entradas:
        clave_ruta = str(ent.ruta_video).lower()
        if clave_ruta in rutas_vistas:
            rutas_duplicadas.append(str(ent.ruta_video))
        else:
            rutas_vistas[clave_ruta] = ent.id_sesion

        if not ent.autorizado:
            omitidas_no_autorizadas.append(
                {
                    "ruta_video": str(ent.ruta_video),
                    "id_persona": ent.id_persona,
                    "id_sesion": ent.id_sesion,
                    "motivo": "Sin autorización explícita",
                }
            )
            continue
        autorizadas.append(ent)

    # Si alguna entrada autorizada trae `particion == ""`, asignar por sesión completa
    sin_part_reg: Dict[str, List[str]] = defaultdict(list)
    sin_part_unk: Dict[str, List[str]] = defaultdict(list)
    for ent in autorizadas:
        if ent.particion:
            continue
        if ent.es_registrado:
            if ent.id_sesion not in sin_part_reg[ent.id_persona]:
                sin_part_reg[ent.id_persona].append(ent.id_sesion)
        else:
            if ent.id_sesion not in sin_part_unk[ent.id_persona]:
                sin_part_unk[ent.id_persona].append(ent.id_sesion)

    mapa_auto_reg: Dict[Tuple[str, str], str] = {}
    for persona, sesiones in sin_part_reg.items():
        if len(sesiones) >= 3:
            for idx_s, ses in enumerate(sesiones):
                if idx_s == len(sesiones) - 2:
                    mapa_auto_reg[(persona, ses)] = "val"
                elif idx_s == len(sesiones) - 1:
                    mapa_auto_reg[(persona, ses)] = "test"
                else:
                    mapa_auto_reg[(persona, ses)] = "train"
        else:
            for idx_s, ses in enumerate(sesiones):
                mapa_auto_reg[(persona, ses)] = PARTICIONES_REGISTRADAS[idx_s % len(PARTICIONES_REGISTRADAS)]

    mapa_auto_unk: Dict[Tuple[str, str], str] = {}
    idx_unk_global = 0
    for persona, sesiones in sin_part_unk.items():
        for ses in sesiones:
            mapa_auto_unk[(persona, ses)] = PARTICIONES_DESCONOCIDOS[idx_unk_global % 2]
            idx_unk_global += 1

    for ent in autorizadas:
        if not ent.particion:
            if ent.es_registrado:
                ent.particion = mapa_auto_reg[(ent.id_persona, ent.id_sesion)]
            else:
                ent.particion = mapa_auto_unk[(ent.id_persona, ent.id_sesion)]

        if ent.es_registrado and ent.particion not in PARTICIONES_REGISTRADAS:
            raise ValueError(
                f"Partición inválida '{ent.particion}' para persona registrada '{ent.id_persona}'. "
                f"Use {PARTICIONES_REGISTRADAS}."
            )
        if not ent.es_registrado and ent.particion not in PARTICIONES_DESCONOCIDOS:
            raise ValueError(
                f"Partición inválida '{ent.particion}' para no registrado '{ent.id_persona}'. "
                f"Use {PARTICIONES_DESCONOCIDOS}."
            )

    # Verificar que varios clips de una misma sesión no queden en particiones diferentes
    sesion_a_particion: Dict[Tuple[str, str], str] = {}
    sesiones_por_persona: Dict[str, Dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    sesiones_unicas_por_persona: Dict[str, set[str]] = defaultdict(set)
    desconocidos_por_particion: Dict[str, set[str]] = defaultdict(set)

    for ent in autorizadas:
        clave_sesion = (ent.id_persona, ent.id_sesion)
        prev = sesion_a_particion.get(clave_sesion)
        if prev is not None and prev != ent.particion:
            raise ValueError(
                f"Conflicto de sesión: la sesión '{ent.id_sesion}' de '{ent.id_persona}' "
                f"aparece asignada a '{prev}' y '{ent.particion}'. "
                "Una sesión completa debe ir a una sola partición."
            )
        sesion_a_particion[clave_sesion] = ent.particion
        if ent.es_registrado:
            sesiones_por_persona[ent.id_persona][ent.particion].add(ent.id_sesion)
            sesiones_unicas_por_persona[ent.id_persona].add(ent.id_sesion)
        else:
            desconocidos_por_particion[ent.particion].add(ent.id_persona)

    reporte_personas: Dict[str, Dict[str, Any]] = {}
    errores_bloqueantes: List[str] = []
    advertencias: List[str] = []
    es_provisional = False

    for persona, particiones in sorted(sesiones_por_persona.items()):
        faltantes = [p for p in PARTICIONES_REGISTRADAS if not particiones.get(p)]
        n_sesiones = len(sesiones_unicas_por_persona[persona])
        reporte_personas[persona] = {
            "sesiones_unicas": sorted(sesiones_unicas_por_persona[persona]),
            "n_sesiones_independientes": n_sesiones,
            "particiones": {p: sorted(particiones.get(p, set())) for p in PARTICIONES_REGISTRADAS},
            "particiones_faltantes": faltantes,
        }
        if faltantes or n_sesiones < 3:
            msg = (
                f"La persona '{persona}' solo tiene {n_sesiones} sesión(es) independiente(s); "
                f"faltan particiones: {faltantes}. Se requieren nuevas grabaciones en sesiones distintas."
            )
            if permitir_provisional:
                es_provisional = True
                advertencias.append(f"[DIVISION PROVISIONAL] {msg}")
            else:
                errores_bloqueantes.append(msg)

    for ent in autorizadas:
        if es_provisional and ent.es_registrado and reporte_personas[ent.id_persona]["particiones_faltantes"]:
            ent.div_provisional = True

    if errores_bloqueantes:
        raise ValueError("Validación de sesiones incompleta:\n - " + "\n - ".join(errores_bloqueantes))

    return {
        "entradas_autorizadas": autorizadas,
        "omitidas_no_autorizadas": omitidas_no_autorizadas,
        "rutas_duplicadas": sorted(set(rutas_duplicadas)),
        "reporte_personas": reporte_personas,
        "desconocidos_personas_por_particion": {
            p: sorted(v) for p, v in desconocidos_por_particion.items()
        },
        "es_division_provisional": es_provisional,
        "advertencias": advertencias,
    }


def escribir_manifiesto_asignaciones(
    entradas: Sequence[EntradaManifiesto],
    ruta_salida: Path,
    es_provisional: bool = False,
) -> None:
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    campos = [
        "ruta_video",
        "id_persona",
        "id_sesion",
        "particion",
        "autorizado",
        "es_registrado",
        "division_provisional",
        "notas",
    ]
    with ruta_salida.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=campos)
        escritor.writeheader()
        for ent in entradas:
            escritor.writerow(
                {
                    "ruta_video": str(ent.ruta_video),
                    "id_persona": ent.id_persona,
                    "id_sesion": ent.id_sesion,
                    "particion": ent.particion,
                    "autorizado": str(ent.autorizado).lower(),
                    "es_registrado": str(ent.es_registrado).lower(),
                    "division_provisional": str(ent.div_provisional or es_provisional).lower(),
                    "notas": ent.notas,
                }
            )


def _cargar_vinculos_recortes(ruta_manifiesto_recortes: Optional[Path]) -> Dict[str, Dict[str, str]]:
    vinculos: Dict[str, Dict[str, str]] = {}
    if ruta_manifiesto_recortes is None or not ruta_manifiesto_recortes.is_file():
        return vinculos
    with ruta_manifiesto_recortes.open("r", encoding="utf-8-sig", newline="") as fh:
        for fila in csv.DictReader(fh):
            ruta = (fila.get("ruta_recorte") or "").strip()
            if ruta:
                vinculos[str(Path(ruta)).replace("\\", "/")] = dict(fila)
                vinculos[Path(ruta).name] = dict(fila)
    return vinculos


def generar_mosaico_muestras(
    rutas_por_clase: Dict[str, List[Path]],
    ruta_salida: Path,
    max_por_clase: int = 4,
) -> Optional[Path]:
    """Guarda un mosaico privado con muestras reales para revisión visual."""
    clases = [c for c, r in sorted(rutas_por_clase.items()) if r]
    if not clases:
        return None
    n_filas = len(clases)
    n_cols = max_por_clase
    fig, axes = plt.subplots(n_filas, n_cols, figsize=(3.2 * n_cols, 3.0 * n_filas))
    if n_filas == 1:
        axes = np.expand_dims(axes, axis=0)
    for f_idx, clase in enumerate(clases):
        muestras = rutas_por_clase[clase][:max_por_clase]
        for c_idx in range(n_cols):
            ax = axes[f_idx, c_idx]
            ax.axis("off")
            if c_idx < len(muestras):
                with Image.open(muestras[c_idx]) as im:
                    ax.imshow(im.convert("RGB"))
                ax.set_title(f"{clase}\n{muestras[c_idx].parent.parent.name}", fontsize=8)
    plt.suptitle("Muestras privadas de auditoría por clase", fontsize=12)
    plt.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(ruta_salida, dpi=120)
    plt.close(fig)
    return ruta_salida


def auditar_dataset(
    dir_faces: Path,
    dir_unknowns: Optional[Path] = None,
    ruta_manifiesto_recortes: Optional[Path] = None,
    umbral_nitidez: float = 45.0,
    umbral_hamming: int = 4,
    ruta_muestras_privadas: Optional[Path] = None,
    clases_esperadas: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Ejecuta auditoría completa de conteos, sesiones, duplicados, cercanía perceptual y nitidez."""
    vinculos = _cargar_vinculos_recortes(ruta_manifiesto_recortes)
    conteo: Dict[str, Dict[str, int]] = defaultdict(lambda: {p: 0 for p in PARTICIONES_REGISTRADAS})
    sesiones_por_clase_particion: Dict[str, Dict[str, set[str]]] = defaultdict(
        lambda: {p: set() for p in PARTICIONES_REGISTRADAS}
    )
    sesiones_particiones: Dict[Tuple[str, str], set[str]] = defaultdict(set)
    rutas_por_clase: Dict[str, List[Path]] = defaultdict(list)

    hashes_sha: Dict[str, List[str]] = defaultdict(list)
    dhashes_por_particion: Dict[str, List[Tuple[str, int, str]]] = defaultdict(list)
    borrosas: List[Dict[str, Any]] = []
    posibles_mal_etiquetadas: List[Dict[str, str]] = []
    sin_vinculo_sesion: List[str] = []

    for particion in PARTICIONES_REGISTRADAS:
        p_dir = dir_faces / particion
        if not p_dir.is_dir():
            continue
        for clase_dir in sorted(d for d in p_dir.iterdir() if d.is_dir()):
            clase = clase_dir.name
            for archivo in sorted(clase_dir.iterdir()):
                if not archivo.is_file() or archivo.suffix.lower() not in EXTENSIONES_IMAGEN:
                    continue
                conteo[clase][particion] += 1
                rutas_por_clase[clase].append(archivo)

                clave_rel = str(archivo).replace("\\", "/")
                meta = vinculos.get(clave_rel) or vinculos.get(archivo.name)
                if meta:
                    id_ses = (meta.get("id_sesion") or "desconocida").strip()
                    id_pers_meta = (meta.get("id_persona") or "").strip()
                    sesiones_por_clase_particion[clase][particion].add(id_ses)
                    sesiones_particiones[(clase, id_ses)].add(particion)
                    if id_pers_meta and id_pers_meta != clase:
                        posibles_mal_etiquetadas.append(
                            {"archivo": str(archivo), "carpeta": clase, "manifiesto": id_pers_meta}
                        )
                else:
                    sin_vinculo_sesion.append(str(archivo))

                sha = calcular_sha256_bytes(archivo)
                hashes_sha[sha].append(str(archivo))

                with Image.open(archivo) as im:
                    im_rgb = im.convert("RGB")
                    nitidez = calcular_nitidez_laplaciano(im_rgb)
                    if nitidez < umbral_nitidez:
                        borrosas.append(
                            {
                                "archivo": str(archivo),
                                "clase": clase,
                                "particion": particion,
                                "nitidez": round(nitidez, 2),
                            }
                        )
                    dh = calcular_dhash(im_rgb)
                    dhashes_por_particion[particion].append((str(archivo), dh, clase))

    cruces_sesiones = [
        {"clase": c, "sesion": s, "particiones": sorted(parts)}
        for (c, s), parts in sorted(sesiones_particiones.items())
        if len(parts) > 1
    ]
    duplicados_exactos = [rutas for rutas in hashes_sha.values() if len(rutas) > 1]

    # Cuadros casi idénticos entre particiones distintas de train/val/test
    casi_identicos_entre_particiones: List[Dict[str, Any]] = []
    pares_particiones = [("train", "val"), ("train", "test"), ("val", "test")]
    for p1, p2 in pares_particiones:
        items1 = dhashes_por_particion.get(p1, [])
        items2 = dhashes_por_particion.get(p2, [])
        for r1, h1, c1 in items1:
            for r2, h2, c2 in items2:
                if c1 != c2:
                    continue
                dist = distancia_hamming(h1, h2)
                if dist <= umbral_hamming:
                    casi_identicos_entre_particiones.append(
                        {
                            "clase": c1,
                            "particion_a": p1,
                            "archivo_a": r1,
                            "particion_b": p2,
                            "archivo_b": r2,
                            "distancia_hamming": dist,
                        }
                    )

    clases_presentes = sorted(conteo.keys())
    clases_faltantes = (
        sorted(set(clases_esperadas) - set(clases_presentes)) if clases_esperadas else []
    )

    tabla_clases: List[Dict[str, Any]] = []
    for clase in clases_presentes:
        tr = conteo[clase]["train"]
        va = conteo[clase]["val"]
        te = conteo[clase]["test"]
        tot = tr + va + te
        ses_tot = set().union(*sesiones_por_clase_particion[clase].values())
        tabla_clases.append(
            {
                "id_persona": clase,
                "sesiones_train": len(sesiones_por_clase_particion[clase]["train"]),
                "sesiones_val": len(sesiones_por_clase_particion[clase]["val"]),
                "sesiones_test": len(sesiones_por_clase_particion[clase]["test"]),
                "total_sesiones": len(ses_tot),
                "train": tr,
                "val": va,
                "test": te,
                "total": tot,
                "cumple_minimo_80": tot >= MIN_IMAGENES_POR_PERSONA,
            }
        )

    # Auditar desconocidos
    conteo_unknowns: Dict[str, int] = {p: 0 for p in PARTICIONES_DESCONOCIDOS}
    sesiones_unknowns: Dict[str, set[str]] = {p: set() for p in PARTICIONES_DESCONOCIDOS}
    personas_unknowns: Dict[str, set[str]] = {p: set() for p in PARTICIONES_DESCONOCIDOS}
    if dir_unknowns is not None and dir_unknowns.is_dir():
        for part in PARTICIONES_DESCONOCIDOS:
            p_dir = dir_unknowns / part
            if not p_dir.is_dir():
                continue
            for archivo in sorted(p_dir.rglob("*")):
                if archivo.is_file() and archivo.suffix.lower() in EXTENSIONES_IMAGEN:
                    conteo_unknowns[part] += 1
                    meta = vinculos.get(str(archivo).replace("\\", "/")) or vinculos.get(archivo.name)
                    if meta:
                        sesiones_unknowns[part].add((meta.get("id_sesion") or "desconocida").strip())
                        personas_unknowns[part].add((meta.get("id_persona") or "desconocido").strip())

    cruce_unknowns_personas = sorted(personas_unknowns["calibracion"] & personas_unknowns["prueba"])
    cruce_unknowns_sesiones = sorted(sesiones_unknowns["calibracion"] & sesiones_unknowns["prueba"])
    total_unknowns = sum(conteo_unknowns.values())

    ruta_mosaico = None
    if ruta_muestras_privadas is not None:
        ruta_mosaico_res = generar_mosaico_muestras(rutas_por_clase, ruta_muestras_privadas)
        ruta_mosaico = str(ruta_mosaico_res) if ruta_mosaico_res else None

    return {
        "tabla_clases": tabla_clases,
        "num_clases": len(clases_presentes),
        "cumple_minimo_clases_4": len(clases_presentes) >= MIN_CLASES_REQUERIDAS,
        "clases_faltantes": clases_faltantes,
        "cruces_sesiones": cruces_sesiones,
        "duplicados_exactos": duplicados_exactos,
        "casi_identicos_entre_particiones": casi_identicos_entre_particiones,
        "recortes_borrosos": borrosas,
        "posibles_mal_etiquetadas": posibles_mal_etiquetadas,
        "sin_vinculo_sesion": sin_vinculo_sesion,
        "desconocidos": {
            "calibracion": conteo_unknowns["calibracion"],
            "prueba": conteo_unknowns["prueba"],
            "total": total_unknowns,
            "cumple_minimo_30": total_unknowns >= MIN_DESCONOCIDOS,
            "personas_calibracion": sorted(personas_unknowns["calibracion"]),
            "personas_prueba": sorted(personas_unknowns["prueba"]),
            "cruce_personas": cruce_unknowns_personas,
            "cruce_sesiones": cruce_unknowns_sesiones,
        },
        "ruta_muestras_privadas": ruta_mosaico,
    }


def guardar_reporte_auditoria(reporte: Dict[str, Any], ruta_json: Path) -> None:
    ruta_json.parent.mkdir(parents=True, exist_ok=True)
    with ruta_json.open("w", encoding="utf-8") as fh:
        json.dump(reporte, fh, indent=2, ensure_ascii=False)
