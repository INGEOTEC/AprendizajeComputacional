#!/usr/bin/env python3
"""Genera los derivados de la identidad del libro a partir de los SVG.

La fuente de la identidad (el logo "Frontera" y la portada "Banda") son los
SVG de ``identidad/``. Este script produce con ``rsvg-convert`` los PNG y PDF
que usan el sitio y el PDF del libro, y guarda en ``identidad/derivados.json``
el md5 de cada SVG del que salieron. Los derivados se versionan porque el
flujo de publicación no tiene Python ni conversores de imagen::

    python3 scripts/identidad.py              # regenera todos los derivados
    python3 scripts/identidad.py --verificar  # no escribe; sale con 1 si falta
                                              # un derivado o un SVG cambió

No forma parte de ``test_command`` ni de CI.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
IDENTIDAD = RAIZ / "identidad"
REGISTRO = IDENTIDAD / "derivados.json"

# (fuente, derivado, formato, ancho en píxeles o None para el tamaño natural)
DERIVADOS = [
    ("identidad/logo.svg", "identidad/logo.pdf", "pdf", None),
    ("identidad/logo-negativo.svg", "identidad/logo-negativo.pdf", "pdf", None),
    ("identidad/logo.svg", "identidad/logo.png", "png", 512),
    ("identidad/logo.svg", "identidad/favicon.png", "png", 64),
    ("identidad/variantes.svg", "identidad/variantes.png", "png", None),
    ("identidad/portada.svg", "cover.png", "png", None),
]


def md5(ruta: Path) -> str:
    return hashlib.md5(ruta.read_bytes()).hexdigest()


def fuentes() -> list[str]:
    """SVG de los que sale algún derivado, sin repetir y en orden."""
    return list(dict.fromkeys(f for f, _, _, _ in DERIVADOS))


def huellas(raiz: Path = RAIZ) -> dict[str, str]:
    return {f: md5(raiz / f) for f in fuentes()}


def problemas(raiz: Path = RAIZ) -> list[str]:
    """Lista de motivos por los que los derivados no están al día."""
    salida = []
    for _, derivado, _, _ in DERIVADOS:
        if not (raiz / derivado).is_file():
            salida.append(f"falta el derivado {derivado}")
    registro = raiz / REGISTRO.relative_to(RAIZ)
    if not registro.is_file():
        salida.append(f"falta {registro.relative_to(raiz)}")
        return salida
    guardado = json.loads(registro.read_text(encoding="utf-8"))
    for fuente, huella in huellas(raiz).items():
        if guardado.get(fuente) != huella:
            salida.append(f"{fuente} cambió desde que se generaron sus derivados")
    return salida


def generar(raiz: Path = RAIZ) -> None:
    rsvg = shutil.which("rsvg-convert")
    if rsvg is None:
        sys.exit("No se encontró rsvg-convert. Instálalo (por ejemplo "
                 "`brew install librsvg` o `apt install librsvg2-bin`) y "
                 "vuelve a correr este script.")
    for fuente, derivado, formato, ancho in DERIVADOS:
        orden = [rsvg, "-f", formato, "-o", str(raiz / derivado)]
        if ancho is not None:
            orden += ["-w", str(ancho), "-h", str(ancho)]
        orden.append(str(raiz / fuente))
        subprocess.run(orden, check=True)
        print(f"{fuente} -> {derivado}")
    registro = raiz / REGISTRO.relative_to(RAIZ)
    registro.write_text(json.dumps(huellas(raiz), indent=2, ensure_ascii=False)
                        + "\n", encoding="utf-8")
    print(f"registro: {registro.relative_to(raiz)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verificar", action="store_true",
                        help="no escribe nada; sale con 1 si algo no está al día")
    args = parser.parse_args(argv)
    if args.verificar:
        lista = problemas()
        for p in lista:
            print(p)
        if lista:
            print("Corre `python3 scripts/identidad.py` para regenerarlos.")
            return 1
        print("ok: los derivados de identidad/ están al día")
        return 0
    generar()
    return 0


if __name__ == "__main__":
    sys.exit(main())
