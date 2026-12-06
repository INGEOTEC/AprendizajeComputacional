#!/usr/bin/env python3
"""Pruebas de la identidad del libro: python3 scripts/test_identidad.py

Comprueban que ``identidad/`` tiene el logo "Frontera" (SVG y derivados) y la
portada "Banda", que los SVG del logo solo usan la paleta y no llevan texto,
que ``cover.png`` es vertical, que ``_quarto.yml`` apunta a un favicon y a un
logo que existen, que la portada del PDF usa el logo en negativo y que la
leyenda de la edición de ``identidad/portada.svg`` coincide con
``CITATION.cff``. También prueban ``scripts/identidad.py --verificar`` sobre
un directorio temporal. Sin red, Quarto ni ``rsvg-convert``; no forma parte
de ``test_command`` ni de CI.
"""
from __future__ import annotations

import json
import re
import shutil
import struct
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import identidad  # noqa: E402
from test_citacion import anio, leer_citacion  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
ID = RAIZ / "identidad"
LOGOS = ["logo.svg", "logo-negativo.svg", "logo-monocromo.svg"]
ARCHIVOS = LOGOS + ["portada.svg", "variantes.svg", "logo.pdf",
                    "logo-negativo.pdf", "logo.png", "favicon.png",
                    "variantes.png", "derivados.json"]
PALETA = {"#17456b", "#e8833a", "#ffffff", "white", "none"}


def tamano_png(ruta: Path) -> tuple[int, int]:
    """Ancho y alto leídos del encabezado IHDR de un PNG."""
    datos = ruta.read_bytes()[:24]
    assert datos[:8] == b"\x89PNG\r\n\x1a\n", f"{ruta} no es PNG"
    return struct.unpack(">II", datos[16:24])


class PruebasIdentidad(unittest.TestCase):
    def test_archivos(self):
        for nombre in ARCHIVOS:
            self.assertTrue((ID / nombre).is_file(), nombre)
        self.assertTrue((RAIZ / "cover.png").is_file())

    def test_logos_paleta_y_sin_texto(self):
        for nombre in LOGOS:
            with self.subTest(nombre=nombre):
                raiz = ET.parse(ID / nombre).getroot()
                etiquetas = {e.tag.split("}")[-1] for e in raiz.iter()}
                self.assertNotIn("text", etiquetas)
                self.assertIn("path", etiquetas)
                self.assertGreaterEqual(
                    sum(1 for e in raiz.iter() if e.tag.endswith("circle")), 6)
                colores = {v.lower() for e in raiz.iter()
                           for k, v in e.attrib.items()
                           if k in ("fill", "stroke")}
                self.assertTrue(colores <= PALETA, colores - PALETA)

    def test_negativo_y_monocromo(self):
        def colores(nombre):
            raiz = ET.parse(ID / nombre).getroot()
            return {v.lower() for e in raiz.iter()
                    for k, v in e.attrib.items() if k in ("fill", "stroke")}
        self.assertEqual(colores("logo.svg"), {"#17456b", "#e8833a", "none"})
        self.assertEqual(colores("logo-negativo.svg"),
                         {"#ffffff", "#e8833a", "none"})
        self.assertEqual(colores("logo-monocromo.svg"), {"#17456b", "none"})

    def test_cover_vertical(self):
        ancho, alto = tamano_png(RAIZ / "cover.png")
        self.assertGreater(alto, ancho)

    def test_favicon_y_logo_en_quarto(self):
        config = yaml.safe_load((RAIZ / "_quarto.yml").read_text(
            encoding="utf-8"))
        libro = config["book"]
        self.assertTrue((RAIZ / libro["favicon"]).is_file())
        self.assertTrue((RAIZ / libro["navbar"]["logo"]).is_file())
        self.assertEqual(libro["cover-image"], "cover.png")

    def test_portada_del_pdf(self):
        tex = (RAIZ / "latex" / "portada.tex").read_text(encoding="utf-8")
        self.assertNotIn("cover.png", tex)
        self.assertIn("identidad/logo-negativo.pdf", tex)
        self.assertIn("17456B", tex)
        self.assertIn("E8833A", tex)

    def test_edicion_en_portada_svg(self):
        cff = leer_citacion()
        svg = (ID / "portada.svg").read_text(encoding="utf-8")
        edicion = f"Edición {cff['preferred-citation']['edition']}, {anio(cff)}"
        self.assertIn(edicion, svg)
        self.assertIn(cff["title"].split()[0], svg)

    def test_registro_al_dia(self):
        self.assertEqual(identidad.problemas(), [])


class PruebasVerificar(unittest.TestCase):
    """``identidad.problemas`` sobre una copia en un directorio temporal."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        shutil.copytree(ID, self.tmp / "identidad")
        shutil.copy(RAIZ / "cover.png", self.tmp / "cover.png")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_copia_al_dia(self):
        self.assertEqual(identidad.problemas(self.tmp), [])

    def test_falta_derivado(self):
        (self.tmp / "identidad" / "favicon.png").unlink()
        self.assertTrue(any("favicon.png" in p
                            for p in identidad.problemas(self.tmp)))

    def test_svg_cambiado(self):
        svg = self.tmp / "identidad" / "logo.svg"
        svg.write_text(svg.read_text(encoding="utf-8") + "\n",
                       encoding="utf-8")
        self.assertTrue(any("logo.svg" in p
                            for p in identidad.problemas(self.tmp)))

    def test_falta_registro(self):
        (self.tmp / "identidad" / "derivados.json").unlink()
        self.assertTrue(any("derivados.json" in p
                            for p in identidad.problemas(self.tmp)))

    def test_registro_es_json(self):
        datos = json.loads((ID / "derivados.json").read_text(encoding="utf-8"))
        self.assertEqual(set(datos), set(identidad.fuentes()))
        for huella in datos.values():
            self.assertRegex(huella, re.compile(r"^[0-9a-f]{32}$"))


if __name__ == "__main__":
    unittest.main()
