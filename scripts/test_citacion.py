#!/usr/bin/env python3
"""``CITATION.cff`` y la sección "Cómo citar" del prefacio dicen lo mismo.

El libro se cita con ``CITATION.cff`` (lo lee GitHub para el botón "Cite
this repository") y con la entrada de BibTeX de la sección "Cómo citar" de
``index.qmd``. Las pruebas comprueban que el archivo tiene los campos
necesarios y que su versión y su año aparecen en esa sección, de manera que
una edición nueva no actualice uno y olvide el otro. También comprueban que
la página legal del PDF (``latex/portada.tex``) repite esos datos. Sin red
ni Quarto::

    python3 scripts/test_citacion.py
"""
import re
import unittest
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parent.parent


def leer_citacion():
    """Contenido de ``CITATION.cff`` como diccionario."""
    return yaml.safe_load((RAIZ / "CITATION.cff").read_text(encoding="utf-8"))


def seccion(texto, titulo):
    """Texto de la sección ``## titulo`` hasta la siguiente ``## ``."""
    m = re.search(r"^## " + re.escape(titulo) + r"[^\n]*\n(.*?)(?=^## |\Z)",
                  texto, re.S | re.M)
    return m.group(1) if m else None


def anio(citacion):
    """Año de la cita preferida, o el de ``date-released`` si no lo tiene."""
    pref = citacion.get("preferred-citation", {})
    if "year" in pref:
        return str(pref["year"])
    return str(citacion["date-released"])[:4]


class PruebasCitacion(unittest.TestCase):
    def setUp(self):
        self.cff = leer_citacion()
        self.como_citar = seccion(
            (RAIZ / "index.qmd").read_text(encoding="utf-8"), "Cómo citar")

    def test_campos(self):
        for campo in ("cff-version", "title", "version", "authors",
                      "preferred-citation"):
            self.assertIn(campo, self.cff)
        self.assertTrue(self.cff["authors"])
        pref = self.cff["preferred-citation"]
        self.assertEqual(pref["type"], "book")
        self.assertEqual(pref["title"], self.cff["title"])

    def test_seccion_existe(self):
        self.assertIsNotNone(self.como_citar)
        self.assertIn("```bibtex", self.como_citar)

    def test_version_y_anio_en_prefacio(self):
        version = str(self.cff["version"])
        self.assertIn(version, self.como_citar)
        self.assertIn(str(self.cff["preferred-citation"]["edition"]),
                      self.como_citar)
        self.assertRegex(self.como_citar,
                         r"year\s*=\s*\{" + anio(self.cff) + r"\}")

    def test_anio_coherente(self):
        self.assertEqual(anio(self.cff),
                         str(self.cff["date-released"])[:4])

    def test_pagina_legal_del_pdf(self):
        # La página legal del PDF (latex/portada.tex) repite la edición, la
        # versión y el año de CITATION.cff.
        legal = (RAIZ / "latex" / "portada.tex").read_text(encoding="utf-8")
        pref = self.cff["preferred-citation"]
        self.assertIn(f"Edición {pref['edition']}, {anio(self.cff)}", legal)
        self.assertIn(str(self.cff["version"]), legal)
        self.assertIn(f"({anio(self.cff)})", legal)
        self.assertIn(str(self.cff["url"]), legal)
        self.assertIn(str(self.cff["repository-code"]), legal)
        self.assertIn("CC BY-SA 4.0", legal)

    def test_seccion_ausente(self):
        self.assertIsNone(seccion("## Licencia\n\ntexto\n", "Cómo citar"))


if __name__ == "__main__":
    unittest.main()
