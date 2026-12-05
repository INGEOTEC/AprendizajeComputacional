#!/usr/bin/env python3
"""Pruebas de ``scripts/check_pdf.py`` con fragmentos de bitácora de LaTeX.

Sin red, Quarto ni LaTeX::

    python3 scripts/test_pdf.py
"""
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_pdf  # noqa: E402

BITACORA = r"""This is pdfTeX, Version 3.141592653-2.6-1.40.26 (TeX Live 2024)
(./index.tex
Overfull \hbox (3.5pt too wide) in paragraph at lines 10--12
[]\T1/lmr/m/n/10 texto corto
[1] [2

]
Overfull \hbox (42.17325pt too wide) in paragraph at lines 120--125
[]\T1/lmr/m/n/10 una tabla muy ancha
[3] [4 <./capitulos/fig.pdf>]
Overfull \hbox (18.0pt too wide) detected at line 300
[]
Overfull \hbox (25.25pt too wide) in alignment at lines 400--410
[]
Overfull \vbox (30.0pt too high) has occurred while \output is active
[5]
"""


class PruebasCheckPdf(unittest.TestCase):
    def test_desbordes_sobre_umbral(self):
        lista = check_pdf.desbordes(BITACORA)
        self.assertEqual(lista, [(42.17325, "120--125", 3),
                                 (18.0, "300", 5),
                                 (25.25, "400--410", 5)])

    def test_umbral(self):
        self.assertEqual(len(check_pdf.desbordes(BITACORA, umbral=20)), 2)
        self.assertEqual(len(check_pdf.desbordes(BITACORA, umbral=1)), 4)
        self.assertEqual(check_pdf.desbordes(BITACORA, umbral=100), [])

    def test_ignora_vbox(self):
        lista = check_pdf.desbordes(BITACORA, umbral=0)
        self.assertNotIn(30.0, [e for e, _, _ in lista])

    def test_sin_pagina_previa(self):
        texto = "Overfull \\hbox (20.0pt too wide) in paragraph at lines 1--2\n"
        self.assertEqual(check_pdf.desbordes(texto), [(20.0, "1--2", None)])

    def test_sin_lineas(self):
        texto = ("[7]\nOverfull \\hbox (16.0pt too wide) has occurred while "
                 "\\output is active\n")
        self.assertEqual(check_pdf.desbordes(texto), [(16.0, "", 8)])

    def _main(self, texto, *args):
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False,
                                         encoding="utf-8") as archivo:
            archivo.write(texto)
        salida = io.StringIO()
        try:
            with redirect_stdout(salida):
                codigo = check_pdf.main([archivo.name, *args])
        finally:
            os.unlink(archivo.name)
        return codigo, salida.getvalue()

    def test_main_con_desbordes(self):
        codigo, salida = self._main(BITACORA)
        self.assertEqual(codigo, 1)
        self.assertIn("42.17pt", salida)
        self.assertIn("líneas 120--125", salida)
        self.assertIn("página ~3", salida)
        # El mayor exceso se lista primero.
        self.assertLess(salida.index("42.17"), salida.index("25.25"))

    def test_main_sin_desbordes(self):
        codigo, salida = self._main(BITACORA, "--umbral", "50")
        self.assertEqual(codigo, 0)
        self.assertIn("ok: 0 desbordes", salida)


if __name__ == "__main__":
    unittest.main()
