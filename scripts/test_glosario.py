#!/usr/bin/env python3
"""El glosario español-inglés (``capitulos/23Glosario.qmd``) está completo.

El apéndice es una tabla de tres columnas (término, equivalente en inglés y
sección donde se define) sin código, así que no pasa por ``_freeze/`` y
nada más cuida su consistencia. Esta prueba lee la tabla y comprueba que
tiene al menos ``MIN_FILAS`` filas, que están en orden alfabético sin
distinguir acentos ni mayúsculas, que no hay términos repetidos, que
ninguna celda está vacía y que cada ``@sec-...`` citado existe como
``{#sec-...}`` en algún ``.qmd`` de ``capitulos/`` o en ``index.qmd``.
Solo usa la biblioteca estándar, sin red ni Quarto::

    python3 scripts/test_glosario.py
"""
import re
import unicodedata
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
GLOSARIO = RAIZ / "capitulos" / "23Glosario.qmd"
MIN_FILAS = 60
ENCABEZADO = ["Término", "En inglés", "Dónde se define"]
REFERENCIA = re.compile(r"@(sec-[A-Za-z0-9_-]+)")
ANCLA = re.compile(r"\{#(sec-[A-Za-z0-9_-]+)")


def clave(texto):
    """Llave de orden: sin acentos y sin distinguir mayúsculas."""
    texto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in texto
                   if unicodedata.category(c) != "Mn").casefold()


def tabla(texto):
    """Regresa (encabezado, filas) de la primera tabla del texto."""
    renglones = [linea.strip() for linea in texto.splitlines()
                 if linea.strip().startswith("|")]
    celdas = [[c.strip() for c in r.strip("|").split("|")]
              for r in renglones]
    separador = [all(re.fullmatch(r":?-+:?", c) for c in fila)
                 for fila in celdas]
    encabezado = celdas[0] if celdas else []
    filas = [fila for fila, sep in zip(celdas[1:], separador[1:])
             if not sep]
    return encabezado, filas


def anclas():
    """Anclas ``sec-`` definidas en ``capitulos/*.qmd`` e ``index.qmd``."""
    archivos = sorted((RAIZ / "capitulos").glob("*.qmd"))
    archivos.append(RAIZ / "index.qmd")
    return {m for archivo in archivos
            for m in ANCLA.findall(archivo.read_text(encoding="utf-8"))}


def desordenados(terminos):
    """Pares consecutivos que no están en orden alfabético."""
    return [(a, b) for a, b in zip(terminos, terminos[1:])
            if clave(a) > clave(b)]


def repetidos(terminos):
    """Términos que aparecen más de una vez (según ``clave``)."""
    vistos, salida = set(), []
    for termino in terminos:
        if clave(termino) in vistos:
            salida.append(termino)
        vistos.add(clave(termino))
    return salida


class PruebasGlosario(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        texto = GLOSARIO.read_text(encoding="utf-8")
        cls.texto = texto
        cls.encabezado, cls.filas = tabla(texto)
        cls.terminos = [fila[0] for fila in cls.filas]

    def test_titulo_y_pie(self):
        self.assertTrue(self.texto.startswith("# Glosario {#sec-glosario}"))
        self.assertIn("{#tbl-glosario}", self.texto)
        self.assertNotIn("```", self.texto)

    def test_encabezado(self):
        self.assertEqual(self.encabezado, ENCABEZADO)

    def test_numero_de_filas(self):
        self.assertGreaterEqual(len(self.filas), MIN_FILAS)

    def test_tres_celdas_no_vacias(self):
        for fila in self.filas:
            self.assertEqual(len(fila), 3, fila)
            self.assertTrue(all(fila), fila)

    def test_orden_alfabetico(self):
        self.assertEqual(desordenados(self.terminos), [])

    def test_sin_repetidos(self):
        self.assertEqual(repetidos(self.terminos), [])

    def test_ingles_en_cursiva(self):
        for fila in self.filas:
            self.assertRegex(fila[1], r"^\*[^*]+\*$", fila)

    def test_referencias_existen(self):
        definidas = anclas()
        for fila in self.filas:
            citadas = REFERENCIA.findall(fila[2])
            self.assertTrue(citadas, fila)
            for ancla in citadas:
                self.assertIn(ancla, definidas, fila)

    def test_funciones_auxiliares(self):
        self.assertEqual(desordenados(["Árbol", "Bosque", "época"]), [])
        self.assertEqual(desordenados(["Bosque", "Árbol"]),
                         [("Bosque", "Árbol")])
        self.assertEqual(repetidos(["Índice", "indice", "Kernel"]),
                         ["indice"])
        _, filas = tabla("| A | B |\n|---|---|\n| x | y |\n")
        self.assertEqual(filas, [["x", "y"]])


if __name__ == "__main__":
    unittest.main()
