#!/usr/bin/env python3
"""Lista los desbordes del margen (``Overfull \\hbox``) de una bitácora de LaTeX.

Uso:
    python3 scripts/check_pdf.py <bitácora.log>             # umbral de 15 pt
    python3 scripts/check_pdf.py <bitácora.log> --umbral 10

La bitácora se obtiene renderizando el PDF fuera de ``_book/`` sin borrar
los archivos intermedios, por ejemplo::

    quarto render --to pdf --output-dir "$TMPDIR/pdf" \\
        -M latex-clean:false -M keep-tex:true

y queda como ``index.log`` en la raíz del proyecto (bórrela al terminar).
Por cada ``Overfull \\hbox`` cuyo exceso supera el umbral, en puntos,
imprime el exceso, las líneas del ``.tex`` que reporta LaTeX y la página
aproximada (la última página que LaTeX había enviado al PDF, más uno).
Sale con código 1 si hay alguno. Los desbordes menores que el umbral no se
notan en la página. No es parte de ``scripts/render.py`` ni de CI, porque
el render normal borra la bitácora.
"""
import argparse
import re
import sys

UMBRAL = 15.0
OVERFULL = re.compile(
    r"Overfull \\hbox \((?P<pt>[\d.]+)pt too wide\)\s*"
    r"(?:in paragraph at lines (?P<a>\d+)--(?P<b>\d+)"
    r"|in alignment at lines (?P<c>\d+)--(?P<d>\d+)"
    r"|detected at line (?P<e>\d+)"
    r"|has occurred while \\output is active)?")
# Cada página enviada al PDF aparece en la bitácora como «[n» seguido de un
# espacio, «]», «{» o «<» (por ejemplo «[12]» o «[13 <./figura.pdf>]»).
PAGINA = re.compile(r"\[(\d+)(?=[\s\]{<])")


def desbordes(texto, umbral=UMBRAL):
    """Regresa [(exceso, líneas, página)] de los desbordes mayores al umbral.

    ``líneas`` es una cadena como ``"120--125"`` o ``"88"`` (vacía si LaTeX no
    la reporta) y ``página`` es la página aproximada o ``None`` si todavía no
    se había enviado ninguna.
    """
    paginas = [(m.start(), int(m.group(1))) for m in PAGINA.finditer(texto)]
    salida = []
    for m in OVERFULL.finditer(texto):
        exceso = float(m.group("pt"))
        if exceso <= umbral:
            continue
        if m.group("a"):
            lineas = f"{m.group('a')}--{m.group('b')}"
        elif m.group("c"):
            lineas = f"{m.group('c')}--{m.group('d')}"
        else:
            lineas = m.group("e") or ""
        previas = [n for pos, n in paginas if pos < m.start()]
        pagina = previas[-1] + 1 if previas else None
        salida.append((exceso, lineas, pagina))
    return salida


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("bitacora", help="archivo .log de LaTeX")
    parser.add_argument("--umbral", type=float, default=UMBRAL,
                        help="exceso mínimo en puntos (por omisión 15)")
    args = parser.parse_args(argv)
    with open(args.bitacora, encoding="utf-8", errors="replace") as archivo:
        texto = archivo.read()
    lista = desbordes(texto, args.umbral)
    for exceso, lineas, pagina in sorted(lista, reverse=True):
        donde = f"líneas {lineas}" if lineas else "líneas ?"
        pag = f"página ~{pagina}" if pagina else "página ?"
        print(f"{exceso:8.2f}pt  {donde:22s} {pag}")
    estado = "ok" if not lista else "desbordes"
    print(f"{estado}: {len(lista)} desbordes de más de "
          f"{args.umbral:g}pt en {args.bitacora}")
    return 1 if lista else 0


if __name__ == "__main__":
    sys.exit(main())
