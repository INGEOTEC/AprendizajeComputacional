# Scripts de datos

Cada script descarga una fuente oficial y escribe el archivo procesado que usa el
apéndice «Conjunto de Datos» (`capitulos/21ConjuntosDatos.qmd`). Los archivos
procesados **no están en el repositorio**: se publican como assets del release
[`datos-v1`](https://github.com/INGEOTEC/AprendizajeComputacional/releases/tag/datos-v1)
y el apéndice los lee de ahí. Las fichas completas (variables, objetivo, tarea de
aprendizaje) están en el apéndice.

| Archivo | Script | Fuente | Licencia |
|---|---|---|---|
| `enigh_pobreza.csv.gz` | `enigh_pobreza.py` | ENIGH 2022 Nueva Serie, INEGI; línea de pobreza por ingresos de agosto de 2022, CONEVAL | Términos de libre uso de la información del INEGI |
| `envipe_seguridad.csv.gz` | `envipe_seguridad.py` | ENVIPE 2026 (año de referencia 2025), INEGI | Términos de libre uso de la información del INEGI |
| `ensanut_salud.csv.gz` | `ensanut_salud.py` | ENSANUT Continua 2022, Instituto Nacional de Salud Pública | Acceso libre para investigación y docencia, citando al INSP |
| `sep_f911_educacion.csv.gz` | `sep_f911_educacion.py` | Estadística del Formato 911 (educación básica, secundaria, ciclos 2023-2024 y 2024-2025), SEP | CC-BY-4.0 |
| `censo_denue_territorio.csv` | `censo_denue_territorio.py` | Censo de Población y Vivienda 2020 (AGEB urbana de Aguascalientes) y DENUE 05_2026, INEGI | Términos de libre uso de la información del INEGI |
| `legalia_instrumentos.csv` | `legalia_instrumentos.py` | LegalIA, colecciones de la SCJN (leyes, reglamentos, lineamientos y tratados), modelo Qwen3-Embedding-4B | Apache 2.0 |
| `legalia_similitud.csv.gz` | `legalia_instrumentos.py` | LegalIA, matriz de similitud entre instrumentos del Atlas (modelo Qwen3-Embedding-4B) | Apache 2.0 |
| `progresa_inscripcion.csv` | `progresa_inscripcion.py` | Archivo de réplica de Lee y Shaikh (2014), Journal of Applied Econometrics; datos de la evaluación de Progresa, 1997-1999 | Sin licencia declarada; se redistribuye con atribución para docencia |
| `delitos.zip` | (copia) | Corpus Delitos de INGEOTEC, copia sin cambios del release `Datos` de INGEOTEC/Delitos, cifrada con la clave `ingeotec` | La del corpus Delitos |
| `dialectid_es_dev.json.zip` | (copia) | Conjunto de desarrollo en español del proyecto dialectid de INGEOTEC, copia sin cambios del release `data` de INGEOTEC/dialectid, cifrada con la clave `ingeotec` | La del proyecto dialectid |
| `delitos_qwen3_embedding.csv.gz` | `delitos_qwen.py` | Corpus Delitos de INGEOTEC, vectores del modelo Qwen3-Embedding-0.6B | Apache 2.0 (modelo) |
| `delitos_juez.csv.gz` | `delitos_juez.py` | Corpus Delitos de INGEOTEC, etiquetas de los jueces Qwen3.5-0.8B, Qwen3.5-2B y Qwen3.5-4B con tres instrucciones que son el mismo texto con los incisos en distinto orden (reemplazado en `datos-v1` con el issue 153) | Apache 2.0 (modelos) |

## Reglas

- Los archivos no contienen identificadores directos de personas
  (`comun.guardar` lo verifica) y no se muestrean: se publican todos los registros
  que cumplen los filtros de cada script.
- Los scripts son idempotentes y deterministas: correr
  uno dos veces produce exactamente el mismo archivo.
- Las descargas crudas van a un caché fuera del repositorio,
  `~/.cache/aprendizaje-computacional/` (se cambia con `APRENDIZAJE_CACHE`), y los
  archivos procesados a `salida/` dentro del caché (se cambia con
  `APRENDIZAJE_SALIDA`). Nada de esto se commitea.
- Una versión nueva de los datos es un release nuevo (`datos-v2`, ...); `datos-v1`
  no se sobrescribe, porque el apéndice cita cifras calculadas con esos archivos.

## Regenerar

Desde la raíz del repositorio, con las dependencias de `requirements.txt`:

```bash
python scripts/datos/enigh_pobreza.py
python scripts/datos/envipe_seguridad.py
python scripts/datos/ensanut_salud.py
python scripts/datos/sep_f911_educacion.py   # requiere además: pip install curl_cffi
python scripts/datos/censo_denue_territorio.py
python scripts/datos/progresa_inscripcion.py
```

La matriz de instrumentos jurídicos se genera aparte, porque no descarga una fuente
oficial sino que recalcula la matriz del Atlas de
[LegalIA](https://github.com/INGEOTEC/LegalIA) con sus propios scripts:

```bash
python scripts/datos/legalia_instrumentos.py   # requiere un clon de LegalIA y uv
```

Depende de un clon de LegalIA (`--legalia RUTA`, la variable `LEGALIA_REPO` o, por
omisión, `../LegalIA` junto al clon principal de este repositorio; si no existe, lo
clona en el caché) y de [`uv`](https://docs.astral.sh/uv/), con el que corre
`prepare_umap_input.py --unique-names` e `instrument_matrix.py` dentro de LegalIA. Las
dependencias de LegalIA se resuelven en un entorno propio dentro del caché
(`legalia/venv`, vía `UV_PROJECT_ENVIRONMENT`), no en `requirements.txt` ni en el
`.venv` del clon, que `uv sync` dejaría sólo con lo que pide LegalIA;
este script sólo necesita además `pyarrow` para leer `instruments.parquet`. LegalIA no
se modifica: el directorio de trabajo
(`~/.cache/aprendizaje-computacional/legalia/emb-run-atlas-4b`) y los cachés de
vectores y corpus viven en el caché del libro. Antes de escribir los archivos, el
script verifica la matriz contra el atlas público (`atlas-qwen3-4b.json`): mismos
instrumentos en el mismo orden, mismos fragmentos contados y casillas con valor, y
los mismos cinco destinos más fuertes por instrumento; si algo difiere, termina sin
escribir nada. La única diferencia aceptada es un empate en la frontera de la
tolerancia de LegalIA (1e-6 sobre la similitud coseno en float32), que otra biblioteca
de álgebra lineal puede resolver distinto: a lo más cinco instrumentos, con sus
fragmentos contados iguales y ningún peso movido más de medio voto, y el script los
imprime. En la corrida que publicó los archivos (LegalIA `f403872b1`) fue uno, la Ley
Orgánica de Nacional Financiera, con 13 y 8 votos hacia sus dos primeros destinos
contra 12.5 y 8.5 en el atlas.

**Advertencia:** la primera corrida descarga del orden de 1 a 2 GB (vectores del
modelo 4B y los corpus de la SCJN) y tarda alrededor de una hora:
`prepare_umap_input.py` unos 13 minutos e `instrument_matrix.py` de 15 a 40 minutos
con unos 4.3 GB de memoria. Conviene correrlo en segundo plano con la salida a una
bitácora. Los dos pasos son idempotentes (`prepare.done` e
`instrument-matrix/.done`), así que una segunda corrida no recalcula la matriz y
produce archivos idénticos.

Las descargas son de decenas a cientos de MB en total y necesitan red. El script de
la SEP necesita `curl_cffi` porque su servidor rechaza a los clientes que no se
presentan como un navegador; junto con `pyarrow` (ver abajo) es de las pocas
dependencias que no están en `requirements.txt`, y sólo se usa para descargar.
En cambio, `progresa_inscripcion.py` descarga con `agente=None` (sin agente de
navegador), porque el servidor de ZBW responde a los navegadores con una página de
verificación en lugar del archivo.

## Delitos: vectores y modelo como juez (GPU)

`delitos_qwen.py` y `delitos_juez.py` trabajan sobre el corpus
[Delitos](https://ingeotec.github.io/Delitos) de INGEOTEC (1,800 tuits en español con
tres etiquetas humanas cada uno) y necesitan GPU, así que se corren en el cluster
(`headmaster`, partición `compute`). `delitos.py` lee el corpus: baja `delitos.zip` al
caché (la descarga necesita red, en el cluster desde el nodo de acceso) y lo abre en
memoria con la clave `ingeotec`. El zip viene del release `Datos` de
[INGEOTEC/Delitos](https://github.com/INGEOTEC/Delitos), y una copia sin cambios, con
la misma clave, está en `datos-v1`; esa copia es la que leen `delitos.py` y el libro. Los archivos publicados **no llevan el texto ni el
identificador de los tuits**, sólo `particion` (`entrenamiento` o `prueba`) e `indice`
(posición dentro de su archivo, desde 0), por los que el libro los une con el corpus
que lee de la copia de `delitos.zip` en `datos-v1`.

- `delitos_qwen3_embedding.csv.gz`: `particion`, `indice` y `v0` a `v1023`, el estado
  oculto del último segmento de Qwen3-Embedding-0.6B (como en LegalIA, con relleno a la
  izquierda, sin instrucción y sin normalizar). El script comprueba antes de escribir
  que los primeros 8 textos codificados en lote y uno por uno tengan coseno mayor que
  0.999.
- `delitos_juez.csv.gz`: `particion`, `indice`, `modelo` (`qwen3.5-0.8b`,
  `qwen3.5-2b` o `qwen3.5-4b`), `prompt` (1, 2 o 3, la lista `PROMPTS` del script) y
  `etiqueta` (`delito`, `no_delito` o `unk`), 16,200 renglones. Las tres instrucciones
  son el mismo texto con los incisos en distinto orden, como `evaluation_prompts` de
  Chimalli: la 1 es la base, la 2 tiene invertidos los incisos de criterios
  (`no_delito:` antes de `delito:`) y la 3 además el formato de salida
  (`Veredicto: [no_delito o delito]`). Una respuesta que copia ese corchete se etiqueta
  `unk`. El archivo se reemplazó en `datos-v1` con el issue 153; el anterior usaba tres
  redacciones distintas de la regla. Cada juez escribe un parcial `juez-<modelo>.csv`
  en el caché que se reanuda si el trabajo muere; no se guarda el texto generado,
  porque puede citar el tuit. Antes de volver a correr con otras instrucciones hay que
  quitar los parciales y la salida anteriores, porque la reanudación y `--unir` los
  reutilizarían sin avisar.

El disco del cluster es escaso y compartido, así que se descarga **un modelo a la
vez** y se borra en cuanto su archivo está completo, con `modelos_hf.py`. `descargar`
espera a que haya espacio para el modelo más 10 GB y no toca un modelo que ya estaba en
la caché de Hugging Face (puede usarlo otro proyecto); `borrar` sólo borra los modelos
que anotó `descargar` en `modelos_descargados.txt` y limpia también el almacén
`~/.cache/huggingface/hub/blobs/`. Los trabajos se envían con `enviar_gpu.sh`, siempre
con la bitácora **fuera del repositorio**:

```bash
python3 scripts/datos/delitos.py                       # baja el corpus (nodo de acceso)
mkdir -p ~/.cache/aprendizaje-computacional/slurm
SLURM_LOG="$HOME/.cache/aprendizaje-computacional/slurm/%x-%j.out"

python3 scripts/datos/modelos_hf.py descargar Qwen/Qwen3-Embedding-0.6B
sbatch --parsable --output "$SLURM_LOG" scripts/datos/enviar_gpu.sh scripts/datos/delitos_qwen.py
python3 scripts/datos/modelos_hf.py borrar Qwen/Qwen3-Embedding-0.6B   # al terminar

python3 scripts/datos/modelos_hf.py descargar Qwen/Qwen3.5-0.8B
sbatch --parsable --output "$SLURM_LOG" scripts/datos/enviar_gpu.sh \
  scripts/datos/delitos_juez.py --modelo Qwen/Qwen3.5-0.8B --lote 256
python3 scripts/datos/modelos_hf.py borrar Qwen/Qwen3.5-0.8B           # al terminar
# igual con Qwen/Qwen3.5-2B (--lote 256) y Qwen/Qwen3.5-4B (--lote 128)

python3 scripts/datos/delitos_juez.py --unir        # junta los tres parciales
python3 scripts/datos/delitos_juez.py --verificar   # tabla de verificación
python3 scripts/datos/modelos_hf.py                 # estado: marca, caché y disco
```

`delitos_juez.py --limite 32` es una prueba corta que escribe aparte e imprime las
respuestas crudas en la bitácora; sirve para revisar la extracción del veredicto. En la
corrida que publicó los archivos (A100), los vectores tardaron segundos y cada juez
minutos. Las bitácoras pueden citar tuits, así que se borran después de publicar.

## Publicar

Los archivos procesados quedan en `~/.cache/aprendizaje-computacional/salida/`. Para
una versión nueva:

```bash
gh release create datos-v2 --target develop --title "Datos de política pública v2" \
  --notes "..." ~/.cache/aprendizaje-computacional/salida/*
```

y se actualiza la constante con la URL base del release en
`capitulos/21ConjuntosDatos.qmd`. Para corregir un asset de un release ya publicado
se usa `gh release upload <tag> <archivo> --clobber`, sólo si las cifras del apéndice
no cambian.

Agregar un archivo nuevo a un release existente (`gh release upload <tag> <archivo>`,
sin `--clobber`) no lo sobrescribe: así se agregaron a `datos-v1` los dos archivos de
LegalIA, sin tocar los cinco anteriores.
