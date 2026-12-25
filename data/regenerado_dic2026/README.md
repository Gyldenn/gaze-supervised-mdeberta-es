# train.json regenerado (2026-12-11)

`data/train.json.gz` de esta copia local es una versión de abril (79 145 ventanas de los
20 cuentos, incluidos los de validación y test). El `train.json` con el que se entrenaron
exp2–exp7 (86 100 ventanas, 18 cuentos) sólo estaba en la máquina "oficina".

Este `train.json.gz` se regeneró con el código actual:

    python scripts/preprocess.py --output_path <tmp>/processed_scanpaths.json
    python scripts/split_data.py --data_path <tmp>/processed_scanpaths.json --output_dir <tmp>/

Resultado: 98 944 muestras → train 86 100 (18 cuentos), val 6 262 (El almohadón de plumas),
test 6 582 (Wakefield). `val.json` y `test.json` regenerados contienen exactamente las mismas
muestras que `data/val.json` y `data/test.json` (los de mayo, usados por exp2–exp7), pero en
otro orden: el preprocesamiento actual ordena sujetos y archivos alfabéticamente y el de mayo
no. Por lo tanto el train regenerado tiene, con alta probabilidad, las mismas muestras que el
original, pero no el mismo orden; el orden de los datos durante el entrenamiento no coincide
con el de exp3. Si se dispone del `data/train.json` de oficina, usar ése.
