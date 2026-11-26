#!/usr/bin/env bash
# One-stop FULL run on CPU. Edit the paths / THREADS, then: bash run_all.sh  (inside demosaic_v4)
# Close other heavy programs while it runs (timing). Same THREADS for every method.
set -e
KODAK=/data/kodak; MCM=/data/mcmaster
GREEN=checkpoints/REPLACE_23OCT_RUN/best/best.pth
CHROMA=checkpoints/REPLACE_CHROMA_RUN/best/best.pth
THREADS=8
M="GBTF RI MLRI WMLRI RCNN JCNN Ours-G Ours-G+C"
python eval_compare.py --data kodak=$KODAK mcm=$MCM --green-ckpt $GREEN --chroma-ckpt $CHROMA --methods $M --device cpu --threads $THREADS --pad 32 --repeat 2 --limit 2 --out smoke_out
python eval_compare.py --data kodak=$KODAK mcm=$MCM --green-ckpt $GREEN --chroma-ckpt $CHROMA --methods $M --device cpu --threads $THREADS --pad 32 --repeat 5 --errmaps --out compare_out
echo "Send back: compare_out/summary.csv, compare_out/per_image.csv, compare_out/env.txt"
