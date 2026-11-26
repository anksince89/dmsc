@echo off
REM One-stop FULL run on CPU. Edit the paths / THREADS below, then run inside demosaic_v4.
REM Close other heavy programs while it runs (timing). Same THREADS for every method.
set KODAK=D:\data\kodak
set MCM=D:\data\mcmaster
set GREEN=checkpoints\REPLACE_23OCT_RUN\best\best.pth
set CHROMA=checkpoints\REPLACE_CHROMA_RUN\best\best.pth
set THREADS=8
set METHODS=GBTF RI MLRI WMLRI RCNN JCNN Ours-G Ours-G+C
REM 1) smoke test on 2 images per dataset (about a minute)
python eval_compare.py --data kodak=%KODAK% mcm=%MCM% --green-ckpt %GREEN% --chroma-ckpt %CHROMA% --methods %METHODS% --device cpu --threads %THREADS% --pad 32 --repeat 2 --limit 2 --out smoke_out || exit /b 1
REM 2) full run: all Kodak + McMaster images, 5 timed repeats, 32 px reflect margin for every method
python eval_compare.py --data kodak=%KODAK% mcm=%MCM% --green-ckpt %GREEN% --chroma-ckpt %CHROMA% --methods %METHODS% --device cpu --threads %THREADS% --pad 32 --repeat 5 --errmaps --out compare_out
echo.
echo Send back: compare_out\summary.csv, compare_out\per_image.csv, compare_out\env.txt
