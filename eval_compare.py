"""
One script for the comparison tables, figures and run-time numbers of the paper.  Run it on your own PC.

  python eval_compare.py --data kodak=D:/data/kodak mcm=D:/data/mcmaster \
        --green-ckpt checkpoints/<23-Oct run>/best/best.pth --chroma-ckpt checkpoints/<chroma run>/best/best.pth \
        --device cuda --out compare_out

Methods (default: all that can be built; one that cannot is skipped with a warning)
  classical : GBTF, RI, MLRI, WMLRI   (ri_torch.py)
  external  : ARI, RCNN, JCNN, UNet++ L1, UNet++ L2, UNet++ L3   (you fill external_methods.py)
  proposed  : Ours-G (green network + classical GBTF R/B), Ours-G+C (+ chroma corrector)
Pick a subset with  --methods GBTF RI "UNet++ L2" Ours-G+C

For every image of every dataset: the mosaic is simulated RGGB from the ground truth, each method runs on the whole image
(padded to a multiple of 4, or tiled with --tile for the proposed nets), the output is clamped and rounded to 8 bit, saved as
PNG and scored.  Outputs in --out:
  per_image.csv        method, dataset, image, cpsnr, cpsnr_cN, psnr_r/g/b, ms
  summary.csv          per method and dataset: mean CPSNR (full image and with --crop px border removed), R/G/B PSNR,
                       ms per image, ms per megapixel, params, device
  results_compare.csv  same numbers in make_plots.py's results.csv columns
  <dataset>/images/<method>/<image>.png
  figures/             comparison crops (auto: hardest window of GBTF), see --auto-crops / --crops / --errmaps
Timing: one untimed warm-up call per method, then each image timed --repeat times (median) on the bare image; the scored output\nis computed from a reflect-padded copy (--pad, default 32 px for every method) so all methods get the same border context.
Run time is for the demosaic call only, on --device, with the exact model and input size; it is not a latency on an NPU.
Re-draw figures only (no inference):  python eval_compare.py --data ... --figures-only --crops kodak/kodim19@120,80,48
"""
import argparse
import csv
import os
import statistics
import time
import numpy as np
import torch
import torch.nn.functional as F

from config import CFG
import utils
import ri_torch as rit
import compare_viz as cv

ALL = ["GBTF", "RI", "ARI", "MLRI", "WMLRI", "RCNN", "JCNN", "UNet++ L1", "UNet++ L2", "UNet++ L3", "Ours-G", "Ours-G+C"]


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def build_methods(args, device):
    """out: {name: (fn, params or None)} for every requested method that could be built."""
    pat, sig = CFG["pattern"], CFG["sigma"]
    out = {}
    for alg in ("GBTF", "RI", "MLRI", "WMLRI"):
        if alg in args.methods:
            out[alg] = (lambda Q, a=alg: rit.demosaic_RI(Q * 255.0, pat, sig, a) / 255.0, 0)
    ext = [m for m in args.methods if m in ("ARI", "RCNN", "JCNN", "UNet++ L1", "UNet++ L2", "UNet++ L3")]
    if ext:
        try:
            import external_methods
            reg = external_methods.register(device, args)
        except Exception as e:
            print(f"[skip external methods] {type(e).__name__}: {e}")
            reg = {}
        for name in ext:
            if name not in reg:
                print(f"[skip {name}] not registered in external_methods.py")
                continue
            r = reg[name]
            fn, p = (r["fn"], r.get("params")) if isinstance(r, dict) else (r, None)
            out[name] = (fn, p)
    prop = [m for m in args.methods if m in ("Ours-G", "Ours-G+C")]
    if prop:
        from network import build_model, load_weights
        from validate import run_name, tiled_infer
        cfg = dict(CFG)
        cfg["rb_algorithm"] = "GBTF"                          # green network + classical GBTF R/B (the 23-Oct model)
        path = args.green_ckpt or os.path.join(cfg["ckpt_dir"], run_name(cfg), "best", "best.pth")
        try:
            net = build_model(cfg).to(device).eval()
            load_weights(net, torch.load(path, map_location=device, weights_only=False)["model"])
            for p in net.parameters():
                p.requires_grad_(False)
        except Exception as e:
            print(f"[skip Ours-*] green checkpoint {path}: {type(e).__name__}: {e}")
            return out
        print(f"green checkpoint: {path}")
        tile = (lambda f: (lambda Q: tiled_infer(f, Q, cfg["tile_size"], cfg["tile_overlap"]))) if args.tile else (lambda f: f)
        g_fn = tile(lambda q: net(q, with_rgb=True))
        if "Ours-G" in prop:
            out["Ours-G"] = (g_fn, n_params(net))
        if "Ours-G+C" in prop:
            if not args.chroma_ckpt:
                print("[skip Ours-G+C] pass --chroma-ckpt")
            else:
                from chroma_corrector import build_corrector, run_full
                ck = torch.load(args.chroma_ckpt, map_location=device, weights_only=False)
                ch = build_corrector(ck["cfg"]).to(device).eval()
                ch.load_state_dict(ck["model"])
                for p in ch.parameters():
                    p.requires_grad_(False)
                print(f"chroma checkpoint: {args.chroma_ckpt}")
                out["Ours-G+C"] = (lambda Q: run_full(ch, g_fn(Q), Q), n_params(net) + n_params(ch))
    return {k: out[k] for k in args.methods if k in out}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def run_one(fn, Q, device, repeat, pad=0):
    """
    Q (1,1,H,W). Pads to a multiple of 4 (replicate, bottom/right).
    Timing: `repeat` runs on that bare image (median ms) = the cost of the method on the image itself.
    Output: if pad > 0 the image is reflect-padded by `pad` px on every side (even pad keeps the RGGB phase) so every method sees
    the same border context, and the result is cropped back; the padded run is not timed.
    out: (rgb tensor (1,3,H,W), median ms).
    """
    H, W = Q.shape[-2:]
    ph, pw = (-H) % 4, (-W) % 4
    Qp = F.pad(Q, (0, pw, 0, ph), mode="replicate") if (ph or pw) else Q
    ts, o = [], None
    for _ in range(repeat):
        sync(device)
        t0 = time.perf_counter()
        o = fn(Qp)
        sync(device)
        ts.append((time.perf_counter() - t0) * 1000.0)
    if pad:
        assert pad % 2 == 0, "--pad must be even (keeps the Bayer phase)"
        o = fn(F.pad(Qp, (pad, pad, pad, pad), mode="reflect"))[..., pad:-pad, pad:-pad]
    return o[..., :H, :W], statistics.median(ts)


def parse_data(items):
    d = {}
    for it in items:
        k, _, v = it.partition("=")
        assert v, f"--data entries look like name=folder, got {it!r}"
        d[k] = v
    return d


def sname(m):
    return m.replace("+", "p").replace(" ", "_")


def evaluate(args, device):
    data = parse_data(args.data)
    methods = build_methods(args, device)
    assert methods, "no method could be built"
    print("methods:", ", ".join(methods))
    pat = CFG["pattern"]
    per, summ = [], []
    for ds, folder in data.items():
        files = utils.list_images(folder)
        assert files, f"no images in {folder}"
        if args.limit:
            files = files[:args.limit]
        print(f"\n[{ds}] {len(files)} images")
        # warm-up (not timed, not scored) on the first image
        w = utils.to_tensor01(utils.load_rgb(files[0])).unsqueeze(0).to(device)
        Qw = utils.raw_from_rgb(w, pat)
        for name, (fn, _) in methods.items():
            try:
                run_one(fn, Qw, device, 1, args.pad)
            except Exception as e:                      # NotImplementedError = stub not filled in; anything else = real error, shown
                evaluate.dead = getattr(evaluate, "dead", set()) | {name}
                print(f"[skip {name}] {type(e).__name__}: {e}")
        methods = {k: v for k, v in methods.items() if k not in getattr(evaluate, "dead", set())}
        acc = {m: [] for m in methods}
        for fp in files:
            base = os.path.splitext(os.path.basename(fp))[0]
            gt8 = utils.load_rgb(fp)
            rgb = utils.to_tensor01(gt8).unsqueeze(0).to(device)
            Q = utils.raw_from_rgb(rgb, pat)
            for name, (fn, _) in methods.items():
                try:
                    o, ms = run_one(fn, Q, device, args.repeat, args.pad)
                except NotImplementedError as e:
                    evaluate.dead = getattr(evaluate, "dead", set()) | {name}
                    print(f"[skip {name}] {e}")
                    continue
                o8 = (o.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
                d = os.path.join(args.out, ds, "images", sname(name))
                os.makedirs(d, exist_ok=True)
                from PIL import Image
                Image.fromarray(o8).save(os.path.join(d, base + ".png"))
                a, c = cv.psnr_u8(o8, gt8), cv.psnr_u8(o8, gt8, args.crop)
                row = {"method": name, "dataset": ds, "image": base, "cpsnr": a["cpsnr"], f"cpsnr_c{args.crop}": c["cpsnr"],
                       "psnr_r": a["r"], "psnr_g": a["g"], "psnr_b": a["b"], "ms": ms}
                per.append(row)
                acc[name].append(row)
            print("  " + base + "  " + "  ".join(f"{n} {acc[n][-1]['cpsnr']:.2f}" for n in methods if acc[n]))
        mp = np.mean([np.prod(utils.load_rgb(f).shape[:2]) for f in files]) / 1e6
        for name, rows in acc.items():
            if not rows:
                continue
            mean = lambda k: float(np.mean([r[k] for r in rows]))
            ms = mean("ms")
            summ.append({"method": name, "dataset": ds, "n": len(rows), "cpsnr": mean("cpsnr"),
                         f"cpsnr_c{args.crop}": mean(f"cpsnr_c{args.crop}"), "psnr_r": mean("psnr_r"), "psnr_g": mean("psnr_g"),
                         "psnr_b": mean("psnr_b"), "ms_per_img": ms, "ms_per_mpix": ms / mp,
                         "params": methods[name][1] if methods[name][1] is not None else "", "device": str(device)})
    write(args.out, "per_image.csv", per)
    write(args.out, "summary.csv", summ)
    write(args.out, "results_compare.csv", [{"method": s["method"], "dataset": s["dataset"], "cpsnr": s["cpsnr"],
                                             "psnr_g": s["psnr_g"], "psnr_r": s["psnr_r"], "psnr_b": s["psnr_b"],
                                             "params": s["params"], "macs_px": ""} for s in summ])
    print("\n" + f"{'method':12s}{'dataset':9s}{'CPSNR':>8s}{'c'+str(args.crop):>8s}{'R':>8s}{'G':>8s}{'B':>8s}{'ms/img':>9s}{'params':>10s}")
    for s in summ:
        print(f"{s['method']:12s}{s['dataset']:9s}{s['cpsnr']:8.3f}{s['cpsnr_c'+str(args.crop)]:8.3f}{s['psnr_r']:8.3f}"
              f"{s['psnr_g']:8.3f}{s['psnr_b']:8.3f}{s['ms_per_img']:9.1f}{str(s['params']):>10s}")


def write_env(args, device):
    """Hardware / software line for the paper's timing footnote."""
    import platform
    import sys
    os.makedirs(args.out, exist_ok=True)
    info = [f"python {sys.version.split()[0]}", f"torch {torch.__version__}", f"platform {platform.platform()}",
            f"processor {platform.processor()}", f"logical cpus {os.cpu_count()}",
            f"torch threads {torch.get_num_threads()}", f"device {device}", f"pad {args.pad}", f"repeat {args.repeat}",
            f"args {vars(args)}"]
    if device.type == "cuda":
        info.append(f"gpu {torch.cuda.get_device_name(0)}")
    open(os.path.join(args.out, "env.txt"), "w", encoding="utf-8").write("\n".join(info))
    print("\n".join(info[:7]))


def write(out, name, rows):
    if not rows:
        return
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def figures(args):
    """Reads the saved PNGs (no inference). --crops 'dataset/image@x,y,size' (several allowed) or --auto-crops K per dataset."""
    data = parse_data(args.data)
    jobs = []
    for spec in args.crops or []:
        left, _, box = spec.partition("@")
        ds, _, im = left.partition("/")
        x, y, s = (int(v) for v in box.split(","))
        jobs.append((ds, im, (x, y, s)))
    if args.auto_crops:
        for ds, folder in data.items():
            ref = "GBTF"
            scored = []
            for fp in utils.list_images(folder):
                im = os.path.splitext(os.path.basename(fp))[0]
                p = os.path.join(args.out, ds, "images", sname(ref), im + ".png")
                if not os.path.exists(p):
                    continue
                gt = cv.load_u8(fp)
                e = ((cv.load_u8(p).astype(np.float64) - gt) ** 2).mean(-1)
                x, y = cv.pick_window(e, args.win)
                scored.append((e[y:y + args.win, x:x + args.win].mean(), im, (x, y, args.win)))
            for _, im, box in sorted(scored, reverse=True)[:args.auto_crops]:
                jobs.append((ds, im, box))
    for ds, im, box in jobs:
        folder = data[ds]
        fp = next(p for p in utils.list_images(folder) if os.path.splitext(os.path.basename(p))[0] == im)
        gt = cv.load_u8(fp)
        outs = {}
        for m in args.methods:
            p = os.path.join(args.out, ds, "images", sname(m), im + ".png")
            if os.path.exists(p):
                outs[m] = cv.load_u8(p)
        tag = f"{ds}_{im}_{box[0]}_{box[1]}_{box[2]}"
        cv.make_figure(gt, outs, box, os.path.join(args.out, "figures", tag + ".png"), f"{ds}/{im}", args.cols)
        if args.errmaps:
            cv.make_figure(gt, outs, box, os.path.join(args.out, "figures", tag + "_err.png"), f"{ds}/{im} error", args.cols, err=True)
        print("figure:", tag)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="name=folder pairs, e.g. kodak=D:/kodak mcm=D:/mcmaster")
    ap.add_argument("--out", default="compare_out")
    ap.add_argument("--methods", nargs="+", default=ALL)
    ap.add_argument("--green-ckpt", default=None, help="default: <ckpt_dir>/<run>/best/best.pth of CFG with rb_algorithm GBTF")
    ap.add_argument("--chroma-ckpt", default=None)
    ap.add_argument("--ipol-dir", default="baselines/ipol_274/demosaicking_1", help="extracted IPOL-274 folder (RCNN, JCNN); needs pip install hdf5storage")
    ap.add_argument("--device", default="cpu", help="cpu (default) | cuda")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads, same for every method (0 = library default)")
    ap.add_argument("--repeat", type=int, default=5, help="timed runs per image (median)")
    ap.add_argument("--pad", type=int, default=32, help="reflect margin (px, even) given to EVERY method for border context; 0 = off")
    ap.add_argument("--crop", type=int, default=10, help="second CPSNR column excludes this border (papers: ~10 px)")
    ap.add_argument("--tile", action="store_true", help="tiled inference for Ours-* (CFG tile_size/overlap) instead of whole image")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images per dataset (quick test)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--figures-only", action="store_true", help="skip inference, redraw figures from saved PNGs")
    ap.add_argument("--crops", nargs="*", help="dataset/image@x,y,size  e.g. kodak/kodim19@120,80,48")
    ap.add_argument("--auto-crops", type=int, default=2, help="per dataset: K images, window = hardest region of GBTF")
    ap.add_argument("--win", type=int, default=48)
    ap.add_argument("--cols", type=int, default=7)
    ap.add_argument("--errmaps", action="store_true", help="also write an error-map version of each figure")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if not args.figures_only:
        write_env(args, device)
        evaluate(args, device)
    if not args.no_figures:
        figures(args)


if __name__ == "__main__":
    main()
