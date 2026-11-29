"""Aggregate Table 1 results over all seeds.

Run from Standard/ after copying the run outputs (logs/, Results/) here:
    python aggregate.py            # uses ./logs and ./Results
    python aggregate.py --root D:/data/Standard

Outputs (in --out, default ./aggregate/):
    per_seed.csv   one row per (seed, variant): every number read from the runs
    table1_agg.md  mean ± std over seeds next to the paper's value ± spread,
                   the difference to the paper (* = beyond run-to-run variation),
                   a 95% confidence interval of our mean, and paired t-tests over seeds
                   for the paper's claims (needs scipy: pip install scipy)
"""
import argparse
import ast
import glob
import os
import re

import numpy as np
import pandas as pd

VARIANTS = [("std", "Standard CNN"), ("bil", "+ Bil."), ("noise", "+ Noise"),
            ("nb", "+ Noise + Bil."), ("bn", "+ Bil. + Noise")]
METRICS = ["Clean", "FGSM", "Linf", "EoT", "L2", "C&W"]
PAPER = {  # Table 1 of the paper, same as summarize_table1.py
    "std": [74.5, 3.5, 0.2, 0.2, 1.3, 0.6],
    "bil": [69.0, 10.0, 1.0, 1.2, 11.9, 0.5],
    "noise": [68.5, 22.8, 25.5, 12.0, 49.6, 43.0],
    "nb": [67.9, 33.9, 36.5, 18.9, 58.5, 47.2],
    "bn": [67.5, 30.8, 28.1, 15.1, 54.1, 41.8],
}
PAPER_SD = {  # the ± values of Table 1 (the paper does not say over how many runs)
    "std": [2.4, 2.1, 0.4, 0.5, 0.6, 0.6],
    "bil": [2.2, 1.2, 0.4, 0.5, 1.4, 0.3],
    "noise": [1.7, 1.3, 1.2, 0.9, 1.4, 1.0],
    "nb": [1.4, 1.7, 1.5, 1.4, 1.7, 1.0],
    "bn": [0.3, 0.5, 0.5, 0.5, 0.4, 0.6],
}
# two-sided 95% t quantiles for df = 1..30 (no scipy needed)
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def read_text(path):
    """Logs written by Windows PowerShell are UTF-16, Linux logs are UTF-8."""
    raw = open(path, "rb").read()
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    return raw.decode(enc, errors="replace").replace("\r", "")


def last_list(path, prefix):
    """Accuracy list from the last log line starting with prefix (e.g. 'Epsilon: 0.03<TAB>')."""
    lines = [l for l in read_text(path).splitlines() if l.startswith(prefix)]
    if not lines:
        raise ValueError(f"no line starting with {prefix!r} in {path}")
    txt = re.sub(r"np\.float64\((.*?)\)", r"\1", lines[-1].split("=", 1)[1].strip())
    return [100 * float(a) for a in ast.literal_eval(txt)]


def read_run(root, tag, seed, cw_idx):
    res = glob.glob(os.path.join(root, "Results", f"Bil_*_{tag}_seed_{seed}"))
    if len(res) != 1:
        raise ValueError(f"expected 1 Results folder for {tag} seed {seed}, found {len(res)}")
    clean10 = pd.read_excel(os.path.join(res[0], "m.xlsx")).iloc[0, 1]
    clean10_sd = pd.read_excel(os.path.join(res[0], "v.xlsx")).iloc[0, 1]
    mult = os.path.join(root, "logs", f"mult_{tag}_seed_{seed}.log")
    cw = os.path.join(root, "logs", f"cw_{tag}_seed_{seed}.log")
    clean_last = last_list(mult, "Epsilon: 0.0\t")[0]
    fgsm, linf, eot, l2, bpda = last_list(mult, "Epsilon: 0.03\t")
    cw_acc = last_list(cw, "Epsilon: 1\t")[cw_idx]
    return {"Clean": clean10, "Clean_sd10": clean10_sd, "Clean_last": clean_last,
            "FGSM": fgsm, "Linf": linf, "EoT": eot, "L2": l2, "C&W": cw_acc, "BPDA": bpda}


def paired_tests(df):
    """Paired t-tests over seeds (each seed is one pair; needs >= 3 complete seeds)."""
    try:
        from scipy import stats
    except ImportError:
        return "\n## Paired t-tests\nskipped: install scipy (pip install scipy)\n"
    v = df.set_index(["variant", "seed"])
    common = None
    for tag in ["std", "bil", "noise", "nb", "bn"]:
        s = set(v.loc[tag].index) if tag in v.index.get_level_values(0) else set()
        common = s if common is None else common & s
    seeds = sorted(common)
    if len(seeds) < 3:
        return "\n## Paired t-tests\nskipped: fewer than 3 seeds with all five variants\n"
    g = lambda tag: v.loc[tag].loc[seeds, METRICS]
    tests = [
        ("Supralinear: actual gain − linear gain = (Noise+Bil.) − Bil. − Noise + Std > 0",
         g("nb") - g("bil") - g("noise") + g("std")),
        ("Order: (Noise + Bil.) − (Bil. + Noise)", g("nb") - g("bn")),
    ]
    out = (f"\n## Paired t-tests over seeds (n = {len(seeds)}, df = {len(seeds) - 1})\n"
           "Each seed gives one difference; the test asks whether the mean difference is 0. "
           "p is two-sided; `*` p < 0.05, `**` p < 0.01. "
           f"With {len(METRICS)} columns per test, even with no real effect about 1 in 4 such rows would show at least one p < 0.05 by chance.\n")
    for title, d in tests:
        out += f"\n**{title}**\n\n| | " + " | ".join(METRICS) + " |\n|---" + "|---" * len(METRICS) + "|\n"
        cells_m, cells_t = [], []
        for m in METRICS:
            x = d[m].to_numpy(float)
            t, p = stats.ttest_1samp(x, 0.0)
            star = "**" if p < 0.01 else "*" if p < 0.05 else ""
            cells_m.append(f"{x.mean():+.1f} ± {x.std(ddof=1):.1f}")
            ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
            cells_t.append(f"t = {t:+.2f}, {ptxt}{star}")
        out += "| mean diff ± std | " + " | ".join(cells_m) + " |\n"
        out += "| t-test | " + " | ".join(cells_t) + " |\n"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="folder containing logs/ and Results/")
    ap.add_argument("--out", default="aggregate")
    ap.add_argument("--clean", choices=["last10", "last"], default="last10",
                    help="clean accuracy: mean of last 10 epochs (as in the paper) or last epoch only")
    ap.add_argument("--cw_idx", type=int, default=4, help="index in CW_adv's c list; 4 -> c=1.8")
    args = ap.parse_args()

    seeds = sorted({re.search(r"_seed_(\d+)\.log$", f).group(1)
                    for f in glob.glob(os.path.join(args.root, "logs", "train_*_seed_*.log"))}, key=int)
    rows, skipped = [], []
    for s in seeds:
        for tag, _ in VARIANTS:
            try:
                rows.append({"seed": int(s), "variant": tag, **read_run(args.root, tag, s, args.cw_idx)})
            except (ValueError, FileNotFoundError, IndexError) as e:
                skipped.append(f"seed {s} {tag}: {e}")
    if not rows:
        raise SystemExit("no complete runs found - check --root")
    df = pd.DataFrame(rows)
    if args.clean == "last":
        df["Clean"] = df["Clean_last"]

    # gain rows, computed per seed so they get their own spread
    gains = []
    for s, g in df.groupby("seed"):
        d = g.set_index("variant")
        if not {"std", "bil", "noise", "nb"} <= set(d.index):
            continue
        gains.append({"seed": s, "variant": "linear_gain",
                      **{m: d.loc["bil", m] + d.loc["noise", m] - 2 * d.loc["std", m] for m in METRICS}})
        gains.append({"seed": s, "variant": "actual_gain",
                      **{m: d.loc["nb", m] - d.loc["std", m] for m in METRICS}})
    paper = dict(PAPER)
    paper["linear_gain"] = [PAPER["bil"][i] + PAPER["noise"][i] - 2 * PAPER["std"][i] for i in range(6)]
    paper["actual_gain"] = [PAPER["nb"][i] - PAPER["std"][i] for i in range(6)]
    psd = dict(PAPER_SD)
    psd["linear_gain"] = [np.sqrt(PAPER_SD["bil"][i]**2 + PAPER_SD["noise"][i]**2 + 4 * PAPER_SD["std"][i]**2) for i in range(6)]
    psd["actual_gain"] = [np.sqrt(PAPER_SD["nb"][i]**2 + PAPER_SD["std"][i]**2) for i in range(6)]
    full = pd.concat([df, pd.DataFrame(gains)], ignore_index=True)

    os.makedirs(args.out, exist_ok=True)
    df.sort_values(["variant", "seed"]).to_csv(os.path.join(args.out, "per_seed.csv"), index=False, float_format="%.2f")

    labels = VARIANTS + [("linear_gain", "linear gain"), ("actual_gain", "actual gain")]
    head = "| Method | n | " + " | ".join(METRICS) + " |\n|---" * 1 + "|---" * (len(METRICS) + 1) + "|"
    t1, t2, t3 = [head], [head], [head]
    for tag, label in labels:
        g = full[full["variant"] == tag]
        n = len(g)
        if n == 0:
            continue
        c1, c2, c3 = [], [], []
        for i, m in enumerate(METRICS):
            x, p, ps = g[m].to_numpy(float), paper[tag][i], psd[tag][i]
            mean, sd = x.mean(), (x.std(ddof=1) if n > 1 else float("nan"))
            sign = "+" if "gain" in tag else ""
            c1.append(f"{mean:{sign}.1f} ± {sd:.1f} ({p:{sign}.1f} ± {ps:.1f})")
            diff = mean - p
            if n > 1:
                # how far apart two single runs can be by chance: 2 x combined spread
                thr = 2 * np.sqrt(sd**2 + ps**2)
                half = T975[min(n - 1, 30) - 1] * sd / np.sqrt(n)
                star = "*" if abs(diff) > thr else ""
                c2.append(f"{diff:+.1f} (±{thr:.1f}){star}")
                c3.append(f"[{diff - half:+.1f}, {diff + half:+.1f}]")
            else:
                c2.append(f"{diff:+.1f}")
                c3.append("")
        t1.append(f"| {label} | {n} | " + " | ".join(c1) + " |")
        t2.append(f"| {label} | {n} | " + " | ".join(c2) + " |")
        t3.append(f"| {label} | {n} | " + " | ".join(c3) + " |")

    clean_desc = "mean of the last 10 epochs" if args.clean == "last10" else "last epoch"
    used = sorted(df["seed"].unique())
    out = (f"Seeds used: {', '.join(map(str, used))} (n = {len(used)})\n\n"
           f"## Accuracy in %, ours: mean ± std over seeds (paper: value ± its reported spread)\n"
           f"Clean = {clean_desc}; attacks at eps = 0.03 (L2: 0.51), C&W at c index {args.cw_idx}. "
           f"std uses ddof=1. Paper ± for the gain rows is propagated from the rows above.\n\n" + "\n".join(t1) +
           "\n\n## Ours − paper\n"
           "(±x) = 2 × the combined spread of our runs and the paper's runs: a difference this large "
           "can happen between two single runs by chance. "
           "`*` = the difference is larger than that, so it is not explained by run-to-run variation. "
           "Conservative on purpose, because the paper does not say over how many runs its ± is.\n\n" + "\n".join(t2) +
           "\n\n## 95% confidence interval of (our mean − paper value), our uncertainty only\n"
           "Narrows as seeds are added; ignores the paper's own uncertainty.\n\n" + "\n".join(t3) + "\n")
    out += paired_tests(df)
    if skipped:
        out += "\n## Skipped (incomplete runs)\n" + "\n".join(f"- {s}" for s in skipped) + "\n"
    open(os.path.join(args.out, "table1_agg.md"), "w", encoding="utf-8").write(out)
    print(out)


if __name__ == "__main__":
    main()
