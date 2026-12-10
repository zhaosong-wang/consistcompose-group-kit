"""
Graph: how each lambda value changes the extra objects (and recall), on the same 100 images.

Every run is compared with ITS OWN baseline on the same images (paired):
  - a run uses the baseline in the same results folder, if there is one (people whose setup check said UNPAIRED
    have their own baseline_sub100);
  - else the --base baseline (Ita's: people whose setup check said PAIRED make identical images).
The graph shows the CHANGE vs the baseline (0 = no change), so runs of different people fit on one axis.

Folders: counter folders with per_image.csv. The run name gives the variant and lambda:
  <variant>_lam<value>_sub100 or _all800  (kit layout <root>/<run>/extras, or old layout <root>/extras_<run>);
  baseline_sub100 / baseline_all800 (a run uses the baseline of the same folder and image set).
Other runs (neg_cfg, ...) are listed in the table but not drawn (no lambda).

  python group_kit/plot_lambda.py --ids group_kit/subset_100.txt --base $S/extras_baseline_sub100 \
      --out lambda_extras.png $S/extras_neg_guidance_lam1.6_sub100 $S/extras_extra_suppression_lam6.4_sub100 \
      $S/group_results/*/*_sub100/extras

Error bars: 95% bootstrap interval of the paired difference (2000 resamples of the images, fixed seed).
An interval that contains 0 means: not different from the baseline with this many images.
"""
import argparse
import csv
import os
import random
import re

NAME_RE = re.compile(r"^(neg_guidance|extra_suppression)_lam([0-9.]+)_(sub100|sub300|all800)$")
COLORS = {"neg_guidance": "#1f5fa8", "extra_suppression": "#d17a00"}
MARKERS = "osD^v<>p"


def locate(folder):
    """(root, run name) for kit layout <root>/<run>/extras and old layout <root>/extras_<run>."""
    f = os.path.normpath(folder)
    if os.path.basename(f) == "extras":
        run = os.path.dirname(f)
        return os.path.dirname(run), os.path.basename(run)
    name = os.path.basename(f)
    return os.path.dirname(f), name[len("extras_"):] if name.startswith("extras_") else name


def load(folder, ids):
    rows = {r["id"]: r for r in csv.DictReader(open(os.path.join(folder, "per_image.csv")))}
    use = [i for i in ids if i in rows] if ids else list(rows)
    return {i: (int(rows[i]["extra_inside"]) + int(rows[i]["extra_outside"]),
                int(rows[i]["wanted"]), int(rows[i]["requested"])) for i in use}


def boot(values, reps=2000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def recall(d, ids):
    return sum(d[i][1] for i in ids) / max(1, sum(d[i][2] for i in ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--base", required=True, help="default baseline counter folder (Ita's baseline_sub100)")
    ap.add_argument("--ids", default=None, help="subset_100.txt (all runs are cut to these ids)")
    ap.add_argument("--out", default="lambda_extras.png")
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids) if l.strip()] if a.ids else None

    default_base = load(a.base, ids)
    own_base, runs = {}, []
    for f in a.folders:
        root, name = locate(f)
        if name.startswith("baseline_"):
            own_base[(root, name.split("_")[-1])] = load(f, ids)   # one baseline per folder and image set
        else:
            runs.append((root, name, load(f, ids)))
    people = sorted({r for r, _, _ in runs})
    who = lambda root: os.path.basename(root) or root

    print(f"{'person/folder':16s} {'run':34s} {'base':8s} {'n':>4s} {'extras/img':>10s} {'change':>8s} "
          f"{'95% interval':>17s} {'recall':>7s} {'Δrecall':>8s}")
    points = []
    for root, name, d in runs:
        key = (root, name.split("_")[-1])
        base, tag = (own_base[key], "own") if key in own_base else (default_base, "--base")
        common = [i for i in d if i in base]
        diff = [d[i][0] - base[i][0] for i in common]
        dm = sum(diff) / len(diff)
        lo, hi = boot(diff)
        ex = sum(d[i][0] for i in common) / len(common)
        rc, drc = recall(d, common), recall(d, common) - recall(base, common)
        print(f"{who(root):16s} {name:34s} {tag:8s} {len(common):4d} {ex:10.3f} {dm:+8.3f} [{lo:+6.3f}, {hi:+6.3f}] "
              f"{rc:7.4f} {drc:+8.4f}")
        if len(common) < len(base):
            print(f"  WARNING: only {len(common)} images in common with its baseline")
        m = NAME_RE.match(name)
        if m:
            points.append((m.group(1), float(m.group(2)), people.index(root), dm, lo, hi, drc))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.ticker import FixedLocator, NullLocator
    except ImportError:
        print("matplotlib is not installed in this env: table only")
        return
    if not points:
        print("no lambda runs to draw")
        return
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "axes.titlelocation": "left"})
    lams = sorted({p[1] for p in points})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax in (a1, a2):
        ax.axhline(0, color="0.45", ls="--", lw=1)
    for v in COLORS:
        pts = sorted(p for p in points if p[0] == v)
        if not pts:
            continue
        shift = 1.04 if v == "extra_suppression" else 1 / 1.04          # bars at the same λ do not overlap
        # line through the mean change per λ (over people), points per person
        by_lam = {}
        for p in pts:
            by_lam.setdefault(p[1], []).append(p)
        xs = sorted(by_lam)
        a1.plot([x * shift for x in xs], [sum(p[3] for p in by_lam[x]) / len(by_lam[x]) for x in xs],
                "-", color=COLORS[v], lw=1.5, label=v)
        a2.plot([x * shift for x in xs], [sum(p[6] for p in by_lam[x]) / len(by_lam[x]) for x in xs],
                "-", color=COLORS[v], lw=1.5)
        for p in pts:
            x = p[1] * shift * (1 + 0.05 * (p[2] - (len(people) - 1) / 2))
            mk = MARKERS[p[2] % len(MARKERS)]
            a1.errorbar([x], [p[3]], yerr=[[p[3] - p[4]], [p[5] - p[3]]], fmt=mk, color=COLORS[v], ms=5, capsize=2)
            a2.plot([x], [p[6]], mk, color=COLORS[v], ms=5)
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(lams)); ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{t:g}" for t in lams])
        ax.set_xlim(min(lams) / 1.4, max(lams) * 1.4)
        ax.set_xlabel("λ (push strength)")
        ax.margins(y=0.15)
    n = len(default_base)
    a1.set_ylabel("Change in extra objects per image")
    a1.set_title(f"Extras vs own baseline ({n} images, lower = better)")
    a2.set_ylabel("Change in recall")
    a2.set_title("Recall vs own baseline (higher = better)")
    handles, labels = a1.get_legend_handles_labels()
    if len(people) > 1:
        handles += [Line2D([], [], ls="", marker=MARKERS[k % len(MARKERS)], color="0.3") for k in range(len(people))]
        labels += [who(r) for r in people]
    fig.tight_layout(w_pad=2.5, rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 0.0))
    fig.savefig(a.out)
    print(f"wrote {a.out}  (0 = baseline; error bars: 95% bootstrap interval of the paired change)")


if __name__ == "__main__":
    main()
