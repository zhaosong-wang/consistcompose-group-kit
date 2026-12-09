"""
Compare counter results (per_image.csv of count_extras.py) of several runs. No GPU, stdlib only.

Main metric (Ilyas, 2026-12-06): ALL high-confidence extras, inside OR outside the boxes.
  extras/img   = (extra_inside + extra_outside) / images            (lower is better)
  img_with_%   = % of images with at least 1 such extra
  precision    = wanted / (wanted + extra_inside + extra_outside)   (NEW: inside extras count too)
  recall       = wanted / requested                                 (must not drop)
  prec_out     = wanted / (wanted + extra_outside)                  (OLD precision, for reference)
Not counted (same as the counter): lowconf (score < 0.35), small (< 1% of the image), check, same_object.

Table 1 uses all images in each folder. Table 2 uses only the ids in --ids (e.g. subset_100.txt),
so the full baseline folder gives "baseline on the same 100 ids" without a new GPU run.

usage: python compare_extras.py --ids subset_100.txt <folder with per_image.csv> [<folder> ...]
  folders: $S/extras_<name>/ (old layout) or <run>/extras/ (group kit layout); the run name is shown.
"""
import argparse
import csv
import json
import os

NUM = ["requested", "wanted", "extra_inside", "extra_outside"]


def load(folder):
    with open(os.path.join(folder, "per_image.csv")) as f:
        rows = {r["id"]: {k: int(r[k]) for k in NUM} for r in csv.DictReader(f)}
    settings = None
    p = os.path.join(folder, "summary.json")
    if os.path.exists(p):
        settings = json.load(open(p)).get("settings")
    return rows, settings


def metrics(rows):
    n = len(rows)
    if n == 0:
        return None
    s = {k: sum(r[k] for r in rows) for k in NUM}
    extras = s["extra_inside"] + s["extra_outside"]
    div = lambda a, b: a / b if b else float("nan")
    return {"images": n,
            "extras_per_img": extras / n,
            "inside_per_img": s["extra_inside"] / n,
            "outside_per_img": s["extra_outside"] / n,
            "img_with_extra_pct": 100 * sum((r["extra_inside"] + r["extra_outside"]) > 0 for r in rows) / n,
            "precision": div(s["wanted"], s["wanted"] + extras),
            "recall": div(s["wanted"], s["requested"]),
            "prec_out_old": div(s["wanted"], s["wanted"] + s["extra_outside"])}


COLS = [("images", "{:d}"), ("extras_per_img", "{:.3f}"), ("inside_per_img", "{:.3f}"),
        ("outside_per_img", "{:.3f}"), ("img_with_extra_pct", "{:.1f}"), ("precision", "{:.4f}"),
        ("recall", "{:.4f}"), ("prec_out_old", "{:.4f}")]


def table(title, results):
    w = max([len(n) for n, _ in results] + [4])
    print(f"\n{title}")
    print("run".ljust(w) + "  " + "  ".join(c.rjust(max(len(c), 7)) for c, _ in COLS))
    for name, m in results:
        if m is None:
            print(name.ljust(w) + "  (no images)")
            continue
        print(name.ljust(w) + "  " + "  ".join(fmt.format(m[c]).rjust(max(len(c), 7)) for c, fmt in COLS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", help="counter output folders ($S/extras_<name>/)")
    ap.add_argument("--ids", default=None, help="file with one image id per line")
    ap.add_argument("--csv", default=None, help="also write both tables to this csv file")
    a = ap.parse_args()

    def run_name(f):
        """$S/extras_<name>/ -> extras_<name>; kit layout <name>/extras/ -> <name>"""
        f = os.path.normpath(f)
        return os.path.basename(os.path.dirname(f)) if os.path.basename(f) == "extras" else os.path.basename(f)

    data = {}
    for f in a.folders:
        name = run_name(f)
        while name in data:                      # two folders with the same name (e.g. two people)
            name += "+"
        data[name] = load(f)
    ref = None
    for name, (_, st) in data.items():   # all runs must use the same counter settings
        if st is None:
            print(f"WARNING {name}: no summary.json, settings not checked")
        elif ref is None:
            ref = (name, st)
        elif st != ref[1]:
            diff = {k: (ref[1].get(k), st.get(k)) for k in set(ref[1]) | set(st) if ref[1].get(k) != st.get(k)}
            print(f"WARNING {name}: counter settings differ from {ref[0]}: {diff}")

    out = []
    t1 = [(name, metrics(list(rows.values()))) for name, (rows, _) in data.items()]
    table("Table 1: all images in each folder", t1)
    out += [("all", n, m) for n, m in t1]
    if a.ids:
        ids = [l.strip() for l in open(a.ids) if l.strip()]
        t2 = []
        for name, (rows, _) in data.items():
            miss = [i for i in ids if i not in rows]
            if miss:
                print(f"WARNING {name}: {len(miss)} of {len(ids)} ids not in per_image.csv (first: {miss[:5]})")
            t2.append((name, metrics([rows[i] for i in ids if i in rows])))
        table(f"Table 2: only the {len(ids)} ids in {os.path.basename(a.ids)}", t2)
        out += [("ids", n, m) for n, m in t2]
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["table", "run"] + [c for c, _ in COLS])
            for t, n, m in out:
                w.writerow([t, n] + ([round(m[c], 4) for c, _ in COLS] if m else []))
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()
