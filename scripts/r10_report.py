"""Round 10 (docs/methods/r10.md): summary of scripts/r10_eval.py records.

    python3 scripts/r10_report.py results/r10/x1/xval [--base acert:ens5+x:0.05] [--bench uc12 --set val]
    python3 scripts/r10_report.py results/r10/val/val --select results/r10/select.json     # the validation choices

Gap: (C - DB) / C with DB the tightest bound of the instance's own runs (full MILPs' dual bounds, the certificates'
bounds, which are valid for the full problem, and the LP relaxation). Speed-up: paired with the full MILP at 0.1 % solved
in the same process (geometric mean); 'vs base': the geometric mean of the paired time ratio against --base, with a
95 % bootstrap interval over instances. Writes report.md and report.json next to the records.
"""
import argparse
import glob
import json
import math
import os

import numpy as np

RULE = ("the largest geometric-mean speed-up over the full MILP at 0.1 % among the round 10 candidates (learned: the "
        "networks' predictions; learning-free: lag / lp); among those within 3 % of it, the lowest mean gap")


def load(folder, bench=None, set_=None):
    R = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        if os.path.basename(f).startswith("manifest"):
            continue
        for line in open(f):
            r = json.loads(line)
            if (bench and r["bench"] != bench) or (set_ and r["set"] != set_):
                continue
            key = (r["bench"], r["set"], r["k"])
            if key in R:
                R[key]["runs"].update(r["runs"])
            else:
                R[key] = r
    return [R[k] for k in sorted(R)]


def tight_bound(r):
    b = [r["c_rel"]] + [v[x] for v in r["runs"].values() for x in ("bound", "cert_bound")
                        if v.get(x) is not None and np.isfinite(v[x])]
    return max(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--base", default="acert:ens5+x:0.05")
    ap.add_argument("--ref", default="full@0.1%")
    ap.add_argument("--bench", default=None)
    ap.add_argument("--set", default=None)
    ap.add_argument("--select", default="", help="write the validation choices (rule in the module docstring) to this file")
    a = ap.parse_args()
    R = load(a.folder, a.bench, a.set)
    if not R:
        raise SystemExit("no records")
    db = {id(r): tight_bound(r) for r in R}
    names = sorted({n for r in R for n in r["runs"]}, key=lambda n: (n != a.ref, n != a.base, n))
    rng = np.random.default_rng(0)
    out, L = {}, [f"# Round 10: {a.folder}", "", f"{len(R)} instances; gap to the tightest bound of the instance's runs; "
                  f"speed-up paired with {a.ref}; 'vs base': paired time ratio against {a.base} (geometric mean, 95 % "
                  "bootstrap interval).", "",
                  "| method | n | gap mean % | max % | served | time s | speed-up geo | proven by LP | vs base |",
                  "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        rr = [r for r in R if n in r["runs"] and a.ref in r["runs"]]
        if not rr:
            continue
        v = [r["runs"][n] for r in rr]
        g = np.array([(x["cost"] - db[id(r)]) / x["cost"] * 100 for x, r in zip(v, rr)])
        t = np.array([x["time"] for x in v])
        sp = np.array([r["runs"][a.ref]["time"] for r in rr]) / t
        served = np.mean([x["shed"] is not None and x["shed"] < 1e-6 and x["short"] < 1e-6 for x in v]) * 100
        lp = sum(x.get("cert") in ("lp", "lp2", "round") for x in v)
        row = dict(n=len(rr), gap_mean=float(g.mean()), gap_max=float(g.max()), served=float(served),
                   time_mean=float(t.mean()), sp_geo=math.exp(np.log(sp).mean()), proven_lp=lp)
        vs = ""
        rb = [r for r in rr if a.base in r["runs"]]
        if n != a.base and rb:
            d = np.log([r["runs"][a.base]["time"] / r["runs"][n]["time"] for r in rb])
            bs = [math.exp(rng.choice(d, len(d)).mean()) for _ in range(2000)]
            row.update(vs_base=math.exp(d.mean()), vs_base_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
            vs = f"{row['vs_base']:.2f}× [{row['vs_base_ci'][0]:.2f}, {row['vs_base_ci'][1]:.2f}]"
        out[n] = row
        L.append(f"| {n} | {row['n']} | {row['gap_mean']:.3f} | {row['gap_max']:.2f} | {row['served']:.1f} % | "
                 f"{row['time_mean']:.2f} | {row['sp_geo']:.1f}× | {lp if any('cert' in x for x in v) else '–'} | {vs} |")
    if a.select:
        def choose(cands):
            if not cands:
                return None, None
            best = max(out[n]["sp_geo"] for n in cands)
            near = [n for n in cands if out[n]["sp_geo"] >= best / 1.03]
            return min(near, key=lambda n: out[n]["gap_mean"]), best
        learned = [n for n in out if n.startswith("r10:") and not n.split(":")[1].startswith(("lag", "lp"))]
        free = [n for n in out if n.startswith("r10:") and n.split(":")[1].startswith(("lag", "lp"))]
        ch, bl = choose(learned)
        chf, bf = choose(free)
        sel = dict(n=len(R), choice=ch, choice_free=chf, best_sp=bl, best_sp_free=bf, rule=RULE,
                   rows={n: out[n] for n in learned + free})
        exact = [n for n in out if n.startswith("agg:full@0.5%")]
        if len(exact) > 1:                       # round 11: the exact aggregated MILP with or without the system rows
            sel["choice_exact"], sel["best_sp_exact"] = choose(exact)
            sel["rows"].update({n: out[n] for n in exact})
        json.dump(sel, open(a.select, "w"), indent=1)
        L += ["", f"Choices ({RULE}): learned `{ch}`, learning-free `{chf}`"
              + (f", exact `{sel['choice_exact']}`" if "choice_exact" in sel else "") + f" -> {a.select}."]
    hosts = sorted({r.get("cpu_model", "?") for r in R})
    L += ["", f"Hardware: {hosts}."]
    open(os.path.join(a.folder, "report.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(a.folder, "report.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
