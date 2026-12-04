"""Rounds 10-12 (docs/methods/r10.md): the test report of scripts/r10_eval.py records, read once.

    python3 scripts/r10_test_report.py   # results/r11/test/ + results/r10/select.json + results/r11/select.json
                                         #   -> results/r11/report.{md,json}
    python3 scripts/r10_test_report.py --round 12   # results/r12/test/ + results/r11/select.json + results/r12/select*.json
                                                    #   -> results/r12/report.{md,json}

Scoring as rounds 7-8 (docs/unified_metrics.md): gap (C - DB) / C with DB the tightest bound of the instance's own runs
(full MILPs' dual bounds, the certificates' bounds, which are valid for the full problem, and the LP relaxation);
'served': no load shed, over-generation or reserve shortfall; speed-ups paired with the full MILP at 0.1 % solved in the
same process (geometric mean / median / mean of ratios). Paired comparisons: A's gap minus B's (pp) and A's speed-up over
B (geometric mean of the paired time ratios), 95 % bootstrap intervals over instances.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from r10_report import load, tight_bound  # noqa: E402

SHIFTS = ("load_hi", "load_lo", "ren_hi", "gen_out", "line_out", "night")
REF = "full@0.1%"


def label(n, sel):
    fixed = {"full@0.1%": "Full MILP, 0.1 % gap (reference)", "full@0.5%": "Full MILP, 0.5 % gap",
             "agg:full@0.5%": "Round 8: aggregated screened MILP, 0.5 % (exact, no learning)",
             "ltf_knn_1": "Learning to Fix (kNN, ε = 1 %, as published)",
             "acert:ens5+x:0.05": "Round 8: certified pipeline, learned",
             "acert:lag0.001+x:0.4": "Round 8: certified pipeline, no learning"}
    if n in fixed:
        return fixed[n]
    names = []
    bold = "**" if "r12" not in sel else ""
    for key, text in (("r12", "**Round 12: certified pipeline, learned**"), ("r12_free", "**Round 12: certified pipeline, no "
                      "learning**"), ("r12_exact", "**Round 12: aggregated screened MILP, 0.5 % (exact, no learning)**"),
                      ("r12h_free", "**Round 12: certified pipeline, no learning (congested choice)**"),
                      ("r12h_exact", "**Round 12: aggregated screened MILP, 0.5 % (exact; congested choice)**"),
                      ("r11", f"{bold}Round 11: certified pipeline, learned{bold}"), ("r11_free", f"{bold}Round 11: "
                      f"certified pipeline, no learning{bold}"), ("r11_exact", f"{bold}Round 11: aggregated screened MILP "
                      f"with the capacity rows, 0.5 % (exact, no learning){bold}"), ("r10", "Round 10: certified pipeline, learned"),
                      ("r10_free", "Round 10: certified pipeline, no learning")):
        if sel.get(key) == n:
            names.append(text)
    return (" = ".join(names) + f" (`{n}`)") if names else n


def gap(r, n, db):
    v = r["runs"][n]
    return (v["cost"] - db) / v["cost"] * 100


def served(v):
    return v["shed"] is not None and v["shed"] < 1e-6 and v["short"] < 1e-6


def table(R, names, sel, rng):
    db = {id(r): tight_bound(r) for r in R}
    L = ["| method | gap mean [95 % CI] | median | max | > 1 % | served | time s | speed-up geo / median / mean | "
         "proven by LP |", "|---|---|---|---|---|---|---|---|---|"]
    rows = {}
    for n in names:
        rr = [r for r in R if n in r["runs"] and REF in r["runs"]]
        if not rr:
            continue
        g = np.array([gap(r, n, db[id(r)]) for r in rr])
        t = np.array([r["runs"][n]["time"] for r in rr])
        sp = np.array([r["runs"][REF]["time"] for r in rr]) / t
        bs = [rng.choice(g, len(g)).mean() for _ in range(2000)]
        lp = sum(r["runs"][n].get("cert") in ("lp", "lp2", "round") for r in rr)
        has_cert = any("cert" in r["runs"][n] for r in rr)
        x = dict(n=len(rr), gap_mean=float(g.mean()), gap_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                 gap_median=float(np.median(g)), gap_max=float(g.max()), over1=float(np.mean(g > 1) * 100),
                 served=float(np.mean([served(r["runs"][n]) for r in rr]) * 100), time_mean=float(t.mean()),
                 sp_geo=math.exp(np.log(sp).mean()), sp_median=float(np.median(sp)), sp_mean=float(sp.mean()),
                 proven_lp=lp if has_cert else None)
        rows[n] = x
        L.append(f"| {label(n, sel)} | {x['gap_mean']:.3f} [{x['gap_ci'][0]:.3f}, {x['gap_ci'][1]:.3f}] | "
                 f"{x['gap_median']:.3f} | {x['gap_max']:.2f} | {x['over1']:.0f} % | {x['served']:.1f} % | "
                 f"{x['time_mean']:.2f} | {x['sp_geo']:.1f}× / {x['sp_median']:.1f}× / {x['sp_mean']:.1f}× | "
                 f"{'–' if lp is None or not has_cert else f'{lp} of {len(rr)}'} |")
    return L, rows


def paired(R, pairs, sel, rng):
    db = {id(r): tight_bound(r) for r in R}
    L = ["| A | B | instances | A − B, pp [95 % CI] | speed-up A over B [95 % CI] |", "|---|---|---|---|---|"]
    out = []
    for na, nb in pairs:
        rr = [r for r in R if na in r["runs"] and nb in r["runs"]]
        if len(rr) < 3:
            continue
        d = np.array([gap(r, na, db[id(r)]) - gap(r, nb, db[id(r)]) for r in rr])
        s = np.log([r["runs"][nb]["time"] / r["runs"][na]["time"] for r in rr])
        bd = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        bs = [math.exp(rng.choice(s, len(s)).mean()) for _ in range(2000)]
        p = dict(a=na, b=nb, n=len(rr), diff=float(d.mean()), diff_ci=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                 speed=math.exp(s.mean()), speed_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        out.append(p)
        L.append(f"| {label(na, sel)} | {label(nb, sel)} | {p['n']} | {p['diff']:+.3f} [{p['diff_ci'][0]:+.3f}, "
                 f"{p['diff_ci'][1]:+.3f}] | {p['speed']:.2f}× [{p['speed_ci'][0]:.2f}, {p['speed_ci'][1]:.2f}] |")
    return L, out


def main12():
    os.chdir(os.path.dirname(HERE))
    s11, s12 = json.load(open("results/r11/select.json")), json.load(open("results/r12/select.json"))
    s12h = json.load(open("results/r12/select_hard.json"))
    sel = dict(r11=s11["choice"], r11_free=s11["choice_free"], r11_exact=s11.get("choice_exact"), r12=s12["choice"],
               r12_free=s12["choice_free"], r12_exact=s12.get("choice_exact"), r12h_free=s12h["choice_free"],
               r12h_exact=s12h.get("choice_exact"))
    i = sys.argv.index("--round")
    folder = sys.argv[i + 2] if len(sys.argv) > i + 2 else "results/r12/test"     # e.g. the local copy of the test
    dest = "results/r12" if folder == "results/r12/test" else folder
    R = load(folder)
    if not R:
        raise SystemExit("no records")
    rng = np.random.default_rng(0)
    order = [REF, "full@0.5%", sel["r11_exact"], sel["r12_exact"], sel["r12h_exact"], "ltf_knn_1", sel["r11_free"],
             sel["r11"], sel["r12_free"], sel["r12h_free"], sel["r12"]]
    order = [n for i, n in enumerate(order) if n and n not in order[:i]]
    groups = [("12 h, test_fresh", lambda r: r["bench"] == "uc12" and r["set"] == "tf"),
              ("12 h, the six shifted sets", lambda r: r["bench"] == "uc12" and r["set"] in SHIFTS)]
    groups += [(f"12 h, {s}", (lambda s: lambda r: r["bench"] == "uc12" and r["set"] == s)(s)) for s in SHIFTS]
    groups += [("24 hours (uc24)", lambda r: r["bench"] == "uc24"), ("congested lines (hard)", lambda r: r["bench"] == "hard")]
    L = ["# Round 12: test", "", f"Generated by `scripts/r10_test_report.py --round 12` from `{folder}/` (read once). "
         f"Choices fixed on validation: round 11 (`results/r11/select.json`) learned `{sel['r11']}`, learning-free "
         f"`{sel['r11_free']}`, exact `{sel['r11_exact']}`; round 12 (`results/r12/select.json`, 12 h) learned "
         f"`{sel['r12']}`, learning-free `{sel['r12_free']}`, exact `{sel['r12_exact']}`; round 12 on the congested lines "
         f"(`results/r12/select_hard.json`) learning-free `{sel['r12h_free']}`, exact `{sel['r12h_exact']}`. Every method "
         "of an instance ran back to back in one single-threaded process; gaps against the tightest bound of the "
         "instance's own runs; speed-ups paired with that process's full MILP at 0.1 %.", ""]
    out = dict(choices=sel, groups={}, paired={})
    pairs = [(sel["r12"], "ltf_knn_1"), (sel["r12"], sel["r11"]), (sel["r12"], "full@0.5%"), (sel["r12_free"], sel["r11_free"]),
             (sel["r12_free"], "ltf_knn_1"), (sel["r12h_free"], sel["r11_free"]), (sel["r12_exact"], sel["r11_exact"]),
             (sel["r12h_exact"], sel["r11_exact"]), (sel["r12"], sel["r12_free"])]
    pairs = [(a_, b_) for a_, b_ in pairs if a_ and b_ and a_ != b_]
    pairs = [p for i, p in enumerate(pairs) if p not in pairs[:i]]
    for name, f in groups:
        rr = [r for r in R if f(r)]
        if not rr:
            continue
        names = [n for n in order if any(n in r["runs"] for r in rr)]
        T, rows = table(rr, names, sel, rng)
        L += [f"## {name}", "", f"{len(rr)} instances.", ""] + T + [""]
        out["groups"][name] = rows
        if name.startswith("12 h, ") and name.split(", ")[1] in SHIFTS:
            continue
        P, po = paired(rr, pairs, sel, rng)
        if po:
            L += [f"Paired comparisons ({name}):", ""] + P + [""]
            out["paired"][name] = po
    hosts = sorted({(r.get("cpu_model"), r.get("highs")) for r in R})
    L += [f"Hardware: {hosts}."]
    open(os.path.join(dest, "report.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(dest, "report.json"), "w"), indent=1)
    print("\n".join(L))


def main():
    if "--round" in sys.argv and sys.argv[sys.argv.index("--round") + 1] == "12":
        return main12()
    os.chdir(os.path.dirname(HERE))
    folder = sys.argv[1] if len(sys.argv) > 1 else "results/r11/test"      # another folder: a dry run of the report
    dest = "results/r11" if folder == "results/r11/test" else folder
    s10, s11 = json.load(open("results/r10/select.json")), json.load(open("results/r11/select.json"))
    sel = dict(r10=s10["choice"], r10_free=s10["choice_free"], r11=s11["choice"], r11_free=s11["choice_free"],
               r11_exact=s11.get("choice_exact"))
    R = load(folder)
    if not R:
        raise SystemExit("no records")
    rng = np.random.default_rng(0)
    order = [REF, "full@0.5%", "agg:full@0.5%", sel["r11_exact"], "ltf_knn_1", "acert:lag0.001+x:0.4", "acert:ens5+x:0.05",
             sel["r10_free"], sel["r10"], sel["r11_free"], sel["r11"]]
    order = [n for i, n in enumerate(order) if n and n not in order[:i]]
    groups = [("12 h, validation (dry run)", lambda r: r["bench"] == "uc12" and r["set"] == "val"),
              ("12 h, test_fresh", lambda r: r["bench"] == "uc12" and r["set"] == "tf"),
              ("12 h, the six shifted sets", lambda r: r["bench"] == "uc12" and r["set"] in SHIFTS)]
    groups += [(f"12 h, {s}", (lambda s: lambda r: r["bench"] == "uc12" and r["set"] == s)(s)) for s in SHIFTS]
    groups += [("24 hours (uc24)", lambda r: r["bench"] == "uc24"), ("congested lines (hard)", lambda r: r["bench"] == "hard")]
    L = ["# Rounds 10-11: test", "", f"Generated by `scripts/r10_test_report.py` from `{folder}/` (read once). Choices "
         f"fixed on validation: round 10 (`results/r10/select.json`) learned `{sel['r10']}`, learning-free "
         f"`{sel['r10_free']}`; round 11 (`results/r11/select.json`) learned `{sel['r11']}`, learning-free "
         f"`{sel['r11_free']}`, exact `{sel['r11_exact']}`. Every method of an instance ran back to back in one "
         "single-threaded process; gaps against the tightest bound of the instance's own runs; speed-ups paired with "
         "that process's full MILP at 0.1 %.", ""]
    out = dict(choices=sel, groups={}, paired={})
    L11, F11, X11 = sel["r11"], sel["r11_free"], sel["r11_exact"]
    pairs = [(L11, "ltf_knn_1"), (L11, "acert:ens5+x:0.05"), (L11, sel["r10"]), (L11, "full@0.5%"), (L11, X11),
             (sel["r10"], "acert:ens5+x:0.05"), (sel["r10"], "ltf_knn_1"),
             (F11, "ltf_knn_1"), (F11, "acert:lag0.001+x:0.4"), (F11, sel["r10_free"]), (F11, "full@0.5%"),
             (sel["r10_free"], "acert:lag0.001+x:0.4"), (X11, "agg:full@0.5%"), (X11, "full@0.5%"), (L11, F11)]
    pairs = [(a_, b_) for a_, b_ in pairs if a_ and b_ and a_ != b_]
    for name, f in groups:
        rr = [r for r in R if f(r)]
        if not rr:
            continue
        names = [n for n in order if any(n in r["runs"] for r in rr)]
        T, rows = table(rr, names, sel, rng)
        L += [f"## {name}", "", f"{len(rr)} instances.", ""] + T + [""]
        out["groups"][name] = rows
        if name.startswith("12 h, ") and name.split(", ")[1] in SHIFTS:
            continue
        P, po = paired(rr, pairs, sel, rng)
        if po:
            L += [f"Paired comparisons ({name}):", ""] + P + [""]
            out["paired"][name] = po
    hosts = sorted({(r.get("cpu_model"), r.get("highs")) for r in R})
    L += [f"Hardware: {hosts}."]
    open(os.path.join(dest, "report.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(dest, "report.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
