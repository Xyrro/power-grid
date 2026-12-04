"""Round 10 (docs/methods/r10.md): the certified pipeline of round 8 with its two costly steps rethought, every method of
an instance back to back in one single-threaded process (paired speed-ups, as scripts/agg_eval.py).

    OTSL_THREADS=1 python3 scripts/r10_eval.py --bench uc12 --set val --k 7 --out results/r10/val/uc12_x.jsonl

Instances as scripts/screen_eval.py: uc12 val (360 validation instances), tf (test_fresh) and the six shifted sets, uc24
(40 test instances), hard (60 congested test instances).

Methods (names as in the records):
  full@g                 the full MILP on the B-theta network at gap g (full@0.1% is the speed-up reference)
  agg:full@0.5%          round 8's exact aggregated screened MILP (lines from the B-theta LP relaxation)
  ltf_knn_1              Learning to Fix as published (scripts/agg_eval.py), uc12
  acert:<pred>+x:<d>     round 8's certified pipeline (scripts/agg_eval.py): the B-theta LP relaxation, confidence
                         fixings min(p, 1 - p) <= d, reduced aggregated MILP at 0.5 %, LP certificate, else the proof
                         MILP with Lagrangian probing's exact fixings (threshold C - z_LP)
  r10:<pred>:<d>:<flags> the same pipeline with round 10's changes, one letter each:
                           A  the LP relaxation solved on the aggregated screened model (AggScreenedUC.relaxation:
                              copper plate + line rows added while violated; same optimum and prices) instead of the
                              B-theta LP; its values, prices and flows feed the networks, the probing and the screen
                           x  probing's exact fixings in the proof step (round 8: flip cost > C - z_LP)
                           g  gap-aware probing (flip cost > (1 - eps) C - z_LP) and the proof stopped once the
                              restricted bound reaches (1 - eps) C
                           n  the solver's sub-MIP heuristics (RINS, RENS) off in the reduced MILP and the proof
                           h  every primal heuristic off in the proof step (the candidate is the incumbent)
                           c  (with g) the proof MILP's objective cutoff at (1 - eps) C
                           r  no root restarts in the proof MILP (HiGHS mip_allow_restart); R: in the reduced MILP too
                           S  every primal heuristic off in the proof step when the reduced schedule needs no slack
                              (no shed, over-generation or reserve shortfall), the solver's defaults otherwise
                           K  (round 11) the implied capacity rows in the proof MILP (AggScreenedUC.system_rows "cap");
                              M: the capacity and minimum-generation rows ("cap", "min"); k / m: in the reduced MILP too
                           W  (round 12) the LP relaxation of A warm-started from the nearest training instance's basis
                              and line rows (otsl.agg.LPLibrary; uc12 only, cold elsewhere); the lookup is timed
                           C  (round 12) bound carry-over between line rounds in every MILP (AggScreenedUC.solve carry)
                           e  (round 12) the reserve capability row with the system rows ("res")
                           b  (round 12) strong branching trusted after 2 evaluations in the proof (mip_pscost_minreliable)
                           Z  (round 12) the reduced MILP stops once the LP bound proves its incumbent or its own bound
                              shows that it cannot (agg_certified_pipeline red_certify)
  agg:full@0.5%[:<flags>] round 8's exact aggregated MILP; flags K / M (rows), e (reserve row), C (carry-over)
  <pred>: ens5 (round 7's five networks averaged), s0 (one network), lp (LP values), lag<tau> (probing margins >= tau
          z_LP, no learning)
The reduced schedule of every certified pipeline is priced too (not timed). Every delivered schedule is priced by the
exact dispatch LP on the full network (not timed).
"""
import argparse
import json
import os
import sys
import time
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from screen_eval import Clock, host_info, instance, price  # noqa: E402
from otsl.agg import AggScreenedUC, agg_certified_pipeline  # noqa: E402
from otsl.ltfx import KNNProb, fix_dict  # noqa: E402
from otsl.ood import OODModel, force_out, override_probs, solve_milp  # noqa: E402
from otsl.probe import hourly_on_cost, unit_margins  # noqa: E402
from otsl.screen import monitored_from_lp  # noqa: E402

EPS = 5e-3
G01 = 1e-3
NOSUB = dict(mip_heuristic_run_rins=False, mip_heuristic_run_rens=False)
H0 = dict(mip_heuristic_effort=0.0, mip_heuristic_run_rins=False, mip_heuristic_run_rens=False,
          mip_heuristic_run_root_reduced_cost=False, mip_heuristic_run_feasibility_jump=False)


def load_thr(path):
    j = json.load(open(path))
    return np.array(j["lo"]), np.array(j["hi"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="uc12", choices=("uc12", "uc24", "hard"))
    ap.add_argument("--set", default="val")
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", required=True, help="comma list of method names (module docstring)")
    ap.add_argument("--ltf", default="results/unified/retime/tune/ltfx_tune_knn_1.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--transfer", action="store_true",
                    help="round 12: allow the 12 h networks on the congested benchmark (same system and horizon)")
    a = ap.parse_args()
    os.chdir(os.path.dirname(HERE))
    torch.set_num_threads(1)
    if a.bench != "uc12" and not (a.bench == "hard" and a.set == "val"):     # hard val: scripts/r12_hard_val.py
        a.set = "tf"
    key = dict(bench=a.bench, set=a.set, k=a.k)
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            if (r["bench"], r["set"], r["k"]) == (a.bench, a.set, a.k):
                print(f"{key} already in {a.out}", flush=True)
                return
    sysm, T, tl, sc, stored_c_rel = instance(a.bench, a.set, a.k)
    m = OODModel(sysm, T=T)
    ag = AggScreenedUC(sysm, T=T)
    g_out = tuple(getattr(sc, "g_out", ()) or ())
    names = [x for x in a.methods.split(",") if x]
    learned = a.bench == "uc12" or (a.transfer and a.bench == "hard")
    if not learned:                                   # no learned model of uc24 / hard was kept: learning-free methods only
        names = [n for n in names if n != "ltf_knn_1" and not (
            n.startswith(("acert:", "r10:")) and not n.split(":")[1].startswith(("lp", "lag")))]
    preds = {n.split(":")[1].split("+")[0] for n in names if n.startswith(("acert:", "r10:"))}
    nets, knn, thr_ltf = [], None, None
    if learned and (preds & {"ens5", "s0"}):
        from uc_m1x_train import featurizer, load_net
        s12 = sysm
        if a.bench != "uc12":                         # transfer: the networks' own system and preprocessing (12 h)
            from otsl.uc import load_rts_gmlc
            s12 = load_rts_gmlc()
        feat = featurizer(s12)
        nets = [load_net(f"results/uc12/m1x_pol_n2000_gnnt_s{s}.pt", "gnnt", s12, feat) for s in range(5)]
    if "ltf_knn_1" in names:
        from otsl.b3 import load_b3
        knn = KNNProb(sysm, load_b3("data/generated/uc12/train.npz"), k=50)
        thr_ltf = load_thr(a.ltf)

    # the two LP relaxations, each timed once (after a warm-up) and charged to every method that reads it
    m.solve_dispatch(sc, None, relax=True)
    t0 = time.perf_counter()
    rel = m.solve_dispatch(sc, None, relax=True)
    t_rel = time.perf_counter() - t0
    ag.relaxation(sc)
    arel = ag.relaxation(sc)
    t_arel = arel.time
    lib_path = {"uc12": "data/generated/uc12/lp_library.npz"}.get(a.bench)
    arel_w, t_arel_w = arel, t_arel
    if any(n.startswith("r10:") and "W" in n.split(":")[3] for n in names) and lib_path and os.path.exists(lib_path):
        from otsl.agg import LPLibrary
        lib = LPLibrary(lib_path)
        ag.relaxation(sc, warm=lib.nearest(sc))     # warm-up
        t0 = time.perf_counter()
        w = lib.nearest(sc)
        arel_w = ag.relaxation(sc, warm=w)
        t_arel_w = time.perf_counter() - t0

    def feats(r):
        return dict(load=sc.load[None], avail=sc.avail[None], u0=sc.u0[None], sr=sc.sr[None],
                    start=np.array([getattr(sc, "start", 0)]), u_rel=r.u[None], lmp_rel=r.lmp[None], flow_rel=r.flow[None])
    for net in nets:                                   # warm-up
        net.predict(feats(rel))
    if knn is not None:
        knn.predict(feats(rel))

    def probs(pred, r):
        if pred == "lp":
            return np.clip(r.u, 0.0, 1.0)
        if pred == "knn":
            return override_probs(knn.predict(feats(r))[0], g_out)
        if pred.startswith("lag"):
            on = hourly_on_cost(sysm, r.lmp, r.mu)
            _, sched, margin = unit_margins(sysm, sc.u0, on, g_out)
            return np.where(margin >= float(pred[3:]) * r.obj, sched, 0.5).astype(float)
        use = nets if pred == "ens5" else [nets[int(pred[1:])]]
        di = feats(r)
        return override_probs(np.mean([n.predict(di)[0].astype(np.float64) for n in use], 0), g_out)

    meth = {}

    def rows_of(flags):
        rows = ("cap", "min") if "M" in flags or "m" in flags else ("cap",) if "K" in flags or "k" in flags else ()
        return rows + ("res",) if rows and "e" in flags else rows

    def full(ck, g):
        r = ck("milp", solve_milp, m, sc, {}, tl, g)
        return r.get("u"), dict(obj=r["obj"], bound=r["bound"], status=r["status"], mip_gap=r["mip_gap"])

    def afull(ck, srows=(), carry=False):
        ck.add("lp_relaxation", t_rel)
        z = ck("milp", ag.solve, sc, monitored_from_lp(rel.flow, sysm.fmax), None, EPS, tl, sys_rows=srows, carry=carry)
        return z["u"], dict(obj=z["obj"], bound=z["bound"], status=z["status"], rounds=z["rounds"], n_mon=z["n_mon"],
                            lines_ok=z["ok"])

    def ltf(ck):
        ck.add("lp_relaxation", t_rel)                  # the kNN reads the LP relaxation's features
        fix = ck("rule", lambda: fix_dict(probs("knn", rel), *thr_ltf))
        fix = force_out(fix, g_out, T)
        r = ck("milp", solve_milp, m, sc, fix, tl, G01)
        u, info = r.get("u"), dict(obj=r["obj"], n_fixed=len(fix), status=r["status"])
        if not r["feasible"]:
            r = ck("fallback", solve_milp, m, sc, {}, tl, G01)
            u, info["fallback"] = r.get("u"), True
        return u, info

    def cert(ck, pred, dl, flags):
        agg_lp = "A" in flags
        r = (arel_w if "W" in flags else arel) if agg_lp else rel
        ck.add("lp_relaxation", (t_arel_w if "W" in flags else t_arel) if agg_lp else t_rel)
        p = ck("inference", probs, pred, r)
        mon = (set(r.mon) | monitored_from_lp(r.flow, sysm.fmax)) if agg_lp else None
        opts = dict(NOSUB) if "n" in flags else {}
        if "R" in flags:
            opts["mip_allow_restart"] = False
        popts = dict(H0) if "h" in flags else dict(opts)
        if "r" in flags or "R" in flags:
            popts["mip_allow_restart"] = False
        if "b" in flags:
            popts["mip_pscost_minreliable"] = 2
        tops = dict(popts, **H0) if "S" in flags else None
        srows = rows_of(flags)
        rrows = srows if "k" in flags or "m" in flags else ()
        return ck("certified", agg_certified_pipeline, ag, sc, p, r, dl, None, EPS, None, tl, None, False, opts or None,
                  "x" in flags or "g" in flags, popts or None, None, None, "g" in flags, mon, "c" in flags, tops,
                  srows, rrows, "C" in flags, "Z" in flags)

    for n in names:
        if n.startswith("full@"):
            meth[n] = (lambda ck, g=float(n[5:-1]) / 100: full(ck, g))
        elif n.startswith("agg:full@0.5%"):
            kind = n.split(":")[2] if n.count(":") == 2 else ""
            meth[n] = (lambda ck, sr=rows_of(kind), cy="C" in kind: afull(ck, sr, cy))
        elif n == "ltf_knn_1":
            meth[n] = ltf
        elif n.startswith("acert:"):                     # round 8's pipeline: acert:<pred>+x:<d>
            spec, dl = n.split(":")[1:]
            pred, fl = spec.split("+")[0], spec.split("+")[1:]
            meth[n] = (lambda ck, pred=pred, dl=float(dl), fl="x" if "x" in fl else "": cert(ck, pred, dl, fl))
        elif n.startswith("r10:"):
            _, pred, dl, fl = n.split(":")
            meth[n] = (lambda ck, pred=pred, dl=float(dl), fl=fl: cert(ck, pred, dl, fl))
        else:
            raise SystemExit(f"unknown method {n}")

    order = sorted(meth)
    np.random.default_rng([zlib.crc32(f"{a.bench}/{a.set}/{a.k}".encode()), a.seed]).shuffle(order)
    rec = dict(key, **host_info(), order=order, c_rel=float(rel.obj), c_arel=float(arel.obj), stored_c_rel=stored_c_rel,
               t_rel=t_rel, t_arel=t_arel, t_arel_w=t_arel_w, n_mon_arel=len(arel.mon), g_out=list(g_out),
               l_out=list(getattr(sc, "l_out", ()) or ()), loadavg0=os.getloadavg()[0], runs={})
    t_start = time.time()
    for name in order:
        ck = Clock()
        u, info = meth[name](ck)
        pr = price(m, sc, u)
        if "u_red" in info:
            pr_red = price(m, sc, info.pop("u_red"))
            info.update(red_cost=pr_red["cost"], red_shed=pr_red["shed"], red_short=pr_red["short"])
        info = {x: y for x, y in info.items() if not isinstance(y, (set, np.ndarray, dict))}
        rec["runs"][name] = dict(pr, time=ck.wall, parts=ck.parts, **info)
        print(f"  {name:28s} {ck.wall:7.2f}s  cost {pr['cost']:.1f}  "
              f"{'served' if pr['shed'] is not None and pr['shed'] < 1e-6 and pr['short'] < 1e-6 else 'NOT served'}",
              flush=True)
    rec["loadavg1"] = os.getloadavg()[0]
    rec["wall"] = time.time() - t_start
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
    print(f"{key}: {len(order)} methods in {rec['wall']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
