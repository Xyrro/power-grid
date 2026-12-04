"""Round 12 (docs/methods/r10.md): the LP library for the warm-started LP relaxation (otsl.agg.LPLibrary): for every
training instance, the optimal basis of the aggregated screened LP relaxation and the line rows it needed.

    python3 scripts/r12_lp_library.py --out data/generated/uc12/lp_library.npz      # uc12 training set (500)
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from otsl.agg import AggScreenedUC, LPLibrary  # noqa: E402
from otsl.b3 import load_b3  # noqa: E402
from otsl.ood import OODScenario  # noqa: E402
from otsl.uc import load_rts_gmlc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/generated/uc12/train.npz")
    ap.add_argument("--out", default="data/generated/uc12/lp_library.npz")
    ap.add_argument("--T", type=int, default=12)
    a = ap.parse_args()
    os.chdir(os.path.dirname(HERE))
    d = load_b3(a.data)
    ag = AggScreenedUC(load_rts_gmlc(), T=a.T)
    X, U0, CS, RS, LN = [], [], [], [], []
    t0 = time.time()
    for i in range(len(d["load"])):
        sc = OODScenario(load=d["load"][i], avail=d["avail"][i], u0=d["u0"][i], sr=d["sr"][i])
        r = ag.relaxation(sc)
        X.append(LPLibrary.features(sc)); U0.append(np.asarray(sc.u0, np.int8))
        CS.append(r.basis[0]); RS.append(r.basis[1]); LN.append(np.array(r.lines, np.int32).reshape(-1, 2))
    off = lambda xs: np.r_[0, np.cumsum([len(x) for x in xs])]
    np.savez_compressed(a.out, X=np.array(X), u0=np.array(U0), cs=np.concatenate(CS), rs=np.concatenate(RS),
                        lines=np.concatenate(LN), cs_off=off(CS), rs_off=off(RS), ln_off=off(LN))
    print(f"{len(X)} instances in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
