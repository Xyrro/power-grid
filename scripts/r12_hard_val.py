"""Round 12 (docs/methods/r10.md): the congested benchmark's validation split (otsl.hard: 60 instances of the validation
days, seed 622, generated as its test split by otsl.b3.instance) without the full MILP: scenario and the B-theta LP
relaxation's cost, for exploring and choosing on congested instances without touching the test split.

    python3 scripts/r12_hard_val.py          # -> data/generated/hard/val_lp.npz
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from otsl.hard import T_H, bench_jobs, bench_system  # noqa: E402
from otsl.uc import make_scenario  # noqa: E402


def main():
    os.chdir(os.path.dirname(HERE))
    s, m = bench_system()
    out = {k: [] for k in ("load", "avail", "u0", "sr", "day", "start", "seed", "c_rel")}
    for day, start, seed in bench_jobs("val"):
        sc = make_scenario(s, day, np.random.default_rng(seed), T=T_H, start=start)       # as otsl.b3.instance
        rel = m.solve_dispatch(sc, None, relax=True)
        for k, v in (("load", sc.load), ("avail", sc.avail), ("u0", sc.u0), ("sr", sc.sr), ("day", day), ("start", start),
                     ("seed", seed), ("c_rel", rel.obj)):
            out[k].append(v)
    np.savez_compressed("data/generated/hard/val_lp.npz", **{k: np.array(v) for k, v in out.items()})
    print(f"{len(out['load'])} instances -> data/generated/hard/val_lp.npz")


if __name__ == "__main__":
    main()
