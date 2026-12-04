"""otsl.agg and otsl.probe: aggregating identical units is exact, and Lagrangian probing only fixes what no cheaper
schedule changes."""
import numpy as np

from otsl.agg import AggScreenedUC, agg_certified_pipeline
from otsl.ood import OODModel, OODScenario
from otsl.probe import hourly_on_cost, lp_relaxation_duals, probe_fixings, unit_margins
from otsl.screen import ScreenedUC, monitored_from_lp
from otsl.uc import load_rts_gmlc, make_scenario, violates_min_updown


def _setup(T=6, day=100, seed=3, start=8):
    s = load_rts_gmlc()
    sc = make_scenario(s, day, np.random.default_rng(seed), T=T, start=start)
    return s, sc, OODModel(s, T=T, network=True)


def test_aggregation_is_exact():
    s, sc, m = _setup()
    ag, scr = AggScreenedUC(s, T=m.T), ScreenedUC(s, T=m.T)
    assert sum(len(g) for g in ag.base_groups) == 56          # 24 groups of copies on RTS-GMLC
    rel = m.solve_dispatch(sc, None, relax=True)
    mon = monitored_from_lp(rel.flow, s.fmax)
    za = ag.solve(sc, mon, gap=1e-5)
    zu = scr.solve(sc, mon, gap=1e-5)
    assert za["ok"] and violates_min_updown(za["u"], sc.u0, s.min_up, s.min_dn) == 0
    assert abs(za["obj"] - zu["obj"]) <= 2e-5 * zu["obj"]      # same optimum
    lp = m.solve_dispatch(sc, za["u"])                         # the disaggregated schedule, priced on the full network
    assert lp.obj <= za["obj"] * (1 + 1e-7)
    assert za["bound"] <= zu["obj"] * (1 + 1e-6)               # a valid bound for the per-unit problem


def test_fixings_become_count_bounds_and_units_out():
    s, sc, m = _setup()
    ag = AggScreenedUC(s, T=m.T)
    gr = ag.base_groups[0]
    sco = OODScenario(load=sc.load, avail=sc.avail, u0=sc.u0, sr=sc.sr, g_out=(gr[1],))
    b = ag.model(sco.g_out)
    assert all(gr[1] not in g for g in b["groups"])            # a unit out leaves its group
    rel = m.solve_dispatch(sco, None, relax=True)
    z = ag.solve(sco, monitored_from_lp(rel.flow, s.fmax), fix={(0, gr[0]): 1}, gap=1e-4)
    assert z["u"][:, gr[1]].sum() == 0 and z["u"][0, gr[0]] + sum(z["u"][0, g] for g in gr[2:]) >= 1


def test_probing_is_exact():
    s, sc, m = _setup()
    rel = m.solve_dispatch(sc, None, relax=True)
    L = lp_relaxation_duals(m, sc)
    assert np.allclose(rel.mu, L["mu"], atol=1e-6) and np.allclose(rel.lmp, L["lmp"], atol=1e-6)
    on = hourly_on_cost(s, rel.lmp, rel.mu)
    best, sched, margin = unit_margins(s, sc.u0, on)
    # each unit's DP optimum equals its part of the LP relaxation (the unit's LP is integral): the margins are exact
    x, T, G, S = L["x"], m.T, s.G, s.seg_w.shape[1]
    get = lambda n: x[m.off[n][0]:m.off[n][0] + m.off[n][1] * T].reshape(T, -1)
    lam = rel.lmp[:, s.gbus]
    part = (get("u") * (s.c_nl - lam * s.pmin)).sum(0) + (get("v") * s.c_su).sum(0) \
        + ((s.seg_c[None] - lam[:, :, None]) * get("ps").reshape(T, G, S)).sum((0, 2)) - (rel.mu[:, None] * get("res")).sum(0)
    assert np.allclose(best, part, atol=1e-5 * np.abs(part).max())
    opt = m.solve_uc(sc, mip_gap=1e-6)
    fix, _, _ = probe_fixings(s, sc, rel.lmp, rel.mu, rel.obj, opt.obj)
    assert fix and all(opt.u[t, g] == v for (t, g), v in fix.items())


def test_aggregated_certified_pipeline():
    s, sc, m = _setup()
    ag = AggScreenedUC(s, T=m.T)
    rel = m.solve_dispatch(sc, None, relax=True)
    p = np.clip(rel.u, 0, 1)
    for probe in (False, True):
        u, info = agg_certified_pipeline(ag, sc, p, rel, 0.05, counts=False, probe=probe)
        C = m.solve_dispatch(sc, u).obj
        bound = rel.obj if info["cert"] == "lp" else info["cert_bound"]
        assert (C - bound) / C <= 5e-3 + 1e-9


def test_aggregated_relaxation_matches_the_network_lp():
    s, sc, m = _setup()
    ag = AggScreenedUC(s, T=m.T)
    rel = m.solve_dispatch(sc, None, relax=True)
    ar = ag.relaxation(sc)
    assert abs(ar.obj - rel.obj) <= 1e-7 * abs(rel.obj)                # same optimum
    assert np.allclose(ar.lmp, rel.lmp, atol=1e-6 * np.abs(rel.lmp).max())  # same prices (unique duals here)
    assert np.allclose(ar.mu, rel.mu, atol=1e-6 * max(np.abs(rel.mu).max(), 1.0))
    assert not ag.violated(ar.x, sc, ag.model())                      # every line limit holds


def test_gap_aware_probing_certifies_with_a_valid_bound():
    s, sc, m = _setup()
    ag = AggScreenedUC(s, T=m.T)
    rel = ag.relaxation(sc)
    opt = m.solve_uc(sc, mip_gap=1e-6)
    p = np.clip(rel.u, 0, 1)
    h0 = dict(mip_heuristic_effort=0.0, mip_heuristic_run_rins=False, mip_heuristic_run_rens=False,
              mip_allow_restart=False)
    for eps, kw in ((5e-3, {}), (1e-3, {}), (5e-3, dict(cutoff=True)), (1e-3, dict(trust_opts=h0))):
        u, info = agg_certified_pipeline(ag, sc, p, rel, 0.3, eps=eps, counts=False, probe=True, gap_probe=True,
                                         eps_lp=1e-6, **kw)          # eps_lp forces the proof step
        C = m.solve_dispatch(sc, u).obj
        assert info["cert"] == "milp" and info["cert_bound"] <= opt.obj * (1 + 1e-6)   # valid for the full problem
        assert (C - info["cert_bound"]) / C <= eps + 1e-9


def test_system_rows_are_implied():
    s, sc, m = _setup()
    ag = AggScreenedUC(s, T=m.T)
    b = ag.model()
    rel = ag.relaxation(sc)
    z = ag.solve(sc, rel.mon, gap=1e-6)
    M, lo, hi = ag.system_rows(sc, b, ("cap", "min", "res"))
    for x in (z["x"], rel.x):                                     # the MILP optimum and the LP optimum satisfy them
        v = M @ x
        assert np.all(v >= lo - 1e-6) and np.all(v <= hi + 1e-6)
    zr = ag.solve(sc, rel.mon, gap=1e-6, sys_rows=("cap", "min"))
    assert abs(zr["obj"] - z["obj"]) <= 2e-6 * z["obj"]           # same optimum


def test_warm_started_relaxation_and_bound_carry_over_are_exact(tmp_path):
    from otsl.agg import LPLibrary
    s, sc, m = _setup()
    ag = AggScreenedUC(s, T=m.T)
    # a one-instance library built from a different scenario of the same system
    sc2 = make_scenario(s, 120, np.random.default_rng(7), T=m.T, start=8)
    r2 = ag.relaxation(sc2)
    np.savez(tmp_path / "lib.npz", X=LPLibrary.features(sc2)[None], u0=np.asarray(sc2.u0, np.int8)[None],
             cs=r2.basis[0], rs=r2.basis[1], lines=np.array(r2.lines, np.int32).reshape(-1, 2),
             cs_off=np.array([0, len(r2.basis[0])]), rs_off=np.array([0, len(r2.basis[1])]),
             ln_off=np.array([0, len(r2.lines)]))
    lib = LPLibrary(tmp_path / "lib.npz")
    cold, warm = ag.relaxation(sc), ag.relaxation(sc, warm=lib.nearest(sc))
    assert abs(cold.obj - warm.obj) <= 1e-7 * abs(cold.obj)
    assert np.allclose(cold.lmp, warm.lmp, atol=1e-6 * np.abs(cold.lmp).max())
    # bound carry-over: the same optimum, and the returned bound is valid
    opt = ag.solve(sc, set(), gap=1e-6)
    z = ag.solve(sc, set(), gap=5e-3, carry=True, sys_rows=("cap", "min", "res"))
    assert z["ok"] and z["bound"] <= opt["obj"] * (1 + 1e-6) and (z["obj"] - z["bound"]) / z["obj"] <= 5e-3 + 1e-9
