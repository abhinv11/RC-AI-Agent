import math

import pytest

import is456
from rc_state import BeamInputs, CostRates

RATES = CostRates()


def resolved(**kw):
    inp, _, missing = is456.resolve_inputs(BeamInputs(**kw))
    assert not missing
    return inp


def test_load_factoring_unfactored_vs_factored():
    sec = dict(b=230.0, D=450.0)
    inp_u = resolved(span_m=5, load_kn_m=20, self_weight_included=True)
    inp_f = resolved(span_m=5, load_kn_m=20, load_is_factored=True)
    _, Mu_u, Vu_u, _ = is456._factored_actions(inp_u, sec["b"], sec["D"])
    _, Mu_f, Vu_f, _ = is456._factored_actions(inp_f, sec["b"], sec["D"])
    assert Mu_u == pytest.approx(93.75)
    assert Mu_f == pytest.approx(62.5)
    assert Vu_u == pytest.approx(75.0)


def test_self_weight_added_by_default():
    inp = resolved(span_m=5, load_kn_m=20)
    w_u, _, _, _ = is456._factored_actions(inp, 230.0, 450.0)
    assert w_u == pytest.approx(1.5 * (20 + 25 * 0.23 * 0.45))


def test_mu_lim_m20_fe415():
    assert is456.mu_lim(20, 415, 230, 400) / 1e6 == pytest.approx(101.5, abs=0.2)


def test_xu_max_ratios():
    assert is456.xu_max_ratio(250) == 0.53
    assert is456.xu_max_ratio(415) == 0.48
    assert is456.xu_max_ratio(500) == 0.46
    assert is456.xu_max_ratio(550) == pytest.approx(0.0035 / (0.0055 + 0.87 * 550 / 2e5))


def test_ast_quadratic_satisfies_moment_equation():
    Mu = 100e6
    b, d, fck, fy = 230, 450, 20, 415
    ast = is456.ast_required(Mu, b, d, fck, fy)
    assert ast == pytest.approx(719.6, abs=1.0)
    back = 0.87 * fy * ast * d * (1 - ast * fy / (b * d * fck))
    assert back == pytest.approx(Mu, rel=1e-3)  # IS rounds 4/0.87 to 4.6


def test_ast_none_when_section_too_small():
    assert is456.ast_required(500e6, 230, 300, 20, 415) is None


def test_ast_min():
    assert is456.ast_min(230, 400, 415) == pytest.approx(188.4, abs=0.1)


@pytest.mark.parametrize(
    "fck,pt,expected",
    [(20, 0.50, 0.48), (25, 1.00, 0.64), (30, 0.10, 0.29), (40, 5.0, 1.01), (22, 0.50, 0.48)],
)
def test_tau_c_table_19(fck, pt, expected):
    assert is456.tau_c(fck, pt) == pytest.approx(expected)


def test_tau_c_interpolates():
    assert is456.tau_c(20, 0.625) == pytest.approx((0.48 + 0.56) / 2)


def test_tau_c_max_table_20():
    assert is456.tau_c_max(20) == 2.8
    assert is456.tau_c_max(45) == 4.0


def test_kt_matches_fig4_reference_points():
    assert is456.kt_factor(240, 1.0) == pytest.approx(1.0, abs=0.01)
    assert is456.kt_factor(240, 0.5) == pytest.approx(1.23, abs=0.02)
    assert is456.kt_factor(120, 0.2) == 2.0


def test_missing_inputs_reported():
    _, _, missing = is456.resolve_inputs(BeamInputs(fck=30))
    assert len(missing) == 2
    _, assumptions, missing = is456.resolve_inputs(BeamInputs(span_m=6, moment_knm=120))
    assert not missing
    assert any("factored Mu" in a for a in assumptions)


def test_narrow_section_rejects_bars_that_do_not_fit():
    inp = resolved(span_m=8, load_kn_m=60, load_is_factored=True, fck=20, fy=415)
    # 480 kN-m on 230 wide: no singly reinforced arrangement fits
    assert is456.evaluate_section(inp, 230.0, 450.0, RATES) is None


def test_shallow_section_fails_deflection():
    inp = resolved(span_m=7, load_kn_m=5, load_is_factored=True, fck=25, fy=500)
    rec = is456.evaluate_section(inp, 230.0, 300.0, RATES)
    assert rec is not None
    defl = next(c for c in rec.checks if c.name.startswith("Deflection"))
    assert not defl.passed
    assert any("Deflection" in r for r in is456.critique(rec))


def test_rank_candidates_best_first_and_consistent():
    inp = resolved(span_m=6, load_kn_m=28, load_is_factored=True, fck=30, fy=500)
    cands = is456.rank_candidates(inp, RATES)
    assert cands
    costs = [c.cost.total for c in cands]
    assert costs == sorted(costs)
    for c in cands:
        assert c.Ast_prov_mm2 >= max(c.Ast_req_mm2, c.Ast_min_mm2) - 1e-6
        assert c.Mu_cap_knm >= c.Mu_knm - 1e-6
        assert c.D_mm - c.d_mm >= c.inputs.cover_mm  # cost uses D, design uses d
    first_ok = next(c for c in cands if not is456.critique(c))
    assert first_ok.passed
    # 6 m span, factored 28 kN/m -> Mu = 126 kN-m
    assert first_ok.Mu_knm == pytest.approx(126.0)


def test_fixed_width_respected():
    inp = resolved(span_m=5, load_kn_m=20, width_mm=300)
    assert {c.b_mm for c in is456.rank_candidates(inp, RATES)} == {300.0}


def test_min_steel_objective_orders_by_steel():
    inp = resolved(span_m=6, load_kn_m=20, objective="min_steel")
    cands = is456.rank_candidates(inp, RATES)
    steel = [c.cost.steel_kg for c in cands]
    assert steel == sorted(steel)


def test_cost_uses_overall_depth():
    inp = resolved(span_m=5, load_kn_m=20)
    rec = is456.evaluate_section(inp, 300.0, 500.0, RATES)
    assert rec.cost.concrete_m3 == pytest.approx(0.3 * 0.5 * 5)
    assert rec.cost.formwork_m2 == pytest.approx((0.3 + 1.0) * 5)
