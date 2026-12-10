"""Deterministic IS 456:2000 design engine for simply supported, singly reinforced
rectangular RC beams under UDL. No LLM calls here: every number in the report
comes from these functions, and each one records the CalcSteps it used.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from rc_state import (
    BeamInputs,
    CalcStep,
    Check,
    CostBreakdown,
    CostRates,
    DesignRecord,
)

DEFAULT_FCK = 25.0
DEFAULT_FY = 500.0
DEFAULT_COVER = 30.0  # Table 16, moderate exposure
DEFAULT_OBJECTIVE = "min_cost"
GAMMA_F = 1.5  # Cl 36.4.1, Table 18 (DL + LL)
CONCRETE_UNIT_WEIGHT = 25.0  # kN/m3, IS 875 (Part 1)
STEEL_DENSITY = 7850.0  # kg/m3
MAX_AGGREGATE = 20.0  # mm
STIRRUP_DIA = 8
STIRRUP_LEGS = 2
HANGER_DIA = 10
BAR_DIAS = (12, 16, 20, 25, 32)
WIDTHS = (230.0, 250.0, 300.0, 350.0, 400.0)
MIN_PRACTICAL_STIRRUP_SPACING = 75.0

# Table 19: design shear strength tau_c (N/mm2) vs pt (%) per grade
_TC_PT = [0.15, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00]
_TC = {
    15: [0.28, 0.35, 0.46, 0.54, 0.60, 0.64, 0.68, 0.71, 0.71, 0.71, 0.71, 0.71, 0.71],
    20: [0.28, 0.36, 0.48, 0.56, 0.62, 0.67, 0.72, 0.75, 0.79, 0.81, 0.82, 0.82, 0.82],
    25: [0.29, 0.36, 0.49, 0.57, 0.64, 0.70, 0.74, 0.78, 0.82, 0.85, 0.88, 0.90, 0.92],
    30: [0.29, 0.37, 0.50, 0.59, 0.66, 0.71, 0.76, 0.80, 0.84, 0.88, 0.91, 0.94, 0.96],
    35: [0.29, 0.37, 0.50, 0.59, 0.67, 0.73, 0.78, 0.82, 0.86, 0.90, 0.93, 0.96, 0.99],
    40: [0.30, 0.38, 0.51, 0.60, 0.68, 0.74, 0.79, 0.84, 0.88, 0.92, 0.95, 0.98, 1.01],
}
# Table 20: maximum shear stress tau_c,max (N/mm2)
_TC_MAX = {15: 2.5, 20: 2.8, 25: 3.1, 30: 3.5, 35: 3.7, 40: 4.0}


def _le(ok: bool) -> str:
    return "≤" if ok else ">"


def _f(x: float, n: int = 2) -> str:
    return f"{x:,.{n}f}"


def _table_grade(fck: float, table: dict) -> int:
    """Largest tabulated grade not exceeding fck (conservative)."""
    grades = sorted(table)
    chosen = grades[0]
    for g in grades:
        if g <= fck:
            chosen = g
    return chosen


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def resolve_inputs(raw: BeamInputs) -> Tuple[BeamInputs, List[str], List[str]]:
    """Fill defaults, record assumptions, and list missing required inputs."""
    inp = raw.model_copy(deep=True)
    assumptions: List[str] = []
    missing: List[str] = []

    inp.load_is_factored = bool(inp.load_is_factored)
    inp.self_weight_included = bool(inp.self_weight_included)
    if not inp.span_m or inp.span_m <= 0:
        missing.append("span (m)")
    if (not inp.load_kn_m or inp.load_kn_m <= 0) and (not inp.moment_knm or inp.moment_knm <= 0):
        missing.append("load (kN/m) - say whether it is factored - or the factored moment Mu (kN-m)")

    if inp.fck is None:
        inp.fck = DEFAULT_FCK
        assumptions.append(f"Concrete grade not stated: M{DEFAULT_FCK:.0f} assumed.")
    if inp.fy is None:
        inp.fy = DEFAULT_FY
        assumptions.append(f"Steel grade not stated: Fe{DEFAULT_FY:.0f} assumed.")
    if inp.cover_mm is None:
        inp.cover_mm = DEFAULT_COVER
        assumptions.append(f"Nominal cover {DEFAULT_COVER:.0f} mm to stirrups (moderate exposure, Cl 26.4.2, Table 16).")
    if inp.objective is None:
        inp.objective = DEFAULT_OBJECTIVE
        assumptions.append("Objective not stated: minimum cost.")

    if inp.moment_knm and inp.moment_knm > 0:
        assumptions.append(
            "Design moment given directly and taken as factored Mu; shear derived assuming UDL "
            "(Vu = 4·Mu/L)."
        )
    elif inp.load_is_factored:
        assumptions.append("Load stated as factored: used as-is (no further load factor).")
    else:
        assumptions.append(
            "Load taken as service (unfactored) load; γf = 1.5 applied (Cl 36.4.1, Table 18)."
        )
        if not inp.self_weight_included:
            assumptions.append(
                f"Beam self-weight ({CONCRETE_UNIT_WEIGHT:.0f} kN/m³ × b × D) added to the service load."
            )
    assumptions.append("Simply supported, singly reinforced rectangular beam; effective span = given span.")
    return inp, assumptions, missing


# ---------------------------------------------------------------------------
# Code formulas
# ---------------------------------------------------------------------------
def xu_max_ratio(fy: float) -> float:
    """xu,max/d, Cl 38.1 note. Exact tabulated values for 250/415/500."""
    table = {250.0: 0.53, 415.0: 0.48, 500.0: 0.46}
    if float(fy) in table:
        return table[float(fy)]
    return 0.0035 / (0.0055 + 0.87 * fy / 200000.0)


def mu_lim(fck: float, fy: float, b: float, d: float) -> float:
    """Limiting moment (N·mm), Annex G-1.1(c)."""
    r = xu_max_ratio(fy)
    return 0.36 * r * (1 - 0.42 * r) * fck * b * d * d


def ast_required(Mu_nmm: float, b: float, d: float, fck: float, fy: float) -> Optional[float]:
    """Tension steel for a singly reinforced section, Annex G-1.1(b). None if Mu too large."""
    k = 4.6 * Mu_nmm / (fck * b * d * d)
    if k >= 1.0:
        return None
    return 0.5 * fck / fy * (1 - math.sqrt(1 - k)) * b * d


def ast_min(b: float, d: float, fy: float) -> float:
    return 0.85 * b * d / fy  # Cl 26.5.1.1(a)


def tau_c(fck: float, pt: float) -> float:
    """Table 19 with linear interpolation on pt."""
    row = _TC[_table_grade(fck, _TC)]
    if pt <= _TC_PT[0]:
        return row[0]
    if pt >= _TC_PT[-1]:
        return row[-1]
    for i in range(len(_TC_PT) - 1):
        p0, p1 = _TC_PT[i], _TC_PT[i + 1]
        if p0 <= pt <= p1:
            return row[i] + (row[i + 1] - row[i]) * (pt - p0) / (p1 - p0)
    return row[-1]


def tau_c_max(fck: float) -> float:
    return _TC_MAX[_table_grade(fck, _TC_MAX)]


def kt_factor(fs: float, pt: float) -> float:
    """Fig. 4 modification factor for tension steel (standard closed-form fit), capped at 2."""
    pt = max(pt, 0.05)
    denom = 0.225 + 0.00322 * fs - 0.625 * math.log10(1.0 / pt)
    if denom <= 0:
        return 2.0
    return max(0.0, min(2.0, 1.0 / denom))


def bar_area(dia: float) -> float:
    return math.pi * dia * dia / 4.0


# ---------------------------------------------------------------------------
# Section evaluation
# ---------------------------------------------------------------------------
def _factored_actions(inp: BeamInputs, b: float, D: float) -> Tuple[float, float, float, List[CalcStep]]:
    """Return (w_u kN/m, Mu kN·m, Vu kN, steps)."""
    L = inp.span_m
    steps: List[CalcStep] = []
    if inp.moment_knm and inp.moment_knm > 0:
        Mu = inp.moment_knm
        w_u = 8 * Mu / (L * L)
        steps.append(CalcStep(title="Design moment (given)", formula="Mu", value=f"{_f(Mu)} kN·m"))
    else:
        w = inp.load_kn_m
        if inp.load_is_factored:
            w_u = w
            steps.append(CalcStep(title="Factored load (given)", formula="wu", value=f"{_f(w_u)} kN/m"))
        else:
            sw = 0.0 if inp.self_weight_included else CONCRETE_UNIT_WEIGHT * b / 1000 * D / 1000
            w_u = GAMMA_F * (w + sw)
            steps.append(
                CalcStep(
                    title="Factored load",
                    clause="Cl 36.4.1, Table 18",
                    formula=f"wu = 1.5 × (w + self-wt) = 1.5 × ({_f(w)} + {_f(sw)})",
                    value=f"{_f(w_u)} kN/m",
                )
            )
        Mu = w_u * L * L / 8
        steps.append(
            CalcStep(title="Design moment", formula=f"Mu = wu·L²/8 = {_f(w_u)} × {_f(L)}² / 8", value=f"{_f(Mu)} kN·m")
        )
    Vu = w_u * L / 2
    steps.append(CalcStep(title="Design shear at support", formula=f"Vu = wu·L/2", value=f"{_f(Vu)} kN"))
    return w_u, Mu, Vu, steps


def evaluate_section(inp: BeamInputs, b: float, D: float, rates: CostRates) -> Optional[DesignRecord]:
    """Design one b×D section fully. None if no single-layer bar arrangement can resist Mu
    as a singly reinforced section."""
    fck, fy, c, L = inp.fck, inp.fy, inp.cover_mm, inp.span_m
    w_u, Mu, Vu, load_steps = _factored_actions(inp, b, D)
    Mu_nmm = Mu * 1e6

    best = None
    for dia in BAR_DIAS:
        d = D - c - STIRRUP_DIA - dia / 2
        if d <= 0:
            continue
        Mlim = mu_lim(fck, fy, b, d)
        if Mu_nmm > Mlim:
            continue
        a_req = ast_required(Mu_nmm, b, d, fck, fy)
        if a_req is None:
            continue
        a_min = ast_min(b, d, fy)
        a_design = max(a_req, a_min)
        n = max(2, math.ceil(a_design / bar_area(dia)))
        spacing = (b - 2 * c - 2 * STIRRUP_DIA - n * dia) / (n - 1)
        if spacing < max(dia, MAX_AGGREGATE + 5):
            continue
        a_prov = n * bar_area(dia)
        key = (a_prov, n)
        if best is None or key < best[0]:
            best = (key, dia, n, d, Mlim, a_req, a_min, a_prov, spacing)
    if best is None:
        return None
    _, dia, n, d, Mlim, a_req, a_min, a_prov, spacing = best
    a_max = 0.04 * b * D

    steps = list(load_steps)
    checks: List[Check] = []
    r = xu_max_ratio(fy)
    steps += [
        CalcStep(
            title="Effective depth",
            formula=f"d = D − cover − φstirrup − φ/2 = {D:.0f} − {c:.0f} − {STIRRUP_DIA} − {dia}/2",
            value=f"{_f(d, 1)} mm",
        ),
        CalcStep(title="Limiting neutral axis", clause="Cl 38.1 (f)", formula=f"xu,max/d for Fe{fy:.0f}", value=f"{r:.3f}"),
        CalcStep(
            title="Limiting moment",
            clause="Annex G-1.1(c)",
            formula="Mu,lim = 0.36·(xu,max/d)·(1 − 0.42·xu,max/d)·b·d²·fck",
            value=f"{_f(Mlim / 1e6)} kN·m",
            ok=Mu_nmm <= Mlim,
        ),
        CalcStep(
            title="Required tension steel",
            clause="Annex G-1.1(b)",
            formula="Ast = 0.5·fck/fy·[1 − √(1 − 4.6·Mu/(fck·b·d²))]·b·d",
            value=f"{_f(a_req, 0)} mm²",
        ),
        CalcStep(title="Minimum tension steel", clause="Cl 26.5.1.1(a)", formula="Ast,min = 0.85·b·d/fy", value=f"{_f(a_min, 0)} mm²"),
        CalcStep(
            title="Bars provided",
            clause="Cl 26.3.2",
            formula=f"{n} bars of {dia} mm, one layer; clear spacing ≥ max(φ, agg+5)",
            value=f"Ast,prov = {_f(a_prov, 0)} mm², clear spacing {_f(spacing, 0)} mm",
        ),
    ]

    # Flexural capacity with the bars actually provided
    xu = 0.87 * fy * a_prov / (0.36 * fck * b)
    xu_max = r * d
    if xu <= xu_max:
        Mcap = 0.87 * fy * a_prov * d * (1 - a_prov * fy / (b * d * fck))
    else:
        Mcap = Mlim
    util = Mu_nmm / Mcap
    steps += [
        CalcStep(
            title="Neutral axis (provided steel)",
            clause="Annex G-1.1(a)",
            formula="xu = 0.87·fy·Ast/(0.36·fck·b)",
            value=f"{_f(xu, 1)} mm (xu,max = {_f(xu_max, 1)} mm)",
            ok=xu <= xu_max,
        ),
        CalcStep(
            title="Moment capacity",
            clause="Annex G-1.1(b)",
            formula="Mu,cap = 0.87·fy·Ast·d·(1 − Ast·fy/(b·d·fck))",
            value=f"{_f(Mcap / 1e6)} kN·m (utilisation {util:.2f})",
            ok=Mcap >= Mu_nmm,
        ),
    ]
    checks += [
        Check(name="Flexure", clause="Cl 38.1", passed=Mcap >= Mu_nmm, detail=f"Mu {_f(Mu)} {_le(Mcap >= Mu_nmm)} Mu,cap {_f(Mcap / 1e6)} kN·m"),
        Check(name="Ductility (under-reinforced)", clause="Cl 38.1 (f)", passed=xu <= xu_max, detail=f"xu {_f(xu, 1)} {_le(xu <= xu_max)} xu,max {_f(xu_max, 1)} mm"),
        Check(name="Minimum steel", clause="Cl 26.5.1.1(a)", passed=a_prov >= a_min, detail=f"{_f(a_prov, 0)} {'≥' if a_prov >= a_min else '<'} {_f(a_min, 0)} mm²"),
        Check(name="Maximum steel", clause="Cl 26.5.1.1(b)", passed=a_prov <= a_max, detail=f"{_f(a_prov, 0)} {_le(a_prov <= a_max)} 0.04·b·D = {_f(a_max, 0)} mm²"),
        Check(name="Bar spacing", clause="Cl 26.3.2", passed=True, detail=f"clear spacing {_f(spacing, 0)} mm"),
    ]

    # Shear, Cl 40
    pt = 100 * a_prov / (b * d)
    tv = Vu * 1e3 / (b * d)
    tc = tau_c(fck, pt)
    tcmax = tau_c_max(fck)
    fyv = min(fy, 415.0)  # Cl 40.4: fy for shear reinforcement not > 415
    asv = STIRRUP_LEGS * bar_area(STIRRUP_DIA)
    Vus = max(0.0, Vu * 1e3 - tc * b * d)
    sv_strength = 0.87 * fyv * asv * d / Vus if Vus > 0 else float("inf")
    sv_min = 0.87 * fyv * asv / (0.4 * b)  # Cl 26.5.1.6
    sv_max = min(0.75 * d, 300.0)  # Cl 26.5.1.5
    sv = math.floor(min(sv_strength, sv_min, sv_max) / 5) * 5
    steps += [
        CalcStep(title="Nominal shear stress", clause="Cl 40.1", formula="τv = Vu/(b·d)", value=f"{tv:.3f} N/mm²"),
        CalcStep(title="Tension steel ratio", formula="pt = 100·Ast,prov/(b·d)", value=f"{pt:.3f} %"),
        CalcStep(title="Design shear strength", clause="Table 19", formula=f"τc (M{_table_grade(fck, _TC)}, pt)", value=f"{tc:.3f} N/mm²"),
        CalcStep(title="Maximum shear stress", clause="Table 20", formula="τc,max", value=f"{tcmax:.2f} N/mm²", ok=tv <= tcmax),
        CalcStep(
            title="Stirrup spacing",
            clause="Cl 40.4(a), 26.5.1.5, 26.5.1.6",
            formula=(
                f"{STIRRUP_LEGS}L-{STIRRUP_DIA} (fy ≤ 415): sv = min(0.87·fy·Asv·d/Vus, 0.87·fy·Asv/(0.4·b), 0.75d, 300)"
            ),
            value=(
                f"Vus = {_f(Vus / 1e3)} kN → sv = min({'∞' if math.isinf(sv_strength) else _f(sv_strength, 0)}, "
                f"{_f(sv_min, 0)}, {_f(sv_max, 0)}) → {sv:.0f} mm c/c"
            ),
            ok=sv >= MIN_PRACTICAL_STIRRUP_SPACING,
        ),
    ]
    checks += [
        Check(name="Shear stress limit", clause="Table 20", passed=tv <= tcmax, detail=f"τv {tv:.2f} {_le(tv <= tcmax)} τc,max {tcmax:.2f} N/mm²"),
        Check(
            name="Stirrup spacing practical",
            clause="Cl 40.4",
            passed=sv >= MIN_PRACTICAL_STIRRUP_SPACING,
            detail=f"{STIRRUP_LEGS}L-{STIRRUP_DIA} @ {sv:.0f} mm ({'≥' if sv >= MIN_PRACTICAL_STIRRUP_SPACING else '<'} {MIN_PRACTICAL_STIRRUP_SPACING:.0f} mm)",
        ),
    ]

    # Deflection, Cl 23.2.1
    fs = 0.58 * fy * max(a_req, a_min) / a_prov
    kt = kt_factor(fs, pt)
    basic = 20.0
    span_factor = 10.0 / L if L > 10 else 1.0
    ld_allowed = basic * kt * span_factor
    ld_actual = L * 1000 / d
    steps += [
        CalcStep(title="Steel stress at service", clause="Fig. 4", formula="fs = 0.58·fy·Ast,req/Ast,prov", value=f"{_f(fs, 0)} N/mm²"),
        CalcStep(
            title="Allowable span/effective depth",
            clause="Cl 23.2.1 (a), (b), (c)",
            formula=f"20 × kt{' × 10/L' if L > 10 else ''} = 20 × {kt:.2f}{f' × {span_factor:.2f}' if L > 10 else ''}",
            value=f"{ld_allowed:.1f}",
        ),
        CalcStep(title="Actual span/effective depth", formula="L/d", value=f"{ld_actual:.1f}", ok=ld_actual <= ld_allowed),
    ]
    checks.append(
        Check(name="Deflection (span/d)", clause="Cl 23.2.1", passed=ld_actual <= ld_allowed, detail=f"L/d {ld_actual:.1f} {_le(ld_actual <= ld_allowed)} {ld_allowed:.1f}")
    )

    # Quantities and cost
    cost = _cost(inp, b, D, dia, n, sv, rates)
    steps.append(
        CalcStep(
            title="Cost estimate",
            formula=(
                f"concrete {cost.concrete_m3:.3f} m³ + steel {cost.steel_kg:.1f} kg + formwork {cost.formwork_m2:.2f} m²"
            ),
            value=f"₹ {_f(cost.total, 0)}",
        )
    )

    return DesignRecord(
        inputs=inp,
        b_mm=b,
        D_mm=D,
        d_mm=round(d, 1),
        w_factored_kn_m=w_u,
        Mu_knm=Mu,
        Vu_kn=Vu,
        Mu_lim_knm=Mlim / 1e6,
        Ast_req_mm2=a_req,
        Ast_min_mm2=a_min,
        Ast_max_mm2=a_max,
        bar_dia_mm=dia,
        n_bars=n,
        Ast_prov_mm2=a_prov,
        clear_spacing_mm=spacing,
        Mu_cap_knm=Mcap / 1e6,
        utilization=util,
        stirrup_dia_mm=STIRRUP_DIA,
        stirrup_legs=STIRRUP_LEGS,
        stirrup_spacing_mm=sv,
        tau_v=tv,
        tau_c=tc,
        tau_c_max=tcmax,
        ld_allowed=ld_allowed,
        ld_actual=ld_actual,
        cost=cost,
        checks=checks,
        steps=steps,
    )


def _cost(inp: BeamInputs, b: float, D: float, dia: int, n: int, sv: float, rates: CostRates) -> CostBreakdown:
    L = inp.span_m
    c = inp.cover_mm
    concrete = b / 1000 * D / 1000 * L
    main_mm3 = n * bar_area(dia) * L * 1000
    hanger_mm3 = 2 * bar_area(HANGER_DIA) * L * 1000
    n_stirrups = math.ceil(L * 1000 / sv) + 1 if sv > 0 else 0
    stirrup_len = 2 * ((b - 2 * c) + (D - 2 * c)) + 2 * 10 * STIRRUP_DIA
    stirrup_mm3 = n_stirrups * stirrup_len * STIRRUP_LEGS / 2 * bar_area(STIRRUP_DIA)
    steel_kg = (main_mm3 + hanger_mm3 + stirrup_mm3) * 1e-9 * STEEL_DENSITY
    formwork = (b + 2 * D) / 1000 * L
    cc = concrete * rates.concrete_rate(inp.fck)
    cs = steel_kg * rates.steel_per_kg
    cf = formwork * rates.formwork_per_m2
    return CostBreakdown(
        concrete_m3=concrete,
        steel_kg=steel_kg,
        formwork_m2=formwork,
        cost_concrete=cc,
        cost_steel=cs,
        cost_formwork=cf,
        total=cc + cs + cf,
    )


# ---------------------------------------------------------------------------
# Optimiser and critic
# ---------------------------------------------------------------------------
def depth_range(span_m: float) -> range:
    top = max(900, int(math.ceil(span_m * 1000 / 8 / 25) * 25))
    return range(300, top + 1, 25)


def rank_candidates(inp: BeamInputs, rates: CostRates) -> List[DesignRecord]:
    """All flexurally feasible sections (singly reinforced, bars fit), best first for the
    objective. Serviceability and shear are left for the critic."""
    widths = (float(inp.width_mm),) if inp.width_mm else WIDTHS
    out: List[DesignRecord] = []
    for b in widths:
        for D in depth_range(inp.span_m):
            if D < b:
                continue
            rec = evaluate_section(inp, b, float(D), rates)
            if rec is not None:
                out.append(rec)
    if not out:
        return out
    obj = inp.objective or DEFAULT_OBJECTIVE
    if obj == "min_steel":
        out.sort(key=lambda r: (r.cost.steel_kg, r.cost.total))
    elif obj == "balanced":
        c0 = min(r.cost.total for r in out)
        s0 = min(r.cost.steel_kg for r in out)
        out.sort(key=lambda r: r.cost.total / c0 + r.cost.steel_kg / s0)
    else:
        out.sort(key=lambda r: (r.cost.total, r.cost.steel_kg))
    return out


def critique(rec: DesignRecord) -> List[str]:
    """Deterministic critic: list of reasons the design is not acceptable (empty = accept)."""
    reasons = [f"{c.name} failed ({c.clause}): {c.detail}" for c in rec.checks if not c.passed]
    if rec.Ast_prov_mm2 + 1e-6 < rec.Ast_req_mm2:
        reasons.append("Provided steel is less than required steel")
    if rec.utilization > 1.0 + 1e-9:
        reasons.append(f"Utilisation {rec.utilization:.2f} > 1.0")
    return reasons
