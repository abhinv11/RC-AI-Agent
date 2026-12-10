"""Domain types for the RC beam agent. See CONTEXT.md for the glossary."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field

Objective = Literal["min_cost", "min_steel", "balanced"]


class BeamInputs(BaseModel):
    """What the user asked for. None means 'not stated' (resolved later)."""

    span_m: Optional[float] = Field(None, description="Effective span in metres")
    load_kn_m: Optional[float] = Field(None, description="Uniformly distributed load in kN/m")
    load_is_factored: Optional[bool] = Field(
        None, description="True only if the user explicitly says the load is factored/ultimate"
    )
    self_weight_included: Optional[bool] = Field(
        None, description="True only if the user says the load already includes beam self-weight"
    )
    moment_knm: Optional[float] = Field(
        None, description="Factored design moment Mu in kN-m, only if the user states it directly"
    )
    fck: Optional[float] = Field(None, description="Concrete grade in MPa, e.g. M30 -> 30")
    fy: Optional[float] = Field(None, description="Steel grade in MPa, e.g. Fe500 -> 500")
    objective: Optional[Objective] = Field(None, description="Optimisation goal if stated")
    width_mm: Optional[float] = Field(None, description="Beam width b in mm if the user fixes it")
    cover_mm: Optional[float] = Field(None, description="Clear cover in mm if stated")


class CostRates(BaseModel):
    """Indicative unit rates (INR). Editable in the sidebar."""

    concrete_per_m3: Dict[int, float] = Field(
        default_factory=lambda: {20: 6000.0, 25: 6500.0, 30: 7000.0, 35: 7500.0, 40: 8000.0}
    )
    steel_per_kg: float = 75.0
    formwork_per_m2: float = 450.0

    def concrete_rate(self, fck: float) -> float:
        grades = sorted(self.concrete_per_m3)
        chosen = grades[0]
        for g in grades:
            if g <= fck:
                chosen = g
        return self.concrete_per_m3[chosen]


class CalcStep(BaseModel):
    title: str
    clause: str = ""
    formula: str = ""
    value: str = ""
    ok: Optional[bool] = None


class Check(BaseModel):
    name: str
    clause: str
    passed: bool
    detail: str


class CostBreakdown(BaseModel):
    concrete_m3: float
    steel_kg: float
    formwork_m2: float
    cost_concrete: float
    cost_steel: float
    cost_formwork: float
    total: float


class DesignRecord(BaseModel):
    inputs: BeamInputs
    assumptions: List[str] = Field(default_factory=list)
    b_mm: float
    D_mm: float
    d_mm: float
    w_factored_kn_m: float
    Mu_knm: float
    Vu_kn: float
    Mu_lim_knm: float
    Ast_req_mm2: float
    Ast_min_mm2: float
    Ast_max_mm2: float
    bar_dia_mm: int
    n_bars: int
    Ast_prov_mm2: float
    clear_spacing_mm: float
    Mu_cap_knm: float
    utilization: float
    stirrup_dia_mm: int = 8
    stirrup_legs: int = 2
    stirrup_spacing_mm: float
    tau_v: float
    tau_c: float
    tau_c_max: float
    ld_allowed: float
    ld_actual: float
    cost: CostBreakdown
    checks: List[Check]
    steps: List[CalcStep]
    replan_log: List[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def status(self) -> str:
        return "SAFE" if self.passed else "UNSAFE"

    @property
    def label(self) -> str:
        return (
            f"{self.b_mm:.0f}x{self.D_mm:.0f} mm, {self.n_bars}-{self.bar_dia_mm}mm, "
            f"{self.stirrup_legs}L-{self.stirrup_dia_mm}@{self.stirrup_spacing_mm:.0f}"
        )


class RouterDecision(BaseModel):
    intent: Literal["chat", "design", "compare"] = Field(
        description=(
            "design: user wants a beam designed/redesigned; compare: user wants the last designs "
            "compared; chat: anything else (theory, IS 456 clauses, explanations)"
        )
    )
    reuse_previous: bool = Field(
        False,
        description="True if the user refers to the previous/same beam and only changes some values",
    )
    inputs: BeamInputs = Field(default_factory=BeamInputs)


class State(TypedDict, total=False):
    # input
    user_query: str
    chat_history: List[Dict[str, str]]
    previous_designs: List[DesignRecord]
    rates: CostRates
    thread_id: str
    # router
    intent: str
    decision: RouterDecision
    # design pipeline
    inputs: BeamInputs
    assumptions: List[str]
    missing: List[str]
    candidates: List[DesignRecord]
    candidate_idx: int
    replan_log: List[str]
    design: Optional[DesignRecord]
    # output
    final_output: str
    figures: List[Dict[str, Any]]
    sources: List[str]
