"""LangGraph orchestration for the RC beam agent.

START -> router -chat----> answer_chat -> END
                -compare-> compare -> END
                -design--> resolve_inputs -missing-> ask_back -> END
                                          -ok-> plan -> design -> critic -replan-> design
                                                                       -accept-> report -> END
Claude: router (intent + input extraction), answer_chat, a short narrative in report.
Everything numeric: is456.py (deterministic, unit-tested).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from langgraph.graph import END, START, StateGraph

import drawings
import is456
import knowledge
from rc_state import BeamInputs, CostRates, DesignRecord, RouterDecision, State
from rc_tools import get_llm

MAX_REPLANS = 150  # the candidate list is ~100-200 sections; walk it fully
HISTORY_TURNS = 6
HISTORY_CHARS = 1500

ROUTER_SYSTEM = """You route messages for an IS 456:2000 reinforced-concrete beam design assistant
and extract design inputs. Rules:
- intent "design": the user wants a beam designed or redesigned (including "same beam but M30").
- intent "compare": the user only wants earlier designs in this chat compared.
- intent "chat": everything else (theory, code clauses, explanations, greetings).
- reuse_previous = true when the user refers to the previous/same/above beam and changes only some values.
- Extract ONLY values the user states in the CURRENT message; leave everything else null. Never invent values.
- load_kn_m is the line load in kN/m. load_is_factored = true only if the user says factored/ultimate/design load;
  false if they say service/working/characteristic/DL+LL; otherwise null.
- self_weight_included = true only if the user says the load includes self weight.
- moment_knm only if a bending moment value is given. M30 -> fck 30. Fe500 -> fy 500.
- objective: min_cost ("cheapest", "economical"), min_steel ("least steel"), balanced ("balanced").
- width_mm only if the user fixes the beam width; cover_mm only if stated."""

CHAT_SYSTEM = """You are an IS 456:2000 reinforced-concrete assistant for practising engineers.
Answer concisely and precisely. When the provided code extracts are relevant, cite clauses by
their number/heading (e.g. "Cl 26.5.1.6"). If the extracts do not cover the question, say so
and answer from general engineering knowledge, clearly marked as such. Do not invent clause numbers.
This app designs simply supported, singly reinforced rectangular beams under UDL: if the user
wants a design, tell them to give span, load (factored or service) and grades."""

NARRATIVE_SYSTEM = """You write a 2-3 sentence plain-English summary of a finished IS 456 beam design
for an engineer. Use only numbers present in the JSON you are given; do not compute new ones.
Say which check governed (highest utilisation or the reason earlier candidates were rejected)."""


def _history(state: State) -> List[Dict[str, str]]:
    msgs = []
    for m in (state.get("chat_history") or [])[-HISTORY_TURNS:]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            msgs.append({"role": m["role"], "content": str(m["content"])[:HISTORY_CHARS]})
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    msgs.append({"role": "user", "content": state["user_query"]})
    return msgs


def _md_cell(x: Any) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ")


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def router_node(state: State) -> dict:
    decision = get_llm().structured(ROUTER_SYSTEM, _history(state), RouterDecision, effort="low")
    prev = state.get("previous_designs") or []
    if decision.intent == "compare" and len(prev) < 2 and decision.inputs.span_m:
        decision.intent = "design"
    return {"decision": decision, "intent": decision.intent}


def route_after_router(state: State) -> str:
    return {"chat": "answer_chat", "compare": "compare"}.get(state["intent"], "resolve_inputs")


def resolve_inputs_node(state: State) -> dict:
    decision: RouterDecision = state["decision"]
    stated = {k: v for k, v in decision.inputs.model_dump().items() if v is not None}
    prev = state.get("previous_designs") or []
    if decision.reuse_previous and prev:
        merged = prev[-1].inputs.model_dump()
        merged.update(stated)
        raw = BeamInputs(**merged)
    else:
        raw = BeamInputs(**stated)
    inputs, assumptions, missing = is456.resolve_inputs(raw)
    if decision.reuse_previous and prev:
        assumptions.insert(0, "Unchanged values carried over from the previous design in this chat.")
    return {"inputs": inputs, "assumptions": assumptions, "missing": missing}


def route_after_resolve(state: State) -> str:
    return "ask_back" if state.get("missing") else "plan"


def ask_back_node(state: State) -> dict:
    missing = state.get("missing") or []
    lines = "\n".join(f"- {m}" for m in missing)
    msg = (
        "I need a little more before I can design this beam:\n\n"
        f"{lines}\n\n"
        "For example: *Design a simply supported beam, span 6 m, service load 25 kN/m "
        "(excluding self-weight), M25, Fe500, minimum cost.*"
    )
    return {"final_output": msg, "design": None, "figures": []}


def plan_node(state: State) -> dict:
    rates = state.get("rates") or CostRates()
    candidates = is456.rank_candidates(state["inputs"], rates)
    if not candidates:
        inp = state["inputs"]
        msg = (
            "## No feasible singly reinforced section\n\n"
            f"No section with b in {'%.0f mm' % inp.width_mm if inp.width_mm else '230-400 mm'} and "
            "D up to the search limit can carry this moment as a singly reinforced beam with one layer of bars.\n\n"
            "Options: raise the concrete grade, allow a wider section, or use a doubly reinforced / "
            "two-layer design (outside this tool's current scope)."
        )
        return {"candidates": [], "final_output": msg, "design": None, "figures": []}
    return {"candidates": candidates, "candidate_idx": 0, "replan_log": []}


def route_after_plan(state: State) -> str:
    return "design" if state.get("candidates") else END


def design_node(state: State) -> dict:
    rec = state["candidates"][state.get("candidate_idx", 0)]
    return {"design": rec}


def critic_node(state: State) -> dict:
    rec: DesignRecord = state["design"]
    reasons = is456.critique(rec)
    if not reasons:
        return {}
    log = list(state.get("replan_log") or [])
    log.append(f"Rejected {rec.label}: " + "; ".join(reasons))
    return {"replan_log": log}


def route_after_critic(state: State) -> str:
    rec: DesignRecord = state["design"]
    idx = state.get("candidate_idx", 0)
    if is456.critique(rec) and idx + 1 < len(state["candidates"]) and idx < MAX_REPLANS:
        return "replan"
    return "report"


def replan_node(state: State) -> dict:
    return {"candidate_idx": state.get("candidate_idx", 0) + 1}


def _narrative(rec: DesignRecord) -> str:
    summary = {
        "section_mm": f"{rec.b_mm:.0f} x {rec.D_mm:.0f}",
        "Mu_kNm": round(rec.Mu_knm, 1),
        "Mu_cap_kNm": round(rec.Mu_cap_knm, 1),
        "utilisation": round(rec.utilization, 2),
        "bars": f"{rec.n_bars}-{rec.bar_dia_mm}mm",
        "stirrups": f"{rec.stirrup_legs}L-{rec.stirrup_dia_mm}@{rec.stirrup_spacing_mm:.0f}",
        "span_over_d": f"{rec.ld_actual:.1f} (allowed {rec.ld_allowed:.1f})",
        "tau_v_over_tau_c_max": f"{rec.tau_v:.2f}/{rec.tau_c_max:.2f}",
        "cost_inr": round(rec.cost.total),
        "status": rec.status,
        "objective": rec.inputs.objective,
        "rejected_candidates": rec.replan_log[:5],
    }
    try:
        return get_llm().text(
            NARRATIVE_SYSTEM, [{"role": "user", "content": json.dumps(summary)}], effort="low", max_tokens=1500
        )
    except Exception:
        return ""


def _comparison_table(prev: DesignRecord, cur: DesignRecord) -> str:
    def row(name, a, b, delta=""):
        return f"| {name} | {_md_cell(a)} | {_md_cell(b)} | {_md_cell(delta)} |"

    def num(name, a, b, fmt="{:,.0f}", unit=""):
        return row(name, fmt.format(a) + unit, fmt.format(b) + unit, ("+" if b - a >= 0 else "") + fmt.format(b - a) + unit)

    pi, ci = prev.inputs, cur.inputs
    lines = [
        "| Item | Previous | Current | Change |",
        "|---|---|---|---|",
        row("Span / load", f"{pi.span_m} m / {pi.load_kn_m or '-'} kN/m", f"{ci.span_m} m / {ci.load_kn_m or '-'} kN/m"),
        row("Grades", f"M{pi.fck:.0f} / Fe{pi.fy:.0f}", f"M{ci.fck:.0f} / Fe{ci.fy:.0f}"),
        row("Objective", pi.objective, ci.objective),
        row("Section b x D (mm)", f"{prev.b_mm:.0f} x {prev.D_mm:.0f}", f"{cur.b_mm:.0f} x {cur.D_mm:.0f}"),
        row("Main bars", f"{prev.n_bars}-{prev.bar_dia_mm}", f"{cur.n_bars}-{cur.bar_dia_mm}"),
        num("Ast provided", prev.Ast_prov_mm2, cur.Ast_prov_mm2, unit=" mm²"),
        row("Stirrups", f"{prev.stirrup_legs}L-{prev.stirrup_dia_mm}@{prev.stirrup_spacing_mm:.0f}", f"{cur.stirrup_legs}L-{cur.stirrup_dia_mm}@{cur.stirrup_spacing_mm:.0f}"),
        num("Utilisation", prev.utilization, cur.utilization, fmt="{:.2f}"),
        num("Steel", prev.cost.steel_kg, cur.cost.steel_kg, fmt="{:,.1f}", unit=" kg"),
        num("Cost (₹)", prev.cost.total, cur.cost.total),
        row("Status", prev.status, cur.status),
    ]
    return "\n".join(lines)


def build_report(rec: DesignRecord, narrative: str = "", previous: DesignRecord | None = None) -> str:
    inp = rec.inputs
    head = "✅ SAFE" if rec.passed else "❌ UNSAFE"
    parts = [
        f"# RC Beam Design — {head}",
        (
            f"**Section** b × D = **{rec.b_mm:.0f} × {rec.D_mm:.0f} mm** (d = {rec.d_mm:.0f} mm) · "
            f"**Bottom steel** {rec.n_bars}-{rec.bar_dia_mm} mm (Ast,prov {rec.Ast_prov_mm2:,.0f} mm²) · "
            f"**Stirrups** {rec.stirrup_legs}L-{rec.stirrup_dia_mm} mm @ {rec.stirrup_spacing_mm:.0f} mm c/c · "
            f"**Utilisation** {rec.utilization:.2f} · **Cost** ₹ {rec.cost.total:,.0f}"
        ),
    ]
    if narrative:
        parts.append(narrative)
    if not rec.passed:
        parts.append(
            "> No candidate passed every check within the replan limit; the closest candidate is shown. "
            "Consider a higher grade, a wider/deeper section, or a doubly reinforced design."
        )
    parts.append("## Code checks")
    parts.append("| Check | Clause | Result | Detail |\n|---|---|---|---|")
    parts[-1] += "\n" + "\n".join(
        f"| {_md_cell(c.name)} | {_md_cell(c.clause)} | {'✅ pass' if c.passed else '❌ fail'} | {_md_cell(c.detail)} |"
        for c in rec.checks
    )
    parts.append("## Calculation (IS 456:2000)")
    parts.append(
        "| # | Step | Clause | Formula | Value |\n|---|---|---|---|---|\n"
        + "\n".join(
            f"| {i} | {_md_cell(s.title)} | {_md_cell(s.clause)} | {_md_cell(s.formula)} | "
            f"{_md_cell(s.value)}{' ✅' if s.ok is True else ' ❌' if s.ok is False else ''} |"
            for i, s in enumerate(rec.steps, 1)
        )
    )
    c = rec.cost
    parts.append("## Cost estimate (indicative)")
    parts.append(
        "| Item | Quantity | Amount (₹) |\n|---|---|---|\n"
        f"| Concrete M{inp.fck:.0f} | {c.concrete_m3:.3f} m³ | {c.cost_concrete:,.0f} |\n"
        f"| Steel (main + hangers + stirrups) | {c.steel_kg:.1f} kg | {c.cost_steel:,.0f} |\n"
        f"| Formwork (sides + soffit) | {c.formwork_m2:.2f} m² | {c.cost_formwork:,.0f} |\n"
        f"| **Total** | | **{c.total:,.0f}** |"
    )
    parts.append("## Assumptions")
    parts.append("\n".join(f"- {a}" for a in rec.assumptions))
    if rec.replan_log:
        shown = rec.replan_log[:8]
        more = len(rec.replan_log) - len(shown)
        parts.append(f"## Critic: {len(rec.replan_log)} candidate(s) rejected before this one")
        parts.append("\n".join(f"- {_md_cell(r)}" for r in shown) + (f"\n- … and {more} more" if more else ""))
    if previous is not None:
        parts.append("## Change vs previous design")
        parts.append(_comparison_table(previous, rec))
    parts.append(
        "> Preliminary design aid. Detailing (curtailment, anchorage, side-face steel) and the final design "
        "must be checked and signed by a qualified structural engineer."
    )
    return "\n\n".join(parts)


def report_node(state: State) -> dict:
    rec: DesignRecord = state["design"].model_copy(
        update={"assumptions": state.get("assumptions") or [], "replan_log": state.get("replan_log") or []}
    )
    prev = state.get("previous_designs") or []
    previous = prev[-1] if (prev and state["decision"].reuse_previous) else None
    md = build_report(rec, _narrative(rec), previous)
    figures = []
    try:
        figures.append({"caption": "Cross-section (to scale)", "png": drawings.section_png(rec)})
        figures.append({"caption": "Cost vs overall depth", "png": drawings.cost_curve_png(state["candidates"], rec)})
    except Exception as e:  # figures are a nice-to-have; never fail the design for them
        md += f"\n\n*Figures unavailable: {type(e).__name__}: {e}*"
    return {"design": rec, "final_output": md, "figures": figures}


def answer_chat_node(state: State) -> dict:
    hits = knowledge.search(state["user_query"], state.get("thread_id"), k=4)
    context = "\n\n".join(f"[{h.source} — {h.heading}]\n{h.text}" for h in hits)
    msgs = _history(state)
    if context:
        msgs[-1] = {
            "role": "user",
            "content": f"Code extracts (may or may not be relevant):\n{context}\n\nQuestion: {state['user_query']}",
        }
    answer = get_llm().text(CHAT_SYSTEM, msgs, effort="medium")
    sources = [f"{h.source} — {h.heading}" for h in hits]
    if sources:
        answer += "\n\n**Retrieved:** " + "; ".join(dict.fromkeys(sources))
    return {"final_output": answer, "sources": sources, "design": None, "figures": []}


def compare_node(state: State) -> dict:
    prev = state.get("previous_designs") or []
    if len(prev) < 2:
        msg = (
            "There is nothing to compare yet: this chat has "
            f"{len(prev)} design(s). Design a beam, then ask for a variation (e.g. *same beam with M30*), "
            "and I'll compare them."
        )
    else:
        msg = "## Comparison of the last two designs\n\n" + _comparison_table(prev[-2], prev[-1])
    return {"final_output": msg, "design": None, "figures": []}


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_app():
    g = StateGraph(State)
    g.add_node("router", router_node)
    g.add_node("answer_chat", answer_chat_node)
    g.add_node("compare", compare_node)
    g.add_node("resolve_inputs", resolve_inputs_node)
    g.add_node("ask_back", ask_back_node)
    g.add_node("plan", plan_node)
    g.add_node("design", design_node)
    g.add_node("critic", critic_node)
    g.add_node("replan", replan_node)
    g.add_node("report", report_node)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", route_after_router, ["answer_chat", "compare", "resolve_inputs"])
    g.add_conditional_edges("resolve_inputs", route_after_resolve, ["ask_back", "plan"])
    g.add_conditional_edges("plan", route_after_plan, ["design", END])
    g.add_edge("design", "critic")
    g.add_conditional_edges("critic", route_after_critic, {"replan": "replan", "report": "report"})
    g.add_edge("replan", "design")
    g.add_edge("answer_chat", END)
    g.add_edge("compare", END)
    g.add_edge("ask_back", END)
    g.add_edge("report", END)
    # each replan costs 3 steps (critic -> replan -> design)
    return g.compile().with_config({"recursion_limit": 3 * MAX_REPLANS + 20})


app = build_app()


def initial_state(
    user_query: str,
    chat_history: List[Dict[str, str]] | None = None,
    previous_designs: List[DesignRecord] | None = None,
    rates: CostRates | None = None,
    thread_id: str = "default",
) -> State:
    return {
        "user_query": user_query,
        "chat_history": chat_history or [],
        "previous_designs": previous_designs or [],
        "rates": rates or CostRates(),
        "thread_id": thread_id,
        "design": None,
        "figures": [],
        "final_output": "",
    }
