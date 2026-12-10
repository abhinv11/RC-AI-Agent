import pytest

import RC_agent
import rc_tools
from rc_state import BeamInputs, RouterDecision


class FakeLLM:
    def __init__(self, decision: RouterDecision):
        self.decision = decision
        self.text_calls = []

    def structured(self, system, messages, schema, effort="low"):
        return self.decision

    def text(self, system, messages, effort="medium", max_tokens=8000):
        self.text_calls.append(messages)
        return "Fake answer citing Cl 40.2."


def run(decision, query="q", previous=None):
    llm = FakeLLM(decision)
    rc_tools.set_llm(llm)
    state = None
    steps = []
    for state in RC_agent.app.stream(RC_agent.initial_state(query, previous_designs=previous), stream_mode="values"):
        steps.append(state)
    return state, llm


@pytest.fixture(autouse=True)
def _reset():
    yield
    rc_tools.set_llm(None)


def test_missing_load_asks_back():
    out, _ = run(RouterDecision(intent="design", inputs=BeamInputs(span_m=6)))
    assert out["design"] is None
    assert "load" in out["final_output"]


def design_once(**kw):
    out, _ = run(RouterDecision(intent="design", inputs=BeamInputs(**kw)))
    return out


def test_design_path_produces_record_and_figures():
    out = design_once(span_m=6, load_kn_m=28, load_is_factored=True, fck=30, fy=500)
    rec = out["design"]
    assert rec is not None and rec.passed
    assert rec.Mu_knm == pytest.approx(126.0)
    assert len(out["figures"]) == 2 and all(f["png"][:4] == b"\x89PNG" for f in out["figures"])
    md = out["final_output"]
    assert "SAFE" in md and "Annex G" in md and "Table 19" in md and "Cl 23.2.1" in md
    assert any("factored" in a for a in rec.assumptions)


def test_long_span_triggers_critic_replans():
    out = design_once(span_m=7, load_kn_m=5, fck=25, fy=500)
    rec = out["design"]
    assert rec.passed
    assert len(rec.replan_log) == 4 and all("Deflection" in r for r in rec.replan_log)
    assert "Critic" in out["final_output"]


def test_reuse_previous_merges_and_compares():
    first = design_once(span_m=6, load_kn_m=25, fck=25, fy=500)["design"]
    out, _ = run(
        RouterDecision(intent="design", reuse_previous=True, inputs=BeamInputs(fck=30)),
        previous=[first],
    )
    rec = out["design"]
    assert rec.inputs.span_m == 6 and rec.inputs.load_kn_m == 25 and rec.inputs.fck == 30
    assert rec.inputs.load_is_factored is False
    assert "Change vs previous design" in out["final_output"]


def test_compare_needs_two_designs_then_tables():
    out, _ = run(RouterDecision(intent="compare"))
    assert "nothing to compare" in out["final_output"]
    a = design_once(span_m=6, load_kn_m=25)["design"]
    b = design_once(span_m=6, load_kn_m=25, fck=30)["design"]
    out, _ = run(RouterDecision(intent="compare"), previous=[a, b])
    assert "| Cost (₹) |" in out["final_output"]


def test_chat_uses_is456_retrieval():
    out, llm = run(RouterDecision(intent="chat"), query="What does Table 19 say about design shear strength of concrete?")
    assert "40.2" in out["final_output"]  # retrieved heading appended
    prompt = llm.text_calls[-1][-1]["content"]
    assert "Code extracts" in prompt and "0.48" in prompt


def test_infeasible_moment_reports_options():
    out = design_once(span_m=6, moment_knm=2000, width_mm=230)
    assert out["design"] is None
    assert "No feasible" in out["final_output"]
