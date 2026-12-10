from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List

import streamlit as st

# Streamlit Cloud: copy a secret into the environment before the SDK is created.
try:
    if not os.getenv("ANTHROPIC_API_KEY") and "ANTHROPIC_API_KEY" in st.secrets:
        os.environ["ANTHROPIC_API_KEY"] = st.secrets["ANTHROPIC_API_KEY"]
except Exception:
    pass

import knowledge  # noqa: E402
from RC_agent import app, initial_state  # noqa: E402
from rc_state import CostRates, DesignRecord  # noqa: E402

EXAMPLES = [
    "Design a simply supported RC beam, span 6 m, factored UDL 28 kN/m, M30, Fe500, minimum cost.",
    "Design a beam for 9 m span carrying 12 kN/m service load, M25 Fe500.",
    "Same beam but with M30 concrete and balanced objective.",
    "What does IS 456 say about minimum shear reinforcement?",
]

st.set_page_config(page_title="RC Beam Agent (IS 456)", layout="wide")


# -----------------------------
# Session state
# -----------------------------
def new_thread() -> str:
    tid = uuid.uuid4().hex[:12]
    st.session_state.threads[tid] = {"title": "New chat", "messages": [], "designs": [], "last": None, "logs": []}
    st.session_state.thread_id = tid
    return tid


if "threads" not in st.session_state:
    st.session_state.threads = {}
    st.session_state.rates = CostRates()
    new_thread()

thread_id: str = st.session_state.thread_id
thread: Dict[str, Any] = st.session_state.threads[thread_id]


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("RC Beam Agent")
    if st.button("➕ New chat", width="stretch"):
        new_thread()
        st.rerun()

    if not os.getenv("ANTHROPIC_API_KEY"):
        st.warning("ANTHROPIC_API_KEY is not set. Add it to `.env` or Streamlit secrets.")

    st.subheader("Reference documents")
    st.caption("IS 456:2000 is built in. Upload extra markdown/text for this chat.")
    up = st.file_uploader("Upload markdown", type=["md", "markdown", "txt"], label_visibility="collapsed")
    known = {f["filename"] for f in knowledge.thread_files(thread_id)}
    if up is not None and up.name not in known:
        try:
            info = knowledge.ingest(up.getvalue(), thread_id, up.name)
            st.success(f"Indexed {info['filename']} ({info['chunks']} chunks)")
        except Exception as e:
            st.error(str(e))
    for f in knowledge.thread_files(thread_id):
        st.caption(f"📄 {f['filename']} · {f['chunks']} chunks")

    with st.expander("Cost rates (₹, indicative)"):
        r: CostRates = st.session_state.rates
        for g in sorted(r.concrete_per_m3):
            r.concrete_per_m3[g] = st.number_input(f"Concrete M{g} per m³", min_value=0.0, value=float(r.concrete_per_m3[g]), step=100.0, key=f"rate_c{g}")
        r.steel_per_kg = st.number_input("Steel per kg", min_value=0.0, value=float(r.steel_per_kg), step=1.0, key="rate_s")
        r.formwork_per_m2 = st.number_input("Formwork per m²", min_value=0.0, value=float(r.formwork_per_m2), step=10.0, key="rate_f")

    st.subheader("Chats")
    for tid, t in reversed(list(st.session_state.threads.items())):
        label = ("▶ " if tid == thread_id else "") + t["title"][:40]
        if st.button(label, key=f"t-{tid}", width="stretch"):
            st.session_state.thread_id = tid
            st.rerun()


# -----------------------------
# Chat
# -----------------------------
st.title("RC Beam Design Agent · IS 456:2000")
st.caption(
    "Simply supported, singly reinforced rectangular beams under UDL. Claude understands the request; "
    "a deterministic IS 456 engine does every calculation and shows its working."
)


def render_message(msg: Dict[str, Any]) -> None:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        figs = msg.get("figures") or []
        if figs:
            cols = st.columns(len(figs))
            for col, fig in zip(cols, figs):
                col.image(fig["png"], caption=fig["caption"], width="stretch")


for m in thread["messages"]:
    render_message(m)

pending = None
if not thread["messages"]:
    st.markdown("**Try one of these:**")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex-{i}", width="stretch"):
            pending = ex

user_input = st.chat_input("Describe the beam (span, load, grades) or ask an IS 456 question") or pending

if user_input:
    history: List[Dict[str, str]] = [{"role": m["role"], "content": m["content"]} for m in thread["messages"]]
    thread["messages"].append({"role": "user", "content": user_input})
    if thread["title"] == "New chat":
        thread["title"] = user_input
    render_message(thread["messages"][-1])

    state = initial_state(
        user_input,
        chat_history=history,
        previous_designs=list(thread["designs"]),
        rates=st.session_state.rates.model_copy(deep=True),
        thread_id=thread_id,
    )
    final: Dict[str, Any] = {}
    logs: List[str] = []
    with st.chat_message("assistant"):
        status = st.status("Working…", expanded=False)
        try:
            for mode, chunk in app.stream(state, stream_mode=["updates", "values"]):
                if mode == "updates":
                    for node in chunk:
                        logs.append(f"node: {node}")
                        if node not in ("design", "critic", "replan"):
                            status.write(f"✔ {node}")
                else:
                    final = chunk
            status.update(label="Done", state="complete")
        except Exception as e:
            status.update(label="Error", state="error")
            final = {"final_output": f"⚠️ {type(e).__name__}: {e}"}
            logs.append(f"error: {type(e).__name__}: {e}")

    reply = {"role": "assistant", "content": final.get("final_output") or "No output.", "figures": final.get("figures") or []}
    thread["messages"].append(reply)
    rec = final.get("design")
    if isinstance(rec, DesignRecord):
        thread["designs"].append(rec)
    thread["last"] = final
    thread["logs"].extend(logs)
    st.rerun()


# -----------------------------
# Details
# -----------------------------
last = thread.get("last") or {}
designs: List[DesignRecord] = thread["designs"]
if designs or thread["logs"]:
    st.divider()
    summary_tab, calc_tab, hist_tab, logs_tab = st.tabs(["Latest design", "Calculation steps", "Design history", "Logs"])
    with summary_tab:
        if not designs:
            st.info("No design in this chat yet.")
        else:
            d = designs[-1]
            c = st.columns(5)
            c[0].metric("Section b×D", f"{d.b_mm:.0f}×{d.D_mm:.0f} mm")
            c[1].metric("Bottom bars", f"{d.n_bars}-{d.bar_dia_mm} mm")
            c[2].metric("Stirrups", f"{d.stirrup_legs}L-{d.stirrup_dia_mm}@{d.stirrup_spacing_mm:.0f}")
            c[3].metric("Utilisation", f"{d.utilization:.2f}")
            c[4].metric("Cost", f"₹ {d.cost.total:,.0f}", d.status)
            st.dataframe(
                [{"Check": k.name, "Clause": k.clause, "Pass": "✅" if k.passed else "❌", "Detail": k.detail} for k in d.checks],
                hide_index=True,
            )
    with calc_tab:
        if designs:
            st.dataframe(
                [{"Step": s.title, "Clause": s.clause, "Formula": s.formula, "Value": s.value,
                  "OK": "" if s.ok is None else ("✅" if s.ok else "❌")} for s in designs[-1].steps],
                hide_index=True,
            )
            st.download_button(
                "Download design (JSON)", designs[-1].model_dump_json(indent=2), file_name="rc_beam_design.json"
            )
    with hist_tab:
        if designs:
            st.dataframe(
                [{"#": i + 1, "Span (m)": x.inputs.span_m, "Load": x.inputs.load_kn_m, "Grades": f"M{x.inputs.fck:.0f}/Fe{x.inputs.fy:.0f}",
                  "Section": f"{x.b_mm:.0f}×{x.D_mm:.0f}", "Bars": f"{x.n_bars}-{x.bar_dia_mm}", "Util.": round(x.utilization, 2),
                  "Cost (₹)": round(x.cost.total), "Status": x.status} for i, x in enumerate(designs)],
                hide_index=True,
            )
    with logs_tab:
        st.code("\n".join(thread["logs"][-200:]) or "(empty)")
