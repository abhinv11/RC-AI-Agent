# RC Beam Design Agent (IS 456:2000)

**Deployed (v0.1):** [rc-ai-agent.streamlit.app](https://rc-ai-agent.streamlit.app/)

A chat assistant for preliminary design of **simply supported, singly reinforced rectangular RC beams under UDL**, to IS 456:2000. You describe the beam in plain English. **Claude** reads the request and answers code questions. A **deterministic, unit-tested IS 456 engine** does every calculation and shows its working with clause references.

> The LLM never computes a design number. Every value in the report comes from `iiti_project/is456.py`.

## What you get

- **Correct design.** The engine designs for flexure (Annex G, with the Mu,lim cap and the ductility check), minimum and maximum steel, bars that fit the width (Cl 26.3.2), shear stirrups (Table 19/20, Cl 40.4, minimum and maximum spacing), and deflection by span/d with kt (Cl 23.2.1).
- **Optimisation.** It searches widths 230–400 mm and depths in 25 mm steps for minimum cost, minimum steel or a balance of the two. The cost covers concrete, steel (main bars, hangers and stirrups) and formwork, at rates you can edit in the sidebar.
- **Critic.** Candidates that fail a check (often deflection or ductility) are rejected, and the agent moves on to the next one. The report lists every rejection.
- **Show your work.** You get a table of code checks, step-by-step calculations with formulas and clauses, a cost table, and the full list of assumptions.
- **Drawings.** A to-scale cross-section and a cost-vs-depth curve, drawn with matplotlib from the actual design.
- **Conversation.** If an input is missing, the agent asks for it instead of guessing. "Same beam but M30" reuses your earlier inputs and shows what changed. "Compare" gives a side-by-side table of the last two designs.
- **IS 456 Q&A.** Code questions are answered from the bundled IS 456 text (BM25 search over clauses and tables), with citations. You can upload your own markdown notes to a chat.

## Architecture

```mermaid
flowchart LR
    Q[User message + chat history] --> R[router<br/>Claude: intent + inputs]
    R -->|chat| A[answer_chat<br/>BM25 IS 456 + Claude]
    R -->|compare| C[compare<br/>last two designs]
    R -->|design| I[resolve_inputs<br/>defaults + assumptions]
    I -->|missing span/load| K[ask_back]
    I -->|ok| P[plan<br/>rank candidates by objective]
    P --> D[design<br/>take candidate i]
    D --> CR{critic<br/>all checks pass?}
    CR -->|no: replan i+1| D
    CR -->|yes| RP[report<br/>markdown + drawings + Claude summary]
```

| File | Role |
|---|---|
| `iiti_project/is456.py` | Pure IS 456 engine: input resolution, Annex G flexure, Tables 19/20 shear, deflection, bar selection, cost, candidate ranking, critic |
| `iiti_project/RC_agent.py` | LangGraph state machine and report builder |
| `iiti_project/rc_state.py` | Domain types: `BeamInputs`, `DesignRecord`, `Check`, `CalcStep`, `CostRates` |
| `iiti_project/knowledge.py` | BM25 knowledge base (IS 456 plus per-chat uploads) |
| `iiti_project/drawings.py` | Section and cost-curve figures (PNG in memory) |
| `iiti_project/rc_tools.py` | Claude wrapper (official `anthropic` SDK, structured outputs) |
| `iiti_project/RC_agent_frontend.py` | Streamlit UI |
| `tests/` | Engine tests against hand calculations and code tables, plus graph tests with a fake LLM |

See [CONTEXT.md](CONTEXT.md) for the domain glossary.

## Conventions you should know

- **Loads are treated as service (unfactored) loads** unless you say "factored". For service loads the agent adds self-weight (25 kN/m³ × b × D) and applies γf = 1.5. Say "including self-weight" to skip the self-weight addition.
- A moment you give directly is taken as the **factored** Mu. Shear is then derived assuming a UDL.
- The defaults are M25, Fe500, 30 mm nominal cover (moderate exposure) and minimum cost. Each default used is listed under *Assumptions*.
- The bars are one layer, with 2-legged 8 mm stirrups (fy capped at 415 for shear, Cl 40.4) and 2-10 mm hanger bars.

## Setup

```bash
uv sync                      # or: python -m venv .venv && pip install -r requirements.txt
cp .env.example .env         # then set ANTHROPIC_API_KEY
streamlit run iiti_project/RC_agent_frontend.py
```

The default model is `claude-opus-5-5`; set `ANTHROPIC_MODEL` in `.env` to change it. On Streamlit Cloud, add `ANTHROPIC_API_KEY` under *App settings → Secrets*. The app reads `requirements.txt`.

## Tests

```bash
uv run pytest -q             # or: .venv/bin/python -m pytest -q
```

The engine tests check results against hand calculations and code tables: Mu,lim for M20/Fe415 is 101.5 kN·m, Table 19 values, kt against Fig. 4, factored vs unfactored loads, bars-fit rejection, and deflection failure. The graph tests use a fake LLM. They cover ask-back, design, replanning, reuse with comparison, chat retrieval and infeasible sections.

## Example prompts

1. `Design a simply supported RC beam, span 6 m, factored UDL 28 kN/m, M30, Fe500, minimum cost.`
2. `Same beam but with M25 concrete and balanced objective.` (the report shows the change vs the previous design)
3. `Design a beam for 7 m span carrying 5 kN/m service load.` (deflection governs, and the critic log shows the rejected sections)
4. `Compare the last two designs.`
5. `What does IS 456 say about minimum shear reinforcement?`

## Limitations

- Simply supported, rectangular, **singly reinforced**, UDL only. Continuous beams, flanged sections, doubly reinforced sections and point loads are out of scope.
- Shear is designed for the support shear along the whole span (conservative). Curtailment, anchorage, side-face steel and crack-width checks are not done.
- Costs are indicative unit rates, not a bill of quantities.
- **This is a preliminary design aid. The final design must be checked and signed by a qualified structural engineer.**

## What changed in v0.2 (Claude Code hackathon)

- **LLM.** Switched from OpenAI to **Claude** (official SDK, structured outputs, server-side refusal fallbacks). Claude no longer produces any design numbers.
- **Engineering bugs fixed:**
  - The load could be factored twice.
  - Cost used effective depth `d` instead of `D`.
  - There was no Mu,lim cap or Ast,max check.
  - The code check used required steel instead of provided steel.
  - The rebar fallback could report 0 mm² of steel provided.
  - Only flexure and minimum steel were checked; shear stirrups and deflection are now designed and checked too.
- **App bugs fixed:**
  - The graph ran twice per message.
  - Images were cached under a fixed filename and shared across all designs; they are replaced by deterministic drawings.
  - Sidebar defaults were used without telling the user; the agent now asks for missing inputs.
  - "Compare" scraped numbers from the previous answer's markdown; designs are now stored as structured records.
  - A research stub overwrote real results; the research path is removed.
  - The critic described in the docs did not exist; it is now implemented.
- **Retrieval.** OpenAI embeddings + FAISS are replaced by BM25 over the bundled IS 456 text, so retrieval needs no API key. Unused dependencies (Tavily, DuckDuckGo, Gemini, MCP adapters, SQLite checkpointer) are removed.
- **Tests.** Added 29 tests.
