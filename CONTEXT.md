# Domain glossary

The words this codebase uses, and what they mean. Code names are in `backticks`.

## Engineering (IS 456:2000)

- **Service load / unfactored load (w)**: dead + live line load in kN/m, as the user states it. By default the agent treats a load as unfactored, adds self-weight, and multiplies by γf = 1.5 (Cl 36.4.1, Table 18).
- **Factored load (wu)**: the ultimate design load. If the user says "factored" (`BeamInputs.load_is_factored`), it is used as-is.
- **Mu, Vu**: the factored design moment and shear. For a simply supported beam under UDL, Mu = wu·L²/8 and Vu = wu·L/2. A moment the user states directly is taken as Mu.
- **b, D, d**: width, overall depth, and effective depth (D − cover − stirrup − φ/2). Quantities and cost use **D**. Strength checks use **d**.
- **Nominal cover**: concrete cover to the outermost steel (the stirrups). The default is 30 mm (moderate exposure, Table 16).
- **xu, xu,max**: neutral-axis depth, and its limit for a ductile (under-reinforced) section (Cl 38.1 (f)).
- **Mu,lim**: the largest moment a singly reinforced section can carry (Annex G-1.1(c)). If Mu > Mu,lim, that section is not a candidate.
- **Ast,req / Ast,min / Ast,max / Ast,prov**: steel area required by Annex G, minimum 0.85bd/fy (Cl 26.5.1.1(a)), maximum 0.04bD (Cl 26.5.1.1(b)), and the area of the bars actually chosen.
- **pt**: 100·Ast,prov/(b·d), in %.
- **τv, τc, τc,max**: nominal shear stress, concrete shear strength (Table 19), and the shear stress cap (Table 20).
- **kt**: the Fig. 4 modification factor applied to the basic span/d ratio of 20 in the deflection check (Cl 23.2.1).

## Agent

- **BeamInputs**: what the user said. `None` means "not stated". `resolve_inputs` fills in defaults (each one is recorded as an **assumption**) or reports **missing** inputs. Missing inputs lead to an **ask-back** instead of a design.
- **Candidate**: one fully designed b×D section (a `DesignRecord`) that is feasible in flexure: Mu ≤ Mu,lim, and the bars fit in one layer. `rank_candidates` orders the candidates by the **objective** (`min_cost`, `min_steel` or `balanced`).
- **Check**: one pass/fail code check on a candidate, with its clause.
- **CalcStep**: one line of shown working (title, clause, formula, value).
- **Critic**: deterministic. It rejects a candidate that fails any check (deflection, ductility, shear limit, stirrup spacing, ...). **Replanning** moves to the next candidate. Each rejection is logged in `replan_log` and shown in the report.
- **DesignRecord**: the accepted design, with its checks, steps, cost breakdown, assumptions and replan log. Each chat keeps a list of them. **Compare** shows the last two side by side, and "same beam but …" reuses the last record's inputs.
- **Knowledge base**: BM25 keyword search over the bundled IS 456 text, split into chunks at clause headings and table captions, plus any markdown the user uploads to a chat. Chat answers cite the retrieved headings.
- **Cost rates**: indicative INR unit rates for concrete per grade, steel and formwork. They can be edited in the sidebar.
