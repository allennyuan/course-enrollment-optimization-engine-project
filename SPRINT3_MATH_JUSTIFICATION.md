# Sprint 3 Deliverable — Mathematical Justification
**Owner:** Sharon (Operations Research Lead) · **Sections IV–V** · Summer 2026

Two questions raised in review, answered formally:
1. Why the specific utility weights, and what do the 100 → 80 → 60 gaps enforce?
2. Why is the lecture/lab co-requisite a *linear coupling* constraint, and why is it valid?

---

# Part B.1 — The Utility Weights: What the Gaps Enforce

## The mapping

The UI collects an **ordinal** ranking. The objective needs a **cardinal** coefficient $w_{ic}$. We use the linear schedule:

$$\text{Rank } 1 \to 100,\quad 2 \to 80,\quad 3 \to 60,\quad 4 \to 40,\quad 5 \to 20,\quad \text{unranked} \to 0$$

Each of the three design properties below is a deliberate, checkable consequence of this schedule.

## Property 1 — Strict monotonicity enforces truthful preference *within* a student

The gaps are constant and positive:

$$w_1 - w_2 = w_2 - w_3 = \dots = 20 > 0 \;\Longrightarrow\; w_1 > w_2 > w_3 > w_4 > w_5 > 0$$

**Claim.** For a single student choosing between two courses they could equally hold, the solver always takes the higher-ranked one.

**Why.** The objective contribution of assigning course `c` to student `i` is exactly $w_{ic}$. Between two otherwise-interchangeable courses, the solver gains more welfare from the one with the larger weight, and a strictly decreasing schedule guarantees the higher rank always carries the larger weight. *Verified:* given a one-course budget over ranks 1–5, the solver selects rank 1.

This is the mechanical basis of the honesty argument in Section IV. Because coefficients scale *with* the reported rank, a student who games the system by listing a safety course as Rank 1 will be *assigned that safety course* — the solver optimizes the ranking it was handed. Truthful ranking is the student's best response.

**Key point for the reviewer:** the *exact* gap of 20 is not what enforces this. *Any* strictly decreasing positive sequence enforces within-student preference. The gap size does its real work in Properties 2 and 3.

## Property 2 — Equal (linear) spacing encodes "breadth over peak"

Because utility is **additively separable** — a schedule's value is the sum of its courses' weights — the spacing decides how the model trades one good course against several mediocre ones.

With additive weights, the solver prefers giving a student the bundle $\{j,k\}$ over their Rank-1 alone whenever $w_j + w_k > w_1$. Under our schedule:

$$w_2 + w_3 = 80 + 60 = 140 \;>\; 100 = w_1$$

So the model will prefer to give a student their **2nd + 3rd choices together** rather than their **1st choice alone**. This is not an accident of implementation — it is what equal spacing *means*. It expresses a departmental value: **fill more seats at solid satisfaction rather than concentrate satisfaction on peak preferences.**

The alternative stance — "a student's top choice is sacred and should never be traded for lower ones" — is also expressible, but requires a **super-increasing (convex/geometric)** schedule:

$$w_1 > w_2 + w_3 + w_4 + w_5 = 200 \;\Longrightarrow\; w_1 \ge 201$$

e.g. $100/50/25/12/6$. Under such a schedule the solver protects first choices aggressively, at the cost of leaving more students with nothing.

**We chose linear spacing deliberately, and it is a policy lever, not a constant of nature.** It is exposed as `rank_points` in the solver configuration so the department can adopt a convex schedule if "protect the top choice" becomes the preferred policy. The log should state the choice explicitly rather than presenting 100/80/60/40/20 as self-evident.

## Property 3 — Scale-invariance, and the seniority interaction

**Scale-invariance.** Multiplying every weight by a positive constant leaves the optimal assignment unchanged (it rescales the objective uniformly). Only the *relative* gaps carry meaning. This is why the absolute values (100, not 10 or 1000) are immaterial — what matters is the ratio structure.

**The seniority multiplier has a consequence that must be documented.** A graduating student's weights are scaled by $\sigma = 1.5$. Cross-multiplying against a non-graduating student's Rank-1 (weight 100):

| Senior's rank | Weighted value $1.5 \times w$ | vs. junior's Rank-1 (100) |
|---|---|---|
| 1 | 150 | senior wins |
| **2** | **120** | **senior wins** |
| 3 | 90 | junior wins |
| 4 | 60 | junior wins |

Because $1.5 \times 80 = 120 > 100$, **a graduating student's 2nd choice outranks a non-graduating student's 1st choice**, but the priority flips back at rank 3 ($1.5 \times 60 = 90 < 100$). So `σ = 1.5` combined with 20-point spacing operationally means: *"seniors win contested seats down to their 2nd choice, and no further."* This crossover point is a joint consequence of two independently chosen numbers (1.5 and the spacing) and should be a stated, intentional policy rather than an emergent surprise. If the department wants seniors to win only their 1st choice, either lower σ below 1.25 or widen the top gap.

## Summary table

| Design property | Mathematical form | What it guarantees |
|---|---|---|
| Strict monotonicity | $w_1 > w_2 > \dots > w_5 > 0$ | Higher rank always preferred, within a student → truthful ranking is optimal |
| Linear (equal) spacing | $w_k - w_{k+1} = 20$ const. | Breadth over peak: $w_2+w_3 > w_1$ |
| Scale-invariance | optimum invariant under $w \to \alpha w$ | Only relative gaps matter; absolute scale is free |
| Seniority coupling | $\sigma = 1.5$ | Seniors win contested seats to their 2nd choice ($1.5\cdot 80 > 100$) |

---

# Part B.2 — The Lecture/Lab Co-requisite as a Linear Coupling Constraint

## The preference being modeled is nonlinear

A lecture and its required lab are **complements**: the pair is valuable, but half the pair is worthless (a lab with no lecture, or a lecture whose lab you cannot attend, does not satisfy the requirement). Formally, the value function is *not* additive:

$$U(\{\text{lec}, \text{lab}\}) \;>\; U(\text{lec}) + U(\text{lab})$$

Naïvely, capturing this requires a **bilinear** bonus term in the objective — a reward $b \cdot x_{i,\text{lec}} \cdot x_{i,\text{lab}}$ that pays out only when both are 1. But a product of two decision variables is nonlinear, and (per Part A.2) adding it would push the model out of MILP into the harder MIQP class.

## The linear encoding

Instead of rewarding the pair in the objective, we **constrain** the pair to move together (Eq 7):

$$x_{i,\text{lec}} - x_{i,\text{lab}} = 0$$

This is a linear equality — a weighted sum of two variables set equal to a constant. It preserves the LP structure entirely.

## Why it is valid — the exhaustive argument

Both variables are binary, so there are only four candidate states. The constraint admits exactly the two coherent ones:

| $x_{\text{lec}}$ | $x_{\text{lab}}$ | $x_{\text{lec}} - x_{\text{lab}}$ | Feasible? | Meaning |
|:---:|:---:|:---:|:---:|---|
| 0 | 0 | 0 | ✅ | take neither — coherent |
| 1 | 1 | 0 | ✅ | take both — coherent |
| 1 | 0 | +1 | ❌ blocked | lecture without lab — forbidden |
| 0 | 1 | −1 | ❌ blocked | lab without lecture — forbidden |

The two incoherent half-bundles produce a nonzero difference and are eliminated by the equality. Curriculum integrity is enforced **by construction**, not by post-processing — the solver can never *propose* a half-bundle. *Verified against all four states.*

## Answering the review point: "those two variables aren't in the model"

Correct — in the Spring 2026 catalog there are no paired sections, so this constraint currently generates **zero rows**. It is retained in the formulation because Section IV describes the model in general, and IEOR does run lecture+lab courses in other terms. The implementation handles variable existence explicitly, and this is where validity actually lives:

| Situation | What is emitted | Rationale |
|---|---|---|
| Both `lec` and `lab` variables exist | $x_{i,\text{lec}} - x_{i,\text{lab}} = 0$ | The standard coupling above. |
| Only one of the pair is reachable | Force the existing one to **0** | If the lab is full / cancelled / prereq-blocked, the lecture must also be blocked — otherwise a half-bundle slips through. |
| Neither is reachable | No constraint | Never reference a non-existent variable. |

The middle row is the subtle case the reviewer is pointing at: writing the equality alone is undefined when only one variable exists, so the code substitutes the equivalent single-variable constraint $x = 0$. This guarantees we never emit a constraint over a variable that was never created.

**One documented consequence.** When lab capacity is smaller than lecture capacity, the equality correctly drags lecture enrollment *down* to the lab's limit — the bundle is only as available as its scarcest half. This is the intended behavior, but it means lecture seats can legitimately sit empty, which should not be misread as under-filling in the fill-rate report.

**Honest caveat.** Because no lecture/lab pairs exist in the current data, this logic is validated only against constructed unit tests (both-present, one-present, neither-present), never against a live paired offering. That verification gap should close the first term a real corequisite appears.

---

## Deliverable status

Both Sprint 3 items complete:
- ✅ **Methodology Documentation** — [SPRINT3_METHODOLOGY.md](SPRINT3_METHODOLOGY.md): binary discreteness + strict linearity, why they force MILP, why linearity is worth protecting.
- ✅ **Math Justification** — this document: the utility-weight gaps (monotonicity, breadth-over-peak, scale-invariance, seniority crossover) and the linear coupling constraint for lecture/lab co-requisites (validity by exhaustion, plus the variable-existence handling).

All numeric claims verified computationally against the solver.
