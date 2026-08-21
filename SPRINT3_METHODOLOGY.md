# Sprint 3 Deliverable — MILP Formulation & Logic
**Owner:** Sharon (Operations Research Lead) · **Sections IV–V** · Summer 2026

---

# Part A — Methodology Documentation: Why Mixed-Integer Linear Programming

## A.1 The two structural facts that fix the model class

The choice of MILP is not stylistic. It is forced by two properties of the course-assignment problem, and every alternative either violates one of them or pays for handling it.

### Fact 1 — The decisions are discrete and binary

The atomic decision is: *is student `i` enrolled in course `c`?* The answer is yes or no. There is no such thing as being 0.6 enrolled in a class. We encode this directly:

$$x_{ic} \in \{0, 1\}, \qquad x_{ic} = 1 \iff \text{student } i \text{ is assigned to course } c$$

The binary domain is what carries the real-world semantics. It is also the source of the problem's difficulty: a continuous variable can be solved by calculus, but an integer variable requires combinatorial search. The `{0,1}` restriction is therefore both the reason the model is faithful and the reason it is non-trivial to solve.

**Why not just round a continuous solution?** A tempting shortcut is to let `x` range over `[0,1]`, solve the easy continuous problem, and round. This fails: the continuous optimum routinely lands on fractional values (e.g. `x = 0.5` for two students splitting one seat), and rounding a fractional assignment can violate capacity, unit, and conflict constraints simultaneously. Rounding gives no feasibility guarantee. The integrality must be enforced *inside* the optimization, not bolted on afterward — which is exactly what the "Integer" in MILP provides.

### Fact 2 — Every administrative rule is linear

A constraint is linear if it is a weighted sum of decision variables compared against a constant. Every rule the registrar gave us has this form:

| Rule | Linear expression |
|---|---|
| Room holds `U_c` seats | $\sum_i x_{ic} \le U_c$ |
| Student takes ≤ 12 units | $\sum_c u_c\, x_{ic} \le 12$ |
| Two courses clash | $x_{i,c_1} + x_{i,c_2} \le 1$ |
| Minimum course load | $\sum_c x_{ic} \ge L$ |
| Reserve seats for a major | $\sum_{i \notin M} x_{ic} \le U_c - q_c$ |

Each is a sum of `(constant × variable)` on one side and a constant on the other. No rule requires a product of two decisions, a ratio, a maximum, or any curved relationship. The administrative world is, structurally, a world of linear inequalities.

## A.2 Why linearity is worth protecting

Linearity is not merely convenient — it determines whether the problem is solvable at scale.

A **linear** objective and constraints define a feasible region that is a *polytope* (a convex, flat-faced solid). When we temporarily drop the integrality requirement — the **LP relaxation** — the resulting continuous problem is convex and solves in low-order polynomial time, and its optimum is a rigorous **upper bound** on the true integer optimum.

The CBC solver exploits this through **branch and bound**:

1. Solve the LP relaxation for an upper bound.
2. Take a variable that came out fractional, and branch: one subproblem forces it to 0, the other to 1.
3. Recurse. Any branch whose relaxation bound is already worse than the best integer solution found so far is pruned without exploration.

This procedure is only efficient because the relaxation is (a) fast to solve and (b) a tight bound — both of which are consequences of linearity. Our 250-student instance closes in **0.5 seconds** with 1,241 binary variables precisely because the polytope structure lets the solver prune the vast majority of the $2^{1241}$ combinatorial space without visiting it.

**The cost of abandoning linearity.** If any rule were nonlinear — say a bonus term $x_{iA}\cdot x_{iB}$ for taking two complementary courses — the model becomes a Mixed-Integer *Quadratic* Program. The relaxation is no longer a simple convex LP, the bounds weaken, and solve times degrade by orders of magnitude. **We keep the objective and constraints strictly linear so that the problem stays in the one class we can solve reliably and fast.** Where a genuinely nonlinear preference exists (lecture/lab complementarity), we capture it with a linear *constraint* rather than a nonlinear *objective term* — see Part B.3.

## A.3 Why not the alternatives

| Approach | Why rejected |
|---|---|
| **Static Excel survey** | No optimization at all; "cheap talk," no feasibility enforcement. |
| **Gale–Shapley deferred acceptance** | Excellent strategy-proofness and a clean ordinal UI, but the algorithm cannot represent combinatorial side-constraints — unit caps, lecture/lab bundling, overlapping-schedule exclusions — without failing to converge. |
| **First-come-first-served** | Rewards refresh-speed, not preference; creates the concurrency stampede Section VI is built to avoid. |
| **MIQP / nonlinear** | Can express richer preferences but sacrifices the fast, bounded solve that linearity buys. |

Our resolution is the hybrid stated in Section IV: **keep Gale–Shapley's ordinal ranked-choice interface** (students submit a simple preference order) **and replace its matching engine with a MILP backend** that can honor the full constraint set. The UI is ordinal and student-friendly; the engine is a linear program that treats every administrative rule as a hard inequality.

## A.4 One-paragraph summary for the log

> We model course assignment as a Mixed-Integer Linear Program because the problem is defined by binary decisions (enrolled / not) and linear administrative rules (capacity, units, conflicts, quotas). Integrality makes the assignment faithful to reality; linearity makes it solvable — the LP relaxation gives branch-and-bound a tight, fast bound, letting CBC assign 250 students across a $2^{1241}$ decision space in half a second. Nonlinear formulations could express richer preferences but would forfeit this guarantee, so wherever a rule appears nonlinear (lecture/lab complementarity) we encode it as a linear coupling constraint rather than a nonlinear objective term.
