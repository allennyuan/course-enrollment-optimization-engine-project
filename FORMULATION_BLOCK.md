## 4. The Integrated MILP Mathematical Formulation Block

All administrative and curricular rules are consolidated into a unified global optimization model.

### Notation convention

Every symbol below is a Latin letter — no Greek characters, and no quantity is distinguished from another only by letter case. Course capacity and course units, previously $U_c$ and $u_c$, are now $s_j$ (seats) and $u_j$ (units); the seniority multiplier, previously $\sigma_i$, is now $g_i$ (graduating). Set membership follows one pattern throughout: student $i \in I$, course $j \in J$.

### Sets

| Symbol | Definition |
|---|---|
| $I$ | all participating students, indexed by $i$ |
| $J$ | all available elective courses, indexed by $j$ |
| $T$ | course pairs with overlapping meeting times, $(j, k)$ with $j, k \in J$ |
| $C$ | corequisite course pairs (lecture, lab), $(j, k)$ with $j, k \in J$ |
| $M \subseteq I$ | students in the Master of Analytics program |
| $P_i \subseteq J$ | courses student $i$ does not meet the prerequisites for |

### Parameters

| Symbol | Definition |
|---|---|
| $w_{ij}$ | preference weight assigned by student $i$ to course $j$ (Rank 1 = 100, 2 = 80, 3 = 60, 4 = 40, 5 = 20, unranked = 0) |
| $g_i$ | seniority multiplier — 1.5 for graduating students, 1 otherwise |
| $s_j$ | classroom seat capacity of course $j$ |
| $u_j$ | academic unit value of course $j$ |
| $q_j$ | minimum seats reserved for MAnalytics students in course $j$ |
| $B$ | maximum Phase 1 unit budget (default $B = 12$) |
| $L$ | minimum required course load |
| $h_i$ | best utility student $i$ could achieve with no competition — Sprint 3 fairness extension |
| $a$ | equity weight, blending utilitarian and egalitarian objectives — Sprint 3 fairness extension |
| $N$ | normalising constant $\sum_i g_i h_i$, putting the floor term on the welfare scale — Sprint 3 fairness extension |
| $d_j$ | predicted melt rate of course $j$ — Sprint 3 ML extension |
| $v_j$ | virtual (melt-adjusted) capacity of course $j$ — Sprint 3 ML extension |

### Decision variables

$$x_{ij} = 1 \text{ if student } i \text{ is assigned to course } j, \text{ and } 0 \text{ otherwise}$$

$$f = \text{the satisfaction floor — the worst-off student's normalised satisfaction (Sprint 3)}$$

### The block

$$\textbf{maximize} \quad \sum_{i \in I} \sum_{j \in J} g_i \, w_{ij} \, x_{ij} \qquad \text{(1) weighted social welfare}$$

**subject to**

$$\sum_{i \in I} x_{ij} \le s_j \qquad \forall j \in J \qquad \text{(2) classroom capacity}$$

$$\sum_{j \in J} u_j \, x_{ij} \le B \qquad \forall i \in I \qquad \text{(3) Phase 1 unit cap}$$

$$x_{ij} + x_{ik} \le 1 \qquad \forall i \in I, \; \forall (j, k) \in T \qquad \text{(4) time conflicts}$$

$$\sum_{j \in J} x_{ij} \ge L \qquad \forall i \in I \qquad \text{(5) minimum course load}$$

$$x_{ij} = 0 \qquad \forall i \in I, \; \forall j \in P_i \qquad \text{(6) prerequisites}$$

$$x_{ij} - x_{ik} = 0 \qquad \forall i \in I, \; \forall (j, k) \in C \qquad \text{(7) corequisite bundling}$$

$$\sum_{i \notin M} x_{ij} \le s_j - q_j \qquad \forall j \in J \qquad \text{(8) major reservations}$$

$$f \cdot h_i \le \sum_{j \in J} w_{ij}\, x_{ij} \qquad \forall i \in I \text{ with } h_i > 0 \qquad \text{(9) satisfaction floor}$$

$$x_{ij} \in \{0, 1\} \qquad \forall i \in I, \; \forall j \in J \qquad \text{(integrality)}$$

### Notes so the block matches the backend

**(3) Unit cap.** $B = 12$ is the total Phase 1 budget. Mandatory core coursework (e.g. the 3-unit INDENG 243) is charged first, so the effective elective budget is $B - u_{core} = 9$ units in Spring 2026. This is the origin of the 4-course-minimum infeasibility: four electives need at least 12 units, and only 9 remain.

**(6) Prerequisites.** Written as forced-zeroing for the formal statement; the backend enforces it structurally by never creating the variable $x_{ij}$ for $j \in P_i$. Identical feasible region, fewer columns.

**(7) Corequisite bundling.** With both variables binary, the equality admits only $(0,0)$ and $(1,1)$, so a lecture can never be assigned without its lab. This is how a genuinely nonlinear complementarity is captured by a linear constraint rather than a nonlinear objective term. The Spring 2026 catalog contains no paired sections, so this constraint currently generates zero rows; it is retained because the model is stated in general form.

**(8) Major reservations.** Stated in reserved-seat form (cap non-MAnalytics enrollment at $s_j - q_j$), which is always feasible. The literal quota $\sum_{i \in M} x_{ij} \ge q_j$ is equivalent when enough MAnalytics students rank the course, but becomes infeasible otherwise — INDENG 230 reserves 66 of 130 seats, so this substitution is load-bearing, not cosmetic.

### Sprint 3 extension — the fairness objective

**The problem with Eq 1 as written.** The objective is *utilitarian*: it maximises the aggregate and is therefore indifferent to how that aggregate is distributed. With two students and a fixed total of 300 utility points, the model scores $(200, 100)$ and $(150, 150)$ identically. Nothing in Eq 1 expresses a preference for the second, even though the first prioritises one student at the other's direct expense.

This is not a defect of the solver — it is what "maximise the sum" means. Fixing it requires adding a term that sees individuals, not just the total.

**Why raw utility is the wrong thing to equalise.** A student who ranked five courses can reach 300 points; a student who ranked two tops out at 180. Comparing their raw totals would permanently label the second student "worse off" and the fairness term would chase a gap that no assignment can close. We therefore normalise each student against *their own* ceiling.

Let $h_i$ be the best utility student $i$ could achieve with no competition — the highest-scoring bundle of their ranked courses that fits the unit budget and has no internal time conflict. Their **satisfaction ratio** is then

$$r_i = \frac{1}{h_i}\sum_{j \in J} w_{ij}\, x_{ij} \qquad \in [0, 1]$$

which asks the right question: *what fraction of the best you could possibly have done did you actually get?*

**The maximin term, kept linear.** We want to reward $\min_i r_i$, but $\min$ is not a linear function. The standard reformulation introduces one auxiliary variable $f$ (the satisfaction floor), bounds it below every student's ratio, and rewards it in the objective. The solver then pushes $f$ up to $\min_i r_i$ on its own:

$$f \le r_i \qquad \forall i \in I \qquad \text{(9) satisfaction floor}$$

Multiplying through by the constant $h_i$ keeps it in standard linear form:

$$f \cdot h_i \le \sum_{j \in J} w_{ij}\, x_{ij} \qquad \forall i \in I \text{ with } h_i > 0$$

**The blended objective.** Eq 1 is replaced by a weighted combination of the utilitarian and egalitarian goals, governed by a single policy parameter $a \in [0,1]$:

$$\textbf{maximize} \quad (1 - a) \sum_{i \in I} \sum_{j \in J} g_i\, w_{ij}\, x_{ij} \;+\; a \cdot N \cdot f \qquad \text{(1-prime) blended welfare}$$

where $N = \sum_{i \in I} g_i h_i$ is a constant that puts the floor term on the same scale as total welfare, so $a$ reads as a true 0–1 blend. At $a = 0$ the model is exactly the original utilitarian formulation; at $a = 1$ it is pure Rawlsian maximin. The model remains a MILP throughout — $f$ is one continuous variable and Eq 9 is $|I|$ linear inequalities.

**Empirical trade-off (Spring 2026, 250 students).** Re-solved at matched solver settings (0.1% gap tolerance, both runs terminating at proven optimality):

| $a$ | Total welfare | Worst-off $r_i$ | 10th pct | Gini | Got Rank 1 |
|---|---|---|---|---|---|
| 0.00 (utilitarian) | 64,340 | **0.58** | 0.78 | 0.048 | 94.0% |
| 0.25 (blended) | 64,730 | **0.73** | 0.83 | 0.040 | 96.4% |

The worst-served student rises from 58% to 73% of their achievable satisfaction, the Gini coefficient falls, and first-choice satisfaction *improves* — at no measurable aggregate cost.

Two honest caveats on that last claim. Raw welfare is not identical to the objective (which nets out the minimum-load and quota slack penalties), so the two runs are not optimising the same quantity and small welfare differences between them are not meaningful. And a 0.1% gap tolerance is itself worth roughly ±64 points here. The defensible statement is therefore **the floor rises substantially at negligible aggregate cost**, not that fairness is strictly free.

A separate run at $a = 1.0$ (pure maximin) was *worse* on every distributional measure except the floor — 10th percentile 0.75, Gini 0.054 — because maximin optimises only the single worst-off student and is indifferent to everyone above them. **Recommended setting: $a = 0.25$.**

### Sprint 3 extension — ML virtual capacity

Section VIII's predictive model estimates a per-course melt rate $d_j \in [0, 1)$: the fraction of assigned students expected to drop before census. Because historical melt averages 15% and reaches 59% on individual offerings, assigning exactly $s_j$ students leaves classrooms measurably under-filled at census.

The integration is a single substitution in Eq 2 — a **virtual capacity** that the solver fills against:

$$v_j = \left\lfloor \frac{s_j}{1 - d_j} \right\rfloor, \qquad \sum_{i \in I} x_{ij} \le v_j \qquad \forall j \in J$$

Two properties make this the right insertion point. It is still **linear** — $v_j$ is a constant computed before the solve, so the model class is unchanged and the solve stays fast. And it is a **constraint bound, not an objective term**: the ML prediction adjusts *how many seats exist*, which is a capacity question, not *how much a seat is worth*. Placing it in the objective would instead bias welfare toward courses predicted to retain students, which is a different policy and not what the melt data supports.

Recommended guard: cap the inflation at $d_j \le 0.30$ so a single noisy prediction cannot dramatically overbook a room, and hold administrator override on the final figure.

**Measured effect.** Using each course's mean pre-2026 drop rate as a stand-in for the trained Section VIII model, virtual capacity raises seats filled from **670 to 695** and lowers unmet demand from **321 to 296** across the 250-student cohort. The gain concentrates where the melt data predicts it: INDENG C253, whose 31.3% historical melt is clamped to the 30% guard, expands from 75 seats to 107. Courses with zero historical melt are left untouched, confirming the substitution is inert where the prediction is zero.
