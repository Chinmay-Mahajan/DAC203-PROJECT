# World-Model + MOA* Agent: Implementation Plan

Working title: **imagination-based multi-objective search with learned depth control** (discrete states and actions).
Status: plan only. Novelty has not been verified (see section 13).

---

## 1. Summary

An agent moves through a graph whose edge costs (time, energy, risk) are **unknown** until traversed, while its **preferences over those objectives drift** during the mission.

- A **world model** (supervised) predicts each edge's cost vector from its visible features.
- **MOA\*** searches **H steps ahead inside the world model** and returns a *Pareto set* of imagined plans.
- A **critic** estimates the remaining cost-to-goal at the leaves of that lookahead, so the search need not reach the goal.
- A **meta-controller** (RL) chooses the depth **H** and tolerance **ε** at every step, trading decision quality against compute.
- The agent picks a plan with weighted-Tchebycheff under the current preferences, executes **only its first action**, observes the true cost, and repeats.

Why a Pareto set: when preferences change, the agent can re-pick from the same set instantly, without re-searching.

---

## 2. Problem setting

### 2.1 Environment

- [ ] Graph generator: grid (e.g. 10x10 to 12x12), 4-neighbour moves; start and goal per episode.
- [ ] Every edge/cell has a **visible feature vector** (terrain class, elevation, slope, hazard indicator, ...).
- [ ] **Hidden true cost function** `c = f(features) + noise`, giving a 3-vector (time, energy, risk). `f` is shared across all graphs of the environment and is unknown to the agent.
- [ ] Objectives must genuinely conflict (e.g. fast terrain is energy-hungry), otherwise the Pareto set is trivial.
- [ ] Train / validation / test graphs come from different random seeds (held-out layouts, same `f`).
- [ ] Optional stress test: graphs from a *different* `f` (out-of-distribution).

### 2.2 Preferences and drift

- [ ] Weight vector `w` on the simplex, changing over time.
- [ ] Drift generators: random walk, sudden jumps, battery-driven shifts (energy weight rises as battery falls).
- [ ] **Held-out drift type** used only at test time (e.g. smooth periodic oscillation between time and energy priority).

### 2.3 Known vs unknown

| Agent knows | Agent does not know |
|---|---|
| Graph layout (v1), cell features, current `w`, battery | True edge costs until traversed, future `w` |

Simulator only: true costs, oracle fronts, regret (training and evaluation, never at inference).

### 2.4 Oracle and regret

- [ ] Precompute, with the **true** costs: reverse-Dijkstra cost-to-go per objective, and the (epsilon-approximate) Pareto front from every node.
- [ ] Normalise scores per graph with ideal and nadir points.
- [ ] **Action regret** at a step: `S_w(best true completion that starts with the chosen action) - S_w(best true completion overall)`, where `S_w` is the augmented weighted-Tchebycheff score. Always >= 0. Computed by grouping each node's oracle paths by first action.
- [ ] Episode regret = sum of step regrets.

---

## 3. System components

### 3.1 World model (supervised)

- Input: edge/state features. Output: predicted cost vector (3 values) plus an **uncertainty** estimate.
- Loss: Huber/MSE on observed costs (log-scale if costs are skewed), or Gaussian NLL with a variance head.
- Uncertainty: an ensemble (e.g. 5 models); ensemble spread = uncertainty.
- Transitions: **known in v1** (graph layout is given), so the model only predicts costs. Stochastic moves (slip) are a stretch (section 8).
- Online: after every real step, add (features, true cost) to the buffer; optionally apply a light online correction.
- Variants to compare:
  - [ ] W0: mean cost per terrain class (tabular baseline)
  - [ ] W1: linear / k-NN
  - [ ] W2: small MLP
  - [ ] W3: MLP ensemble
- Metrics: MAE per objective on held-out graphs; **error vs imagination depth**; calibration (does ensemble spread correlate with error?).

### 3.2 Truncated MOA\* inside the world model

- Based on a NAMOA\*-lite search (labels, dominance pruning, epsilon-dominance, weighted-sum ordering).
- [ ] Edge costs come from the world model (cached per edge).
- [ ] **Depth limit H** (in edges) or an expansion budget.
- [ ] **Leaf value:** `f = g_hat + V_hat(leaf)`, where `g_hat` is the imagined path cost and `V_hat` the critic's vector estimate. A leaf that is the goal has `V_hat = 0`.
- [ ] **Dominance must account for depth:** a label reaching the same node with cost <= and depth <= another label dominates it (treat depth as an extra minimised dimension), otherwise depth-limited pruning is unsound.
- [ ] Output: a Pareto set of H-step plans, each with first action, imagined cost vector, and aggregated uncertainty.
- [ ] Reuse: keep the last Pareto set; if preferences change and its plans are still valid from the current node, re-pick without searching.
- Unit tests:
  - [ ] With true costs, `H >=` graph diameter and exact `V_hat`, the result matches full MOA\* (and brute force on tiny graphs).
  - [ ] Expansions grow monotonically with H.
  - [ ] `H = 0` falls back to critic-greedy or the cached plan.

### 3.3 Cost-to-go critic

- Output: **vector** `V_hat(s)` (one value per objective); optionally extra heads for scalarised cost-to-go at sampled weights.
- Inputs must be **graph-independent** (local terrain summary, displacement to goal, hop distance, ...), never node IDs or absolute coordinates, so it transfers to new graphs.
- Options:
  - [ ] **C0: model-based heuristic** = reverse Dijkstra on the world model's predicted costs (no extra learning).
  - [ ] **C1: supervised** regression on exact true cost-to-go labels (computed in simulation).
  - [ ] **C2: TD learning** (RL-style value learning) from rollouts.
- **Necessity check (important):** if the layout is known and the world model predicts every edge, C0 already gives a cost-to-go estimate with no critic. The critic earns its place only if it beats C0 (for example by correcting systematic world-model bias, or by being much cheaper), or if the setting hides part of the layout. If it doesn't beat C0, drop the critic.
- Metrics: MAE, signed bias (over vs under-estimation), and its effect on decision regret when used as the leaf value.

### 3.4 Meta-controller (RL)

- **Actions** (discrete menu, <= ~12): H in {0, 1, 2, 4, 8, full} x epsilon in {0.02, 0.05, 0.10} (pruned to a sensible subset).
- **State** (cheap scalars): current `w`, weight drift since last deep search and step-to-step, battery (if used), progress to goal, world-model uncertainty near the agent, last search statistics (expansions, Pareto-set size, whether the top plan's first action changed with depth), steps since the last deep search.
- **Reward:** `-action_regret - lambda * (expansions / reference)`, plus an optional terminal term. Sweep lambda to get a regret-vs-compute curve.
- **Algorithm:** double DQN first; PPO as an alternative.
- **Training distribution:** mixture of drift types and many graphs; evaluate on held-out graphs and a held-out drift type.
- **Headroom test before any RL (gate):** compute, per state, the best (H, epsilon) in hindsight vs the best single fixed (H, epsilon). If the gain is small (roughly < 10-15%), stop; learning cannot help much.
- Baselines for the controller:
  - [ ] fixed H (sweep)
  - [ ] iterative deepening: deepen until the best first action is unchanged for two consecutive depths
  - [ ] threshold rules on weight drift and/or model uncertainty
  - [ ] always-deepest

### 3.5 Plan selection and commit rules

- [ ] Augmented weighted-Tchebycheff on normalised cost vectors (small rho, e.g. 0.01) to pick from the Pareto set.
- [ ] Execute only the first action (or the first k), then replan.
- [ ] Hysteresis: hold a plan for a few steps unless the weights shift past a threshold, to avoid chattering.

---

## 4. Training pipeline

| Stage | What | Learned part | Signal |
|---|---|---|---|
| 0 | Environment, oracle (true fronts, regret), planner + tests | none | - |
| 1 | Collect experience on many training graphs (exploratory moves covering all terrain/feature types) | none | (features, true cost) pairs |
| 2 | Train the world model | world model | supervised, observed costs |
| 3 | Train the critic | critic | supervised exact cost-to-go (C1) or TD (C2) |
| 4 | Train the meta-controller with WM and critic frozen | meta-controller | RL reward from oracle regret and compute |
| 5 | Iterate: collect new data with the current agent, retrain WM and critic, optionally fine-tune the controller | all | (distribution shift handled by re-collection) |
| 6 | Freeze everything, evaluate on held-out graphs and drift | - | - |

The oracle exists **only** in stages 3-4 and in evaluation.

---

## 5. Inference on a new graph (same environment)

1. Load frozen weights. No retraining, no oracle.
2. Provide the new graph's layout and cell features (costs unknown).
3. Each step: the world model predicts costs ahead; the meta-controller picks H and epsilon; MOA\* searches the new graph; the critic scores leaves; Tchebycheff under current `w` picks a plan; execute its first action.
4. After each real step, store the observed cost; optionally correct or fine-tune the world model online.
5. When world-model uncertainty is high, prefer a small H or a fallback (the cached plan or critic-greedy).

Transfers because models read **features**, not node IDs, and the search is exact on whatever graph it is given.
Breaks if the critic memorises positions, or the terrain-to-cost relation differs from training (that is a different environment).

---

## 6. Evaluation plan

### 6.1 Splits and protocol
- [ ] Train / validation / test graphs from disjoint seeds (example: 100 / 20 / 50; adjust to compute).
- [ ] Seen drift types and one **unseen** drift type.
- [ ] >= 3 training seeds per learned component; paired episodes across methods; report confidence intervals.

### 6.2 Baselines
- [ ] **B0** oracle with true costs (upper bound).
- [ ] **B1** greedy (H = 1) with world-model costs.
- [ ] **B2** full-goal MOA\* on world-model costs, heuristic = reverse Dijkstra on predicted costs. **Key baseline: the proposed method must justify its extra machinery against this.**
- [ ] **B3** fixed-H sweep.
- [ ] **B4** iterative deepening (stability rule).
- [ ] **B5** scalarised planner (weighted-sum A\* on predicted costs, replan when weights change).
- [ ] **B6** tabular terrain-mean cost model with the same search.
- [ ] **B7 (optional)** model-free multi-objective RL acting directly (no search); see section 13.

### 6.3 Metrics
- Episode regret vs the oracle; compute (expansions, network calls, wall-clock); regret after a preference jump; plan switches (chatter); survival if a battery limit is used.
- Diagnostics: world-model error vs depth; hypervolume of imagined fronts vs the true front; uncertainty calibration.

### 6.4 Ablations
- [ ] critic: none (C0) / supervised / TD
- [ ] world model: W0 to W3
- [ ] meta-controller vs fixed H vs iterative deepening
- [ ] Pareto-set reuse on/off
- [ ] (stretch) uncertainty objective on/off; epsilon tied to model error

### 6.5 Key figures
1. Regret vs H with the true model, then with the learned model.
2. Regret-vs-compute curve: meta-controller vs fixed H vs iterative deepening.
3. World-model error vs depth.
4. Uncertainty calibration.
5. Response to a preference jump with and without set reuse.

---

## 7. Build order with gates

| Milestone | Deliverable | Gate (go / no-go) |
|---|---|---|
| M0 | Environment, oracle, planner with tests | Planner matches brute force on small graphs; oracle policy has zero regret |
| M1 | Truncated MOA\* with **true** costs, regret-vs-H curve | Lookahead helps clearly vs H = 1; if a shallow search already matches full search, rethink the environment |
| M2 | Learned world model replaces true costs | Beats the terrain-mean baseline; degradation vs M1 is quantified |
| M3 | Critic (C0 / C1 / C2) | Beats the model-based heuristic C0, or the critic is removed |
| M4 | Meta-controller headroom test | Hindsight-adaptive vs best fixed gain >= ~10-15%, else stop |
| M5 | Meta-controller RL | Beats best fixed H and iterative deepening on held-out graphs and unseen drift |
| M6 | Ablations, write-up, demo | - |

Add **one** learned component at a time; do not move on until the previous one beats its baseline.

---

## 8. Stretch extensions (only after M5)

- [ ] **Uncertainty as a 4th objective:** the agent explicitly trades cost against "I'm guessing here".
- [ ] **Epsilon tied to model error:** set the search tolerance from predicted error (a conjecture to test).
- [ ] **Policy-guided expansion:** an actor trained in imagination orders or prunes branches (useful when search is budgeted).
- [ ] **Stochastic transitions (slip):** world model also predicts a categorical next-state distribution.
- [ ] **Partial observability:** hide layout or costs beyond a sensor radius; this makes the critic and model genuinely necessary.
- [ ] **Battery constraint and shield:** a battery-margin check that forces a safer plan when the energy margin is thin. In an earlier fault test, such a shield raised survival under faults for every policy tested.
- [ ] **Latent (Dreamer-style recurrent) version** for non-discrete observations.
- [ ] **Fly-inspired add-ons** (optional): FlyHash-style cache keys for reusing plans; a connectome-structured recurrent core, which needs a shuffled-wiring control and a plain recurrent baseline to mean anything.

---

## 9. Risks and honest caveats

- **Critic may be redundant** given the model-based heuristic (3.3). Test it early.
- **Imagination errors compound with depth**, so large H is not automatically better; this is what the controller must learn.
- **Learned costs break admissibility**; claim approximate, empirical results only.
- **Simple rules are hard to beat.** In the earlier prototype, tuned threshold rules matched RL on familiar drift; gains appeared on unseen drift. Design evaluations around regimes where learning is necessary (unknown costs, held-out drift, held-out graphs).
- **Controller can overfit the drift generator.** Always test on an unseen drift type.
- **Many learned parts make attribution hard.** Hence the one-at-a-time rule.
- **Depth-limited dominance is subtle** (3.2); test it.
- **Novelty is unverified.**

---

## 10. Evidence from the earlier prototype (separate synthetic fully-known-cost environment)

- A NAMOA\*-lite planner was verified exact against brute force on random 4x4 and 5x5 grids.
- An epsilon of 0.02 shrank the Pareto front roughly 7x on 12x12 grids with a small score gap on average.
- The ideal-point heuristic was only ~3% below the true weighted cost-to-go on those gentle maps; a map-agnostic learned regressor did poorly and was inadmissible about half the time.
- RL replan-vs-reselect matched tuned rules on seen drift and did better on unseen drift (3 seeds).
- Choosing epsilon from pre-search features gained nothing over the best fixed epsilon, although a per-situation oracle could in principle gain ~30%.
- A Q-value-gap "low confidence" override never beat plain RL, though it beat random triggering.
- A battery-margin shield lifted survival under faults from about a third to about 80% for every policy.

All of this comes from a synthetic simulator, a few seeds, and ~120 test episodes per cell. Treat as design hints, not results.

---

## 11. Open decisions for the team

- [ ] Graph size and noise level in the hidden cost function.
- [ ] Layout known (v1) or partially hidden?
- [ ] Deterministic moves (v1) or stochastic?
- [ ] World model: MLP ensemble vs something simpler?
- [ ] Critic: supervised vs TD (or both as an ablation)?
- [ ] RL algorithm: DQN vs PPO?
- [ ] Battery constraint included?
- [ ] Compute budget (laptop vs GPU) and timeline.

---

## 12. Suggested repository layout

```
env/        graph generator, hidden cost function, drift generators, oracle + regret
planner/    NAMOA*-lite, depth-limited search, Tchebycheff selection, tests
models/     world model, critic, ensembles
rl/         meta-controller env, DQN/PPO training
eval/       baselines, metrics, ablations, plots
configs/    experiment settings (seeds, splits, lambda sweeps)
```

---

## 13. Related work to check (found in a quick search; verify before citing)

- Dreamer / TD-MPC (world models with latent imagination and actor-critic)
- Pareto Conditioned Networks; C-MORL (multi-objective RL, Pareto front discovery)
- A model-based, preference-conditioned Bellman operator using Chebyshev scalarization (2026 arXiv)
- MoMo (preference-modulated planning in learned latent spaces)
- Imagination-drift work on compounding model errors in long rollouts

A proper literature review is needed before any novelty claim.
