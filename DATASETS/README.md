# Benchmark Datasets and Environment Configurations

This directory documents all datasets, procedural graph configurations, latent physics specifications, and preference drift suites used to train and evaluate the **Deep Ensemble World Model**, the **Model-Based Dijkstra Critic**, and the **Adaptive RL Meta-Controllers (Double DQN & PPO)**.

---

## 1. Dataset Taxonomy & Summary

| Dataset ID | Purpose | Dimensions | Samples / Edges | Ground Truth Physics | Split / Seed |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`WM_TRAIN_LINEAR`** | World Model Training | $72 \times 72$ (2 graphs) | $40{,}896$ transitions | Standard Additive Physics | Seeds 101, 102 |
| **`WM_TEST_LINEAR`** | World Model Testing | $72 \times 72$ (1 graph) | $20{,}448$ transitions | Standard Additive Physics | Seed 201 (Held-out) |
| **`WM_TRAIN_NONLINEAR`** | World Model Training | $72 \times 72$ (2 graphs) | $40{,}896$ transitions | Complex Non-Linear Physics | Seeds 101, 102 |
| **`WM_TEST_NONLINEAR`** | World Model Testing | $72 \times 72$ (1 graph) | $20{,}448$ transitions | Complex Non-Linear Physics | Seed 201 (Held-out) |
| **`RL_TRAIN_SUITE`** | Meta-Controller Training | $72 \times 72$ | 40 episodes ($\approx 6{,}000$ steps) | Seen Drifts (Random, Battery, Jump) | Seeds 101, 102 |
| **`RL_TEST_5K`** | Closed-Loop Evaluation | $72 \times 72$ ($5{,}184$ nodes) | 1 full mission ($\approx 162$ steps) | Unseen Periodic Drift ($T=16$) | Seed 201 (Held-out) |
| **`RL_TEST_LARGE_6.4K`**| Large-Scale Scaling Test| $80 \times 80$ ($6{,}400$ nodes) | 1 full mission ($\approx 180$ steps) | Unseen Periodic Drift ($T=16$) | Seed 305 (Held-out) |
| **`RL_TEST_DECEPTIVE_TRAP_H8`**| Adaptivity Stress-Test | $60 \times 60$ ($3{,}600$ nodes) | 1 mission with 4-cell deep U-trap | Unseen Periodic Drift ($T=16$) | Seed 777 (Ephemeral) |

---

## 2. Graph Environment Topologies

All graphs are 2D 4-connected grid worlds where each node $(r, c)$ connects to its orthogonal neighbors (Up, Down, Left, Right).

### Mathematical Edge Formulation:
* For a grid of height $H$ and width $W$:
  $$\text{Total Nodes} = H \times W$$
  $$\text{Total Directed Edges} = 2 \times H \times (W - 1) + 2 \times W \times (H - 1)$$
* **$72 \times 72$ Grid:** $5{,}184$ nodes, $20{,}448$ directed edges.
* **$80 \times 80$ Grid:** $6{,}400$ nodes, $25{,}280$ directed edges.

### 7-Dimensional Observable Feature Vector $\mathbf{x} \in \mathbb{R}^7$:
On every directed edge $(u, v)$ from node $u=(r, c)$ to neighbor $v=(nr, nc)$:
1. `x[0]` — One-hot: Highway Terrain ($35\%$ probability)
2. `x[1]` — One-hot: Rough Terrain ($30\%$ probability)
3. `x[2]` — One-hot: Marsh / Mud Terrain ($20\%$ probability)
4. `x[3]` — One-hot: Hazard Zone ($15\%$ probability)
5. `x[4]` — Target Elevation: $z_{\text{target}} \in [0.0, 1.0]$ (Uniform continuous field)
6. `x[5]` — Target Hazard Proximity Index: $h_{\text{target}} \in [0.0, 1.0]$ (Uniform continuous field)
7. `x[6]` — Directed Incline Slope: $\Delta z = \max(0.0, z_{\text{target}} - z_{\text{source}})$

---

## 3. Latent Physics Specifications

### Environment Config A: Standard Additive Physics
Used in Milestone 0 through Milestone 5:
* **Travel Time ($c_{\text{time}}$):**
  $$c_{\text{time}} = 1.0\times\text{hwy} + 3.0\times\text{rough} + 2.0\times\text{marsh} + 0.8\times\text{hazard} + 1.5\times\Delta z + \epsilon$$
* **Energy Consumption ($c_{\text{energy}}$):**
  $$c_{\text{energy}} = 1.5\times\text{hwy} + 3.5\times\text{rough} + 5.0\times\text{marsh} + 1.0\times\text{hazard} + 2.5\times\Delta z + \epsilon$$
* **Traverse Risk ($c_{\text{risk}}$):**
  $$c_{\text{risk}} = 0.2\times\text{hwy} + 0.5\times\text{rough} + 0.3\times\text{marsh} + 4.0\times\text{hazard} + 3.0\times h + \epsilon$$
* **Observation Noise:** $\epsilon \sim \mathcal{N}(0.0, 0.15^2)$, clipped to cost floor $c_{\min} \ge 0.1$.

### Environment Config B: Complex Non-Linear & Coupled Physics
Used to stress-test model capacity against non-linear barriers:
* **Non-Linear Time:**
  $$c_{\text{time}} = 1.0\times\text{hwy} + 0.8\times\text{hazard} + 3.5\times\text{rough}\sqrt{\text{elev} + 0.05} + 2.5\times\text{marsh}(1 + 3\Delta z^{1.5}) + (\exp(2.8\Delta z) - 1) + \epsilon$$
* **Non-Linear Energy:**
  $$c_{\text{energy}} = 1.2\times\text{hwy} + 3.0\times\text{rough} + 4.5\times\text{marsh} + 0.9\times\text{hazard} + 5.0\times(\Delta z)^{2.2} + 7.5\times\text{marsh}\times(\Delta z)^{1.5} + \epsilon$$
* **Non-Linear Risk (Sigmoidal Barrier):**
  $$c_{\text{risk}} = 0.15\times\text{hwy} + 0.4\times\text{rough} + 0.3\times\text{marsh} + 3.5\times\text{hazard}(1 + \sin(\pi\cdot\text{elev})) + \frac{5.5}{1 + \exp(-12(h - 0.5))} + \epsilon$$

---

## 4. Preference Drift Suites

Preference weights $\mathbf{w}_t = [w_{\text{time}}, w_{\text{energy}}, w_{\text{risk}}]^\top$ lie on the 2-simplex ($\sum w_i = 1, w_i \ge 10^{-4}$).

### Seen Drift Suite (Used in Meta-Controller Training):
1. **Random Walk Drift (`RandomWalkDrift`):**
   * Perturbation: $\mathbf{w}_{t+1} = \Pi_{\Delta}(\mathbf{w}_t + \boldsymbol{\delta}_t)$, where $\boldsymbol{\delta}_t \sim \mathcal{N}(\mathbf{0}, 0.08^2 \mathbf{I})$.
   * Models gradual, continuous weather and daylight shifts.
2. **Battery-Driven Drift (`BatteryDrivenDrift`):**
   * Tracks battery $B_t \in [0, 100]$.
   * Depletion factor: $d_t = 1.0 - (B_t / B_0)$.
   * Energy weight escalates: $w_{\text{energy}}(t) = 0.20 + 0.65 \times d_t$ (scaling from $0.20 \to 0.85$).
   * Time and risk weights scale down: $w_{\text{time}} = 0.60(1 - w_{\text{energy}})$, $w_{\text{risk}} = 0.40(1 - w_{\text{energy}})$.
3. **Sudden Jump Drift (`SuddenJumpDrift`):**
   * Regime switch probability: $p = 0.25$ per step.
   * Upon trigger, samples new corners from $\text{Dirichlet}(\alpha = [0.5, 0.5, 0.5])$.
   * Models emergency alarms, hostile detection, or critical mission aborts.

### Unseen Drift Suite (Used Strictly for Evaluation & Testing):
* **Periodic Oscillation Drift (`PeriodicOscillationDrift`):**
  * Sinusoidal harmonic cycle between Time and Energy with period $T = 16$ steps:
    $$w_{\text{time}}(t) = 0.15 + 0.55 \cos^2\left(\frac{2\pi t}{16}\right)$$
    $$w_{\text{energy}}(t) = 0.15 + 0.55 \sin^2\left(\frac{2\pi t}{16}\right)$$
    $$w_{\text{risk}}(t) = 0.15$$
  * Withheld from training to verify zero-shot generalizability on cyclical regimes.

---

## 5. Dataset Manifest & Reproduction Script

To inspect, regenerate, or export dataset batches, run the accompanying generator script:
```bash
python3 DATASETS/export_dataset_manifest.py
```
This script computes feature statistics, class distributions, and cost correlations across all training and testing maps.

---

## 6. Adaptivity Stress-Test Environment (`RL_TEST_DECEPTIVE_TRAP_H8`)

Designed specifically to stress-test whether lookahead depth must adapt dynamically when heuristic fields are deceptive:

* **Grid Dimensions:** $60 \times 60$ ($3{,}600$ nodes, $14{,}160$ directed edges, Seed 777).
* **Prior World Map vs Ground Truth Reality:**
  * **Prior Knowledge:** Coarse global satellite map (clean grid) where the corridor between $(0, 0)$ and $(59, 59)$ appears completely open. The Model-Based Dijkstra Critic computes an optimistic potential field pointing monotonically South-East.
  * **Ground Truth Reality:** Contains an unmodeled, impassable U-shaped cul-de-sac trap blocking rows 21 to 25 and cols 12 to 35.
* **Trap Geometry:**
  * **Bottom Wall:** Row 25, Columns 12 to 35 ($24$ cells wide). Impassable barrier.
  * **Left Wall:** Column 12, Rows 21 to 25 ($4$ cells deep). Impassable barrier.
  * **Right Wall:** Column 35, Rows 21 to 25 ($4$ cells deep). Impassable barrier.
  * **Mouth:** Open at Row 20, Columns 13 to 34 (directly facing an agent advancing from $(0, 0)$).
* **Why $H=8$ is Required to Escape:**
  * Inside the basin at $(24, 18)$ or $(24, 34)$, any 1-step move forward hits the impassable wall.
  * Moving backward (North) increases the optimistic heuristic cost $h(v)$ according to the prior map.
  * Fixed lookaheads with $H \le 4$ cannot search far enough to see the mouth at row 20 and the lateral corridor around col 12 or col 35. Therefore, $H=0, 1, 2, 4$ remain perpetually trapped in cyclic stagnation.
  * An $H=8$ horizon is strictly required to explore out of the mouth and discover the lateral escape path.
* **Empirical Validation:**
  * $H=0, 1, 2, 4$: All fail (stuck inside the trap, 0% goal completion).
  * Fixed $H=8$: Escapes and reaches $(59, 59)$, but expends $26{,}612$ expansions.
  * Adaptive Meta-Controller: Stays at $H=0$ on open terrain ($118$ steps), senses local stagnation upon entering the cul-de-sac and elevates to $H=4$ ($16$ steps) and $H=8$ ($10$ steps) to escape, then immediately throttles back down to $H=0$ once back on open terrain. It escapes successfully using only $2{,}067$ total expansions ($92.2\%$ compute reduction).
