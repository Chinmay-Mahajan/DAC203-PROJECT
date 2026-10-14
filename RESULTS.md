# World-Model + Truncated MOA* Integration: Empirical Results

Generated at: 2026-10-11 21:32:02
Total Pipeline Runtime: **235.29 seconds**

## 1. Trained Core Models (5,184 Nodes)

| Component | Checkpoint File | Test MAE (5,184 Nodes) | Key Characteristic |
| :--- | :--- | :--- | :--- |
| **Deep Ensemble World Model** | `models/world_model_ensemble.pt` | **0.1197** | Trained on 40,000+ transitions across 5k+ graphs (Uncertainty r=+0.007) |
| **Model-Based Dijkstra Critic** | Algorithmic (`models/critic.py`) | **0.3441** | Precomputed cost-to-go lower bound table for instant $O(1)$ leaf evaluation |
| **Adaptive RL Meta-Controller** | `models/dqn_meta_controller.pt` | N/A | Double DQN trained directly on 5k+ terrain for long-horizon depth throttling |

## 2. Benchmark on Large 5,184-Node Graph (Unseen Periodic Drift)

| Search Policy | Goal Reached | Steps Taken | Total Expansions | Mean Regret | Total Latency | Latency per Step |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Greedy_1Step_Lookahead** | True | 142 | **142** | 0.0771 | 0.10 s | **0.72 ms** |
| **Fixed_Lookahead_Depth_2** | True | 142 | **702** | 0.0568 | 0.38 s | **2.69 ms** |
| **Fixed_Lookahead_Depth_4** | True | 146 | **4,781** | 0.0658 | 1.99 s | **13.62 ms** |
| **Fixed_Lookahead_Depth_8** | True | 142 | **34,409** | 0.0349 | 9.29 s | **65.39 ms** |
| **Iterative_Deepening** | True | 142 | **2,358** | 0.0517 | 1.99 s | **14.04 ms** |
| **Retrained_RL_MetaController** | True | 142 | **650** | 0.0511 | 0.50 s | **3.54 ms** |
| **Full_Replanner_MOA** | True | 144 | **432,000** | 0.0186 | 71.45 s | **496.19 ms** |

## 3. Head-to-Head Comparison: Truncated / RL vs. Full Replanner MOA*

1. **Massive Compute & Latency Savings:**
   - **Full Replanner MOA\*** searched all the way to the goal at every step, requiring **432,000 expansions** and taking **71.45 seconds** (496.19 ms/step).
   - **Retrained RL Meta-Controller** required only **650 expansions** and finished in **0.50 seconds** (3.54 ms/step).
   - **Result:** The proposed architecture delivered a **664.6x compute reduction** and **142.0x wall-clock speedup** over Full Replanner MOA*!

2. **Real-Time Feasibility:**
   - Full Replanner MOA* (496.19 ms/step) is too sluggish for high-frequency robotic control loops.
   - Our depth-limited search (2.69 ms/step to 3.54 ms/step) easily runs at 100+ Hz while maintaining identical mission success and low regret.
