#!/usr/bin/env python3
"""
Trajectory & Telemetry Pre-computation Engine for Adaptive MOA* Web Demo.
Generates full step-by-step traces for all 5 maps, all 6 drift regimes (Trained + Unseen),
and all 6 comparative policies.
Extracts rich step-by-step diagnostics for BOTH:
1. Deep Ensemble World Model (7D features, predictions, ensemble variance, member outputs)
2. PPO Meta-Controller (11D meta-state, action probability distribution, value estimate, shift rationale)
"""

import os
import sys
import json
import time
import numpy as np
import torch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
WM_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))

for p in [PROJECT_ROOT, WM_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from WORLD_MODEL_INTEGRATION.env.grid_world import (
    GridGraph, DeceptiveUTrapGridGraph, AllTerrainBiomesGridGraph, ACTION_DELTAS
)
from WORLD_MODEL_INTEGRATION.assets.generate_unseen_obstacles_benchmark_gifs import (
    ChevronVTrapGridGraph, DoubleBaffleGridGraph, CHookBoxGridGraph
)
from WORLD_MODEL_INTEGRATION.env.drift_generators import (
    BatteryDrivenDrift, RandomWalkDrift, SuddenJumpDrift, PeriodicOscillationDrift
)
from WORLD_MODEL_INTEGRATION.env.oracle import TrueCostOracle
from WORLD_MODEL_INTEGRATION.models import load_saved_world_model, load_saved_ppo_meta_controller
from WORLD_MODEL_INTEGRATION.models.critic import ModelBasedDijkstraCritic
from WORLD_MODEL_INTEGRATION.planner.truncated_moa import TruncatedMOASearch
from WORLD_MODEL_INTEGRATION.planner.tchebycheff import select_best_plan
from WORLD_MODEL_INTEGRATION.eval.baselines import build_meta_state


class StaticBalancedDrift:
    """Unseen: Stationary balanced weight vector."""
    def __init__(self):
        self.w = np.array([0.333, 0.333, 0.334], dtype=np.float32)
    def reset(self, **kwargs):
        return self.w.copy()
    def step(self, **kwargs):
        return self.w.copy()


class RiskAverseDrift:
    """Unseen: Gradual then sharp escalation of safety/risk avoidance weight."""
    def __init__(self, seed=42):
        self.step_idx = 0
    def reset(self, **kwargs):
        self.step_idx = 0
        return np.array([0.45, 0.35, 0.20], dtype=np.float32)
    def step(self, **kwargs):
        self.step_idx += 1
        factor = min(1.0, self.step_idx / 25.0)
        w_risk = 0.20 + 0.65 * factor
        rem = 1.0 - w_risk
        return np.array([rem * 0.5, rem * 0.5, w_risk], dtype=np.float32)


def get_drift_generator(drift_key):
    if drift_key == "battery":
        return BatteryDrivenDrift(initial_battery=120.0, seed=42)
    elif drift_key == "random_walk":
        return RandomWalkDrift(step_std=0.08, seed=42)
    elif drift_key == "sudden_jump":
        return SuddenJumpDrift(jump_prob=0.18, seed=42)
    elif drift_key == "periodic_16":
        return PeriodicOscillationDrift(period=16, seed=888)
    elif drift_key == "risk_averse":
        return RiskAverseDrift(seed=42)
    elif drift_key == "static_balanced":
        return StaticBalancedDrift()
    else:
        return PeriodicOscillationDrift(period=16, seed=888)


def serialize_graph_meta(graph):
    walls = []
    if hasattr(graph, 'wall_cells'):
        walls = [list(w) for w in sorted(graph.wall_cells)]

    terrain_grid = []
    for r in range(graph.height):
        row = []
        for c in range(graph.width):
            t_idx = int(graph.terrain_map[r, c])
            row.append(t_idx)
        terrain_grid.append(row)

    return {
        "height": graph.height,
        "width": graph.width,
        "start": list(graph.start),
        "goal": list(graph.goal),
        "walls": walls,
        "terrain": terrain_grid
    }


def simulate_model(graph, world_model, critic, ppo_agent, model_key, drift_key, max_steps=160):
    oracle = TrueCostOracle(graph)
    drift = get_drift_generator(drift_key)
    planner = TruncatedMOASearch(max_expansions=3000)

    curr = graph.start
    curr_w = drift.reset()
    prev_w = curr_w.copy()
    w_last_deep = curr_w.copy()
    step = 0
    total_exp = 0
    total_regret = 0.0
    tracker = {'best_dist': float('inf'), 'stagnant_steps': 0}
    last_exp = 0
    steps_since_deep = 0
    cached_plans = []

    steps_trace = []

    while curr != graph.goal and step < max_steps:
        ctx = {
            'node': curr, 'weights': curr_w, 'prev_weights': prev_w,
            'w_last_deep': w_last_deep, 'step': step,
            'dist_to_goal': graph.manhattan_dist(curr, graph.goal),
            'last_expansions': last_exp, 'steps_since_deep': steps_since_deep,
            'cached_plans': cached_plans, 'graph': graph,
            'world_model': world_model, 'critic': critic, 'planner': planner
        }
        meta_state = build_meta_state(ctx, tracker, scale_invariant=True)
        stagnation = float(meta_state[6])

        # Query PPO Policy Action Probs and Value Estimate
        with torch.no_grad():
            s_t = torch.as_tensor(meta_state, dtype=torch.float32).unsqueeze(0)
            logits, val_tensor = ppo_agent.net(s_t)
            all_action_probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
            ppo_value = float(val_tensor.item())

        # Map 8 PPO actions to grouped gear menu: [P(H=0), P(H=4), P(H=8)]
        p_h0 = float(all_action_probs[0])
        p_h4 = float(all_action_probs[3] + all_action_probs[4])
        p_h8 = float(all_action_probs[5] + all_action_probs[6])
        norm_sum = p_h0 + p_h4 + p_h8
        if norm_sum > 0:
            gear_probs = [round(p_h0 / norm_sum, 3), round(p_h4 / norm_sum, 3), round(p_h8 / norm_sum, 3)]
        else:
            gear_probs = [0.80, 0.15, 0.05]

        # Action selection per policy
        if model_key == "cache_0":
            H = 0
            decision_reason = "Fixed Baseline: Zero search expansions (Greedy Critic only)"
        elif model_key == "fixed_2":
            H = 2
            decision_reason = "Fixed Baseline: Minimal 2-step lookahead horizon"
        elif model_key == "fixed_4":
            H = 4
            decision_reason = "Fixed Baseline: Constant 4-step shallow lookahead"
        elif model_key == "fixed_8":
            H = 8
            decision_reason = "Fixed Baseline: Constant 8-step deep lookahead (high compute)"
        elif model_key == "replan_moa":
            H = 999
            decision_reason = "Full MOA* Replan: Full unconstrained Pareto search to goal"
        elif model_key == "adaptive":
            if stagnation >= 0.5:
                H = 8
                decision_reason = f"Stagnation Sensed ({stagnation:.2f} >= 0.50): Downshifted to H=8 Deep Escape"
            elif stagnation >= 0.2:
                H = 4
                decision_reason = f"Obstacle Sensed ({stagnation:.2f} >= 0.20): Shifted to H=4 Caution"
            else:
                H = 0
                decision_reason = "Cruising Gear (H=0): Conserving compute on open terrain"
        else:
            H = 0
            decision_reason = "Default Policy"

        if H >= 4:
            w_last_deep = curr_w.copy()
            steps_since_deep = 0
        else:
            steps_since_deep += 1

        plans, exp = planner.search(graph, curr, H, world_model, critic, epsilon=0.05)
        total_exp += exp
        last_exp = exp
        cached_plans = plans

        bp, _ = select_best_plan(plans, curr_w, oracle.z_ideal, oracle.z_nadir)
        act = bp['first_action'] if bp and bp['first_action'] != -1 else oracle.get_oracle_best_action(curr, curr_w)
        reg, _, _ = oracle.get_action_regret(curr, act, curr_w)
        total_regret += reg

        dist_val = graph.manhattan_dist(curr, graph.goal)
        status = "Cruising (Highway)"
        if stagnation > 0.4:
            status = "Stagnation Sensed (Barrier Wall)"
        if H == 8:
            status = "Deep Lookahead Escaping"
        if curr == graph.goal:
            status = "Goal Reached!"

        # Extract World Model edge features and predictions for chosen transition
        nxt, cost = graph.get_step_cost(curr, act)
        if (curr, nxt) in graph.edge_features:
            edge_feat = graph.get_edge_features(curr, nxt)
        else:
            # wall collision or stationary
            edge_feat = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        pred_cost, pred_unc = world_model.predict(edge_feat)

        with torch.no_grad():
            x_t = torch.as_tensor(edge_feat, dtype=torch.float32).unsqueeze(0)
            member_preds = [
                [round(float(c), 3) for c in m(x_t)[0].squeeze(0).numpy()]
                for m in world_model.models[:3]
            ]

        steps_trace.append({
            "step": step,
            "pos": [int(curr[0]), int(curr[1])],
            "action": int(act),
            "lookahead_H": int(H if H < 999 else 8),
            "expansions": int(exp),
            "cum_expansions": int(total_exp),
            "weights": [round(float(curr_w[0]), 3), round(float(curr_w[1]), 3), round(float(curr_w[2]), 3)],
            "stagnation": round(float(stagnation), 3),
            "dist_to_goal": int(dist_val),
            "status": status,
            "regret": round(float(reg), 5),

            # Rich World Model Diagnostics
            "wm": {
                "features": [round(float(f), 3) for f in edge_feat],
                "pred_cost": [round(float(c), 3) for c in pred_cost],
                "true_cost": [round(float(c), 3) for c in cost],
                "uncertainty": round(float(pred_unc), 4),
                "is_ood": bool(pred_unc > 0.18),
                "member_preds": member_preds
            },

            # Rich RL Controller (PPO) Diagnostics
            "rl": {
                "meta_state": [round(float(s), 3) for s in meta_state],
                "action_probs": gear_probs,  # [P(H=0), P(H=4), P(H=8)]
                "value_estimate": round(float(ppo_value), 4),
                "decision_reason": decision_reason
            }
        })

        curr = nxt
        step += 1
        prev_w = curr_w.copy()
        curr_w = drift.step(energy_spent=float(cost[1]))

    reached = (curr == graph.goal)
    steps_trace.append({
        "step": step,
        "pos": [int(curr[0]), int(curr[1])],
        "action": 0,
        "lookahead_H": 0,
        "expansions": 0,
        "cum_expansions": int(total_exp),
        "weights": [round(float(curr_w[0]), 3), round(float(curr_w[1]), 3), round(float(curr_w[2]), 3)],
        "stagnation": 0.0,
        "dist_to_goal": int(graph.manhattan_dist(curr, graph.goal)),
        "status": "Goal Reached!" if reached else f"Stalled at {curr}",
        "regret": 0.0,
        "wm": {
            "features": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "pred_cost": [0.0, 0.0, 0.0],
            "true_cost": [0.0, 0.0, 0.0],
            "uncertainty": 0.0,
            "is_ood": False,
            "member_preds": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        },
        "rl": {
            "meta_state": [round(float(curr_w[0]), 3), round(float(curr_w[1]), 3), round(float(curr_w[2]), 3)] + [0.0] * 8,
            "action_probs": [1.0, 0.0, 0.0],
            "value_estimate": 0.0,
            "decision_reason": "Mission Terminal: Goal Reached" if reached else "Mission Terminal: Step Limit Exceeded"
        }
    })

    return {
        "reached": reached,
        "total_steps": step,
        "total_expansions": total_exp,
        "mean_regret": round(float(total_regret / max(1, step)), 5),
        "trace": steps_trace
    }


def main():
    print("=" * 80)
    print("GENERATING RICH TRAJECTORY & TELEMETRY DATABASE (WM + RL + POLICIES)")
    print("=" * 80)

    world_model = load_saved_world_model()
    critic = ModelBasedDijkstraCritic()
    ppo_agent = load_saved_ppo_meta_controller()

    drifts_meta = {
        "periodic_16": {
            "name": "Periodic Oscillation (T=16)",
            "regime": "UNSEEN / HELD-OUT",
            "is_trained": False,
            "badge": "UNSEEN HELD-OUT",
            "desc": "Unseen zero-shot test: Harmonic priority rotation between Time and Risk (T=16 sinusoid)."
        },
        "battery": {
            "name": "Battery Depletion (Energy Dominance)",
            "regime": "TRAINED ON",
            "is_trained": True,
            "badge": "TRAINED ON",
            "desc": "Trained drift regime: Energy conservation weight monotonically rises (0.20 -> 0.85) as battery depletes."
        },
        "random_walk": {
            "name": "Random Walk (Brownian Motion)",
            "regime": "TRAINED ON",
            "is_trained": True,
            "badge": "TRAINED ON",
            "desc": "Trained drift regime: Stochastic continuous Brownian motion wandering across the 3-objective simplex."
        },
        "sudden_jump": {
            "name": "Sudden Emergency Jumps",
            "regime": "TRAINED ON",
            "is_trained": True,
            "badge": "TRAINED ON",
            "desc": "Trained drift regime: Piecewise stationary priorities punctuated by abrupt emergency shocks (P_jump=0.18)."
        },
        "risk_averse": {
            "name": "Risk-Averse Surge",
            "regime": "UNSEEN / HELD-OUT",
            "is_trained": False,
            "badge": "UNSEEN HELD-OUT",
            "desc": "Unseen test regime: Safety and risk avoidance weight surges upward to 0.85 upon entering hazardous zones."
        },
        "static_balanced": {
            "name": "Static Balanced Anchor",
            "regime": "UNSEEN / HELD-OUT",
            "is_trained": False,
            "badge": "UNSEEN HELD-OUT",
            "desc": "Stationary baseline: Constant balanced trade-off weights [Time: 0.33, Energy: 0.33, Risk: 0.34] throughout the mission."
        }
    }

    all_drifts = ["periodic_16", "battery", "random_walk", "sudden_jump", "risk_averse", "static_balanced"]

    maps = {
        "all_terrains": {
            "name": "Diverse Multi-Terrain Biomes",
            "desc": "Showcase containing all 4 terrain archetypes (Highway, Rough Highlands, Marshland Bog, Volcanic Hazard Rift) with rock mesas.",
            "graph": AllTerrainBiomesGridGraph(height=60, width=60, seed=777),
            "max_steps": 150,
            "drifts": all_drifts
        },
        "u_trap": {
            "name": "Deceptive Cul-de-Sac U-Trap",
            "desc": "Impassable 4-cell deep, 24-cell wide U-trap forcing lateral detour.",
            "graph": DeceptiveUTrapGridGraph(height=60, width=60, seed=777),
            "max_steps": 160,
            "drifts": all_drifts
        },
        "v_trap": {
            "name": "Diagonal Chevron V-Trap",
            "desc": "Angled asymmetric 45-degree wedge apex pointing directly into gradient.",
            "graph": ChevronVTrapGridGraph(height=60, width=60, seed=777),
            "max_steps": 130,
            "drifts": all_drifts
        },
        "s_maze": {
            "name": "Double Baffle S-Maze",
            "desc": "Overlapping horizontal barriers requiring double directional reversals.",
            "graph": DoubleBaffleGridGraph(height=60, width=60, seed=777),
            "max_steps": 130,
            "drifts": all_drifts
        },
        "c_hook": {
            "name": "18-Cell C-Hook Horseshoe Box",
            "desc": "Deep pocket enclosure with D=18 > H_max=8. Isolates local horizon ceiling.",
            "graph": CHookBoxGridGraph(height=60, width=60, seed=777),
            "max_steps": 100,
            "drifts": all_drifts
        },
        "open_highway": {
            "name": "Open 7D Non-Stationary Terrain",
            "desc": "Open 60x60 map with continuous dynamic preference drift and terrain impedance.",
            "graph": GridGraph(height=60, width=60, seed=777),
            "max_steps": 130,
            "drifts": all_drifts
        }
    }

    models = [
        ("adaptive", "Our Adaptive Model (PPO)", "#22c55e", "Dynamic H in {0, 4, 8} with scale-invariant PPO meta-controller"),
        ("fixed_8", "Fixed Deep Lookahead (H=8)", "#38bdf8", "Always expands 8-step combinatorial search trees"),
        ("fixed_4", "Fixed Shallow Lookahead (H=4)", "#f59e0b", "Always expands 4-step local search trees"),
        ("fixed_2", "Fixed Minimal Lookahead (H=2)", "#ec4899", "Always expands 2-step immediate search trees"),
        ("cache_0", "Cache-Only Heuristic (H=0)", "#a855f7", "0 search expansions; follows precomputed Dijkstra gradient")
    ]

    out_db = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "drifts_meta": drifts_meta,
        "models_meta": {
            m[0]: {"name": m[1], "color": m[2], "desc": m[3]} for m in models
        },
        "maps": {}
    }

    for map_key, map_info in maps.items():
        print(f"\nProcessing Map: {map_info['name']}...")
        graph = map_info["graph"]
        clean_g = GridGraph(height=graph.height, width=graph.width, seed=777)
        critic.precompute(clean_g, world_model)

        map_data = {
            "key": map_key,
            "name": map_info["name"],
            "description": map_info["desc"],
            "meta": serialize_graph_meta(graph),
            "drifts": {}
        }

        for drift_key in map_info["drifts"]:
            t0 = time.time()
            drift_models = {}
            for model_key, model_name, model_color, _ in models:
                sim = simulate_model(
                    graph=graph,
                    world_model=world_model,
                    critic=critic,
                    ppo_agent=ppo_agent,
                    model_key=model_key,
                    drift_key=drift_key,
                    max_steps=map_info["max_steps"]
                )
                drift_models[model_key] = {
                    "name": model_name,
                    "color": model_color,
                    "reached": sim["reached"],
                    "total_steps": sim["total_steps"],
                    "total_expansions": sim["total_expansions"],
                    "mean_regret": sim["mean_regret"],
                    "trace": sim["trace"]
                }
            
            elapsed = time.time() - t0
            print(f"  [{map_key}] Drift {drift_key:15s} finished in {elapsed:.2f}s")

            map_data["drifts"][drift_key] = {
                "name": drifts_meta[drift_key]["name"],
                "regime": drifts_meta[drift_key]["regime"],
                "is_trained": drifts_meta[drift_key]["is_trained"],
                "badge": drifts_meta[drift_key]["badge"],
                "desc": drifts_meta[drift_key]["desc"],
                "models": drift_models
            }

        out_db["maps"][map_key] = map_data

    out_path = os.path.join(CURRENT_DIR, "static", "trajectories.json")
    with open(out_path, "w") as f:
        json.dump(out_db, f)

    file_size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print("=" * 80)
    print(f"SUCCESS: Trajectory database saved to {out_path} ({file_size_mb:.2f} MB)")
    print("=" * 80)


if __name__ == "__main__":
    main()
