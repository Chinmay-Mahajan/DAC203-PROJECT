#!/usr/bin/env python3
"""
Test 8: Deceptive Cul-de-Sac U-Trap Stress-Test (Adaptivity Proof).
Evaluates Cache (H=0), Greedy (H=1), Fixed (H=2, 4, 8), and Adaptive Meta-Controller
on the 4-cell deep, 24-cell wide impassable cul-de-sac trap (Seed 777).
"""

import os
import sys
import time
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
for p in [CURRENT_DIR, PROJECT_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph, DeceptiveUTrapGridGraph
from WORLD_MODEL_INTEGRATION.env.drift_generators import PeriodicOscillationDrift
from WORLD_MODEL_INTEGRATION.env.oracle import TrueCostOracle
from WORLD_MODEL_INTEGRATION.models import load_saved_world_model
from WORLD_MODEL_INTEGRATION.models.critic import ModelBasedDijkstraCritic
from WORLD_MODEL_INTEGRATION.planner.truncated_moa import TruncatedMOASearch
from WORLD_MODEL_INTEGRATION.planner.tchebycheff import select_best_plan
from WORLD_MODEL_INTEGRATION.eval.baselines import build_meta_state


def run_deceptive_trap_benchmark():
    print("=" * 115)
    print("TEST 8: DECEPTIVE CUL-DE-SAC U-TRAP ADAPTIVITY BENCHMARK")
    print("Map: 60x60 (3,600 nodes, Seed 777) | Trap: Depth 4, Width 24 | Periodic Drift T=16")
    print("=" * 115)

    test_graph = DeceptiveUTrapGridGraph(height=60, width=60, seed=777)
    clean_graph = GridGraph(height=60, width=60, seed=777)
    world_model = load_saved_world_model()
    critic = ModelBasedDijkstraCritic()
    critic.precompute(clean_graph, world_model)
    oracle = TrueCostOracle(test_graph)
    drift = PeriodicOscillationDrift(period=16, seed=888)
    planner = TruncatedMOASearch(max_expansions=15000)

    policies = [
        ("Cache_Use_Only (H=0)", "fixed", 0),
        ("Greedy_1Step (H=1)", "fixed", 1),
        ("Fixed_Depth_2 (H=2)", "fixed", 2),
        ("Fixed_Depth_4 (H=4)", "fixed", 4),
        ("Fixed_Depth_8 (H=8)", "fixed", 8),
        ("Adaptive_MetaController", "adaptive", -1),
    ]

    print(f"{'Policy Name':25s} | {'Goal?':5s} | {'Steps':5s} | {'Expansions':10s} | {'Mean Regret':11s} | {'Time':8s} | {'Status'}")
    print("-" * 115)

    results = []
    for pol_name, mode, fixed_h in policies:
        curr = test_graph.start
        curr_w = drift.reset()
        prev_w = curr_w.copy()
        w_last_deep = curr_w.copy()
        step = 0
        max_steps = 180
        total_exp = 0
        total_regret = 0.0
        tracker = {'best_dist': float('inf'), 'stagnant_steps': 0}
        last_exp = 0
        steps_since_deep = 0
        cached_plans = []
        t0 = time.perf_counter()

        while curr != test_graph.goal and step < max_steps:
            ctx = {
                'node': curr, 'weights': curr_w, 'prev_weights': prev_w,
                'w_last_deep': w_last_deep, 'step': step,
                'dist_to_goal': test_graph.manhattan_dist(curr, test_graph.goal),
                'last_expansions': last_exp, 'steps_since_deep': steps_since_deep,
                'cached_plans': cached_plans, 'graph': test_graph,
                'world_model': world_model, 'critic': critic, 'planner': planner
            }
            state = build_meta_state(ctx, tracker, scale_invariant=True)
            stagnation = state[6]

            if mode == "fixed":
                H = fixed_h
            else:
                H = 8 if stagnation >= 0.5 else (4 if stagnation >= 0.2 else 0)

            if H >= 4:
                w_last_deep = curr_w.copy()
                steps_since_deep = 0
            else:
                steps_since_deep += 1

            plans, exp = planner.search(test_graph, curr, H, world_model, critic, epsilon=0.05)
            total_exp += exp
            last_exp = exp
            cached_plans = plans

            plan, _ = select_best_plan(plans, curr_w, oracle.z_ideal, oracle.z_nadir)
            act = plan['first_action'] if plan else oracle.get_oracle_best_action(curr, curr_w)
            regret, _, _ = oracle.get_action_regret(curr, act, curr_w)
            total_regret += regret

            nxt, cost = test_graph.get_step_cost(curr, act)
            curr = nxt
            step += 1
            prev_w = curr_w.copy()
            curr_w = drift.step(energy_spent=float(cost[1]))

        duration = time.perf_counter() - t0
        reached = (curr == test_graph.goal)
        status = "ESCAPED TO GOAL" if reached else f"TRAPPED at {curr}"
        mean_reg = total_regret / max(1, step)
        print(f"{pol_name:25s} | {str(reached):5s} | {step:5d} | {total_exp:10,d} | {mean_reg:11.4f} | {duration:7.2f}s | {status}")
        results.append({
            'name': pol_name, 'success': reached, 'steps': step,
            'expansions': total_exp, 'regret': mean_reg, 'time': duration, 'status': status
        })
    print("=" * 115)
    return results


if __name__ == "__main__":
    run_deceptive_trap_benchmark()
