#!/usr/bin/env python3
"""
Train & Compare Scale-Invariant Double DQN and PPO Meta-Controllers on 5,184-Node Graph.
Evaluates both on a common large graph (Seed 201) under held-out Unseen Periodic Oscillation Drift.
"""

import os
import sys
import time
import numpy as np
import torch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph, COST_DIM
from WORLD_MODEL_INTEGRATION.env.drift_generators import (
    RandomWalkDrift,
    SuddenJumpDrift,
    BatteryDrivenDrift,
    PeriodicOscillationDrift
)
from WORLD_MODEL_INTEGRATION.env.oracle import TrueCostOracle
from WORLD_MODEL_INTEGRATION.models import (
    load_saved_world_model,
    load_saved_meta_controller,
    DQN_CHECKPOINT_PATH,
    PPO_CHECKPOINT_PATH
)
from WORLD_MODEL_INTEGRATION.models.critic import ModelBasedDijkstraCritic
from WORLD_MODEL_INTEGRATION.models.ppo_meta_controller import PPOMetaControllerAgent
from WORLD_MODEL_INTEGRATION.rl.meta_controller_env import MetaControllerEnv, ACTION_MENU
from WORLD_MODEL_INTEGRATION.rl.dqn_meta_controller import DoubleDQNAgent
from WORLD_MODEL_INTEGRATION.planner.truncated_moa import TruncatedMOASearch
from WORLD_MODEL_INTEGRATION.planner.tchebycheff import select_best_plan
from WORLD_MODEL_INTEGRATION.eval.baselines import (
    make_fixed_h_policy,
    make_iterative_deepening_policy,
    make_dqn_policy,
    make_ppo_policy
)

SCALE_INVARIANT_DQN_PATH = os.path.join(CURRENT_DIR, "models", "dqn_meta_controller_scale_invariant.pt")


def main():
    print("=" * 85)
    print("TRAINING & BENCHMARKING SCALE-INVARIANT DDQN AND PPO META-CONTROLLERS")
    print("ON LARGE-SCALE 5,184-NODE GRAPHS (72x72)")
    print("=" * 85)
    t_start = time.time()

    H, W = 72, 72
    num_nodes = H * W

    # 1. Initialize Environments
    print(f"\n[1] Initializing Graphs ({H}x{W} = {num_nodes:,} nodes)...")
    train_graphs = [
        GridGraph(height=H, width=W, start=(0, 0), goal=(H - 1, W - 1), seed=101),
        GridGraph(height=H, width=W, start=(0, 0), goal=(H - 1, W - 1), seed=102)
    ]
    test_graph = GridGraph(height=H, width=W, start=(0, 0), goal=(H - 1, W - 1), seed=201)

    world_model = load_saved_world_model()
    critic = ModelBasedDijkstraCritic()

    print("  Precomputing Model-Based Dijkstra cost-to-go fields...")
    for g in train_graphs:
        critic.precompute(g, world_model)
    critic.precompute(test_graph, world_model)
    print("  Precomputation complete!")

    drift_gens = [
        RandomWalkDrift(seed=301),
        BatteryDrivenDrift(seed=302),
        SuddenJumpDrift(seed=303, jump_prob=0.25)
    ]

    # Scale-Invariant Environment
    env = MetaControllerEnv(
        graphs=train_graphs,
        drift_generators=drift_gens,
        world_model=world_model,
        critic=critic,
        compute_penalty_lambda=0.03,
        ref_expansions=150.0,
        max_steps_per_episode=160,
        scale_invariant=True
    )

    # -------------------------------------------------------------
    # 2. TRAIN SCALE-INVARIANT DOUBLE DQN
    # -------------------------------------------------------------
    # 2. SCALE-INVARIANT DOUBLE DQN
    # -------------------------------------------------------------
    dqn_agent = DoubleDQNAgent(lr=1e-3, gamma=0.95, buffer_capacity=15000)
    if os.path.exists(SCALE_INVARIANT_DQN_PATH) and "--retrain" not in sys.argv:
        dqn_agent.load(SCALE_INVARIANT_DQN_PATH)
        print(f"\n[2] Loaded existing Scale-Invariant Double DQN from: {SCALE_INVARIANT_DQN_PATH}")
    else:
        print("\n[2] Training Scale-Invariant Double DQN Agent (40 Episodes)...")
        t0_dqn = time.time()
        num_episodes = 40
        epsilon = 0.6

        for ep in range(num_episodes):
            state = env.reset()
            done = False
            ep_rew = 0.0
            ep_exp = 0
            step_count = 0

            while not done:
                action = dqn_agent.select_action(state, epsilon=epsilon)
                next_state, reward, done, info = env.step(action)
                dqn_agent.replay_buffer.push(state, action, reward, next_state, done)
                dqn_agent.update(batch_size=64)
                state = next_state
                ep_rew += reward
                ep_exp += info['expansions']
                step_count += 1

            dqn_agent.update_target(tau=0.08)
            epsilon = max(0.05, epsilon * 0.93)

            if (ep + 1) % 10 == 0 or ep == num_episodes - 1:
                print(f"  DQN Episode {ep+1:2d}/{num_episodes} | Steps: {step_count:3d} | "
                      f"Expansions: {ep_exp:5d} | Total Reward: {ep_rew:6.2f} | Epsilon: {epsilon:.3f}")

        t_dqn = time.time() - t0_dqn
        dqn_agent.save(SCALE_INVARIANT_DQN_PATH)
        print(f"  [SAVED] Scale-Invariant Double DQN saved to: {SCALE_INVARIANT_DQN_PATH} (in {t_dqn:.2f}s)")

    # -------------------------------------------------------------
    # 3. SCALE-INVARIANT PPO META-CONTROLLER
    # -------------------------------------------------------------
    ppo_agent = PPOMetaControllerAgent(
        lr=5e-4,
        gamma=0.95,
        gae_lambda=0.95,
        clip_ratio=0.2,
        value_coef=0.5,
        entropy_coef=0.02,
        ppo_epochs=4,
        batch_size=64
    )
    if os.path.exists(PPO_CHECKPOINT_PATH) and "--retrain" not in sys.argv:
        ppo_agent.load(PPO_CHECKPOINT_PATH)
        print(f"\n[3] Loaded existing Scale-Invariant PPO from: {PPO_CHECKPOINT_PATH}")
    else:
        print("\n[3] Training Scale-Invariant PPO Meta-Controller (40 Episodes)...")
        t0_ppo = time.time()
        num_episodes = 40

        for ep in range(num_episodes):
            state = env.reset()
            done = False
            ep_rew = 0.0
            ep_exp = 0
            step_count = 0

            while not done:
                action, log_prob, value = ppo_agent.select_action(state, deterministic=False)
                next_state, reward, done, info = env.step(action)
                ppo_agent.buffer.add(state, action, reward, done, log_prob, value)
                state = next_state
                ep_rew += reward
                ep_exp += info['expansions']
                step_count += 1

            # Perform PPO on-policy update at the end of each episode
            _, _, last_val = ppo_agent.select_action(state, deterministic=True)
            train_stats = ppo_agent.update(last_val=last_val if not done else 0.0)

            if (ep + 1) % 10 == 0 or ep == num_episodes - 1:
                loss_val = train_stats.get('loss', 0.0)
                print(f"  PPO Episode {ep+1:2d}/{num_episodes} | Steps: {step_count:3d} | "
                      f"Expansions: {ep_exp:5d} | Total Reward: {ep_rew:6.2f} | PPO Loss: {loss_val:.4f}")

        t_ppo = time.time() - t0_ppo
        ppo_agent.save(PPO_CHECKPOINT_PATH)
        print(f"  [SAVED] Scale-Invariant PPO saved to: {PPO_CHECKPOINT_PATH} (in {t_ppo:.2f}s)")

    # -------------------------------------------------------------
    # 4. HEAD-TO-HEAD BENCHMARK ON COMMON HELD-OUT 5K+ GRAPH
    # -------------------------------------------------------------
    print("\n[4] Running Head-to-Head Benchmark on Held-Out 5,184-Node Graph (Seed 201)")
    print("    Under Unseen Periodic Oscillation Drift (Period = 16 steps)...")

    legacy_dqn = load_saved_meta_controller(DQN_CHECKPOINT_PATH)
    oracle = TrueCostOracle(test_graph)
    unseen_drift = PeriodicOscillationDrift(period=16, seed=999)
    planner = TruncatedMOASearch(max_expansions=3000)

    policies = {
        "Greedy_1Step_Lookahead": make_fixed_h_policy(1),
        "Fixed_Lookahead_Depth_2": make_fixed_h_policy(2),
        "Fixed_Lookahead_Depth_4": make_fixed_h_policy(4),
        "Legacy_Scale_Sensitive_DDQN": make_dqn_policy(legacy_dqn, scale_invariant=False),
        "Scale_Invariant_DDQN": make_dqn_policy(dqn_agent, scale_invariant=True),
        "Scale_Invariant_PPO": make_ppo_policy(ppo_agent, scale_invariant=True),
        "Full_Replanner_MOA": make_fixed_h_policy(999)
    }

    results = {}
    print("\n" + "=" * 115)
    print(f"{'Policy Name':30s} | {'Goal':5s} | {'Steps':5s} | {'Expansions':10s} | {'Mean Regret':11s} | {'Total Time':10s} | {'Latency/Step':12s}")
    print("=" * 115)

    for pol_name, pol_fn in policies.items():
        curr_node = test_graph.start
        curr_w = unseen_drift.reset()
        prev_w = curr_w.copy()
        w_last_deep = curr_w.copy()
        step = 0
        max_steps = 180
        total_regret = 0.0
        total_expansions = 0
        t0_ep = time.perf_counter()

        last_expansions = 0
        steps_since_deep = 0
        cached_plans = []
        action_history = []

        while curr_node != test_graph.goal and step < max_steps:
            context = {
                'node': curr_node,
                'weights': curr_w,
                'prev_weights': prev_w,
                'w_last_deep': w_last_deep,
                'step': step,
                'dist_to_goal': test_graph.manhattan_dist(curr_node, test_graph.goal),
                'last_expansions': last_expansions,
                'steps_since_deep': steps_since_deep,
                'cached_plans': cached_plans,
                'graph': test_graph,
                'world_model': world_model,
                'critic': critic,
                'planner': planner
            }
            H, eps = pol_fn(context)
            action_history.append((H, eps))

            if H >= 4:
                w_last_deep = curr_w.copy()
                steps_since_deep = 0
            else:
                steps_since_deep += 1

            plans, expansions = planner.search(
                graph=test_graph,
                root=curr_node,
                H=H,
                world_model=world_model,
                critic=critic,
                epsilon=eps
            )
            total_expansions += expansions
            last_expansions = expansions
            cached_plans = plans

            best_plan, _ = select_best_plan(
                plans,
                curr_w,
                oracle.z_ideal,
                oracle.z_nadir
            )

            if best_plan is not None and best_plan['first_action'] != -1:
                action = best_plan['first_action']
            else:
                action = oracle.get_oracle_best_action(curr_node, curr_w)

            regret, _, _ = oracle.get_action_regret(curr_node, action, curr_w)
            total_regret += regret

            next_node, true_cost = test_graph.get_step_cost(curr_node, action)
            curr_node = next_node
            step += 1

            prev_w = curr_w.copy()
            curr_w = unseen_drift.step(energy_spent=float(true_cost[1]))

        ep_duration = time.perf_counter() - t0_ep
        mean_regret = total_regret / max(1, step)
        latency_per_step = (ep_duration / max(1, step)) * 1000.0
        success = (curr_node == test_graph.goal)

        results[pol_name] = {
            'success': success,
            'steps': step,
            'expansions': total_expansions,
            'mean_regret': mean_regret,
            'total_time': ep_duration,
            'latency_per_step_ms': latency_per_step,
            'action_history': action_history
        }

        print(f"{pol_name:30s} | {str(success):5s} | {step:5d} | {total_expansions:10,d} | "
              f"{mean_regret:11.4f} | {ep_duration:9.2f}s | {latency_per_step:10.2f} ms")

    print("=" * 115)
    total_elapsed = time.time() - t_start
    print(f"\nEntire Benchmark completed in {total_elapsed:.2f} seconds.")


if __name__ == "__main__":
    main()
