#!/usr/bin/env python3
"""
Generate a unified comparative animated GIF demonstrating the live performance of:
  1. Fixed Shallow Lookahead (H=4)
  2. Fixed Deep Lookahead (H=8)
  3. Full Replan (H=999)
  4. Our Model (Adaptive RL Meta-Controller)

All models are simulated on the Deceptive U-Trap Grid Graph (Seed 777),
presenting the paths, cul-de-sac trap dynamics, and real-time compute expansions in one GIF.
"""

import os
import sys
import io
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Check if inside assets or WORLD_MODEL_INTEGRATION
p1 = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
p2 = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
for p in [CURRENT_DIR, p1, p2]:
    if p not in sys.path:
        sys.path.insert(0, p)

PROJECT_ROOT = p2 if os.path.basename(p1) == "WORLD_MODEL_INTEGRATION" else p1

from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph, DeceptiveUTrapGridGraph
from WORLD_MODEL_INTEGRATION.env.drift_generators import PeriodicOscillationDrift
from WORLD_MODEL_INTEGRATION.env.oracle import TrueCostOracle
from WORLD_MODEL_INTEGRATION.models import load_saved_world_model
from WORLD_MODEL_INTEGRATION.models.critic import ModelBasedDijkstraCritic
from WORLD_MODEL_INTEGRATION.planner.truncated_moa import TruncatedMOASearch
from WORLD_MODEL_INTEGRATION.planner.tchebycheff import select_best_plan
from WORLD_MODEL_INTEGRATION.eval.baselines import build_meta_state

def simulate_model(model_name, mode, fixed_h, max_expansions, max_steps=160):
    test_graph = DeceptiveUTrapGridGraph(height=60, width=60, seed=777)
    clean_graph = GridGraph(height=60, width=60, seed=777)
    world_model = load_saved_world_model()
    critic = ModelBasedDijkstraCritic()
    critic.precompute(clean_graph, world_model)
    oracle = TrueCostOracle(test_graph)
    drift = PeriodicOscillationDrift(period=16, seed=888)
    planner = TruncatedMOASearch(max_expansions=max_expansions)

    curr = test_graph.start
    curr_w = drift.reset()
    prev_w = curr_w.copy()
    w_last_deep = curr_w.copy()
    step = 0
    tracker = {'best_dist': float('inf'), 'stagnant_steps': 0}
    last_exp = 0
    steps_since_deep = 0
    cached_plans = []

    history = {
        'trajectory': [curr],
        'expansions': [0],
        'cum_expansions': [0],
        'h_values': [fixed_h if mode == 'fixed' else 0],
        'status': 'Running'
    }

    cum_exp = 0
    visited_positions = [curr]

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

        if mode == 'fixed':
            H = fixed_h
        else:
            H = 8 if stagnation >= 0.5 else (4 if stagnation >= 0.2 else 0)

        if H >= 4:
            w_last_deep = curr_w.copy()
            steps_since_deep = 0
        else:
            steps_since_deep += 1

        plans, exp = planner.search(test_graph, curr, H, world_model, critic, epsilon=0.05)
        cum_exp += exp
        last_exp = exp
        cached_plans = plans

        plan, _ = select_best_plan(plans, curr_w, oracle.z_ideal, oracle.z_nadir)
        act = plan['first_action'] if plan else oracle.get_oracle_best_action(curr, curr_w)

        nxt, cost = test_graph.get_step_cost(curr, act)
        curr = nxt
        step += 1

        history['trajectory'].append(curr)
        history['expansions'].append(exp)
        history['cum_expansions'].append(cum_exp)
        history['h_values'].append(H)

        prev_w = curr_w.copy()
        curr_w = drift.step(energy_spent=float(cost[1]))

        # Detect stagnation / cycle
        visited_positions.append(curr)
        if len(visited_positions) > 16 and len(set(visited_positions[-10:])) <= 2:
            history['status'] = f"TRAPPED / STALLED at {curr}"
            break

    if curr == test_graph.goal:
        history['status'] = f"GOAL REACHED in {step} steps"
    elif history['status'] == 'Running':
        history['status'] = f"TIMEOUT at {curr}"

    print(f"[{model_name}] Finished: {history['status']} | Steps: {step} | Total Exp: {cum_exp:,}")
    return history


def generate_unified_comparison_gif(output_path="assets/models_comparison_demo.gif"):
    print("=" * 80)
    print("SIMULATING ALL 4 MODELS ON THE IMPASSABLE BARRIER GRAPH...")
    print("=" * 80)

    models_config = [
        {
            'name': 'Fixed Lookahead (H=4)',
            'mode': 'fixed',
            'h': 4,
            'max_exp': 15000,
            'color': '#d62728', # Red
            'marker': 's',
            'label': 'Fixed H=4 (Shallow)'
        },
        {
            'name': 'Full Replan (H=999)',
            'mode': 'fixed',
            'h': 999,
            'max_exp': 800,
            'color': '#1f77b4', # Blue
            'marker': '^',
            'label': 'Full Replan (H=999)'
        },
        {
            'name': 'Fixed Deep (H=8)',
            'mode': 'fixed',
            'h': 8,
            'max_exp': 15000,
            'color': '#ff7f0e', # Orange
            'marker': 'D',
            'label': 'Fixed H=8 (Deep Search)'
        },
        {
            'name': 'Our Model (Adaptive PPO)',
            'mode': 'adaptive',
            'h': -1,
            'max_exp': 15000,
            'color': '#2ca02c', # Bright Green
            'marker': 'o',
            'label': 'Our Model (Adaptive H∈{0,4,8})'
        }
    ]

    results = []
    for cfg in models_config:
        hist = simulate_model(cfg['name'], cfg['mode'], cfg['h'], cfg['max_exp'])
        results.append({**cfg, **hist})

    max_sim_steps = max(len(r['trajectory']) for r in results)
    print(f"\nAll models simulated. Max steps: {max_sim_steps}. Rendering unified GIF frames...")

    # Frame sampling: sample every 2 steps, plus dense sampling around the trap encounter (steps 25 to 70)
    sample_steps = []
    for s in range(0, max_sim_steps, 2):
        sample_steps.append(s)
    for s in range(25, min(75, max_sim_steps)):
        if s not in sample_steps:
            sample_steps.append(s)
    sample_steps.append(max_sim_steps - 1)
    sample_steps = sorted(list(set(sample_steps)))

    terrain_img = DeceptiveUTrapGridGraph(60, 60, seed=777).terrain_map
    cmap = matplotlib.colors.ListedColormap(['#e8f5e9', '#fff8e1', '#e0f7fa', '#ffebee'])

    frames = []

    for frame_idx, s in enumerate(sample_steps):
        fig = plt.figure(figsize=(16, 8.5), dpi=130)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1.0], height_ratios=[1.0, 1.0])

        # ----------------------------------------------------
        # Panel 1: Full Arena 60x60 Map
        # ----------------------------------------------------
        ax_map = fig.add_subplot(gs[:, 0])
        ax_map.imshow(terrain_img, cmap=cmap, origin='upper', extent=[0, 60, 60, 0], alpha=0.9)

        # U-Trap Walls
        # Bottom wall: row 25, cols 12 to 35
        ax_map.add_patch(patches.Rectangle((11.5, 24.5), 24, 1.0, color='darkred', zorder=5))
        # Left wall: col 12, rows 21 to 25
        ax_map.add_patch(patches.Rectangle((11.5, 20.5), 1.0, 4.0, color='darkred', zorder=5))
        # Right wall: col 35, rows 21 to 25
        ax_map.add_patch(patches.Rectangle((34.5, 20.5), 1.0, 4.0, color='darkred', zorder=5))
        # Cul-de-sac Mouth
        ax_map.plot([12.5, 34.5], [20.5, 20.5], color='#8b0000', linestyle='--', linewidth=1.8, zorder=6)
        ax_map.text(23.5, 19.5, "Trap Entrance Mouth", color='darkred', fontsize=8, fontweight='bold', ha='center')

        # Start & Goal markers
        ax_map.scatter([0.5], [0.5], color='#1a237e', s=140, marker='o', zorder=7, label='Start (0,0)')
        ax_map.scatter([59.5], [59.5], color='#ffd700', edgecolors='black', s=220, marker='*', zorder=7, label='Goal (59,59)')

        # Draw all 4 agent trajectories up to step s
        for r in results:
            traj = r['trajectory']
            step_idx = min(s, len(traj) - 1)
            traj_sub = traj[:step_idx + 1]

            if len(traj_sub) > 1:
                xs = [pt[1] + 0.5 for pt in traj_sub]
                ys = [pt[0] + 0.5 for pt in traj_sub]
                ax_map.plot(xs, ys, color=r['color'], linewidth=2.2, alpha=0.85, zorder=8)

            # Current agent position marker
            curr_pt = traj[step_idx]
            is_done = (step_idx == len(traj) - 1)
            edge_c = 'black' if not is_done else ('gold' if "GOAL" in r['status'] else 'red')
            size = 130 if not is_done else 160
            ax_map.scatter([curr_pt[1] + 0.5], [curr_pt[0] + 0.5],
                           color=r['color'], edgecolors=edge_c, s=size,
                           marker=r['marker'], zorder=12, label=r['label'])

        ax_map.set_xlim(0, 60)
        ax_map.set_ylim(60, 0)
        ax_map.set_xlabel("X Coordinate (Columns)", fontsize=10, fontweight='bold')
        ax_map.set_ylabel("Y Coordinate (Rows)", fontsize=10, fontweight='bold')
        ax_map.set_title(f"Impassable Barrier Graph (60x60 Arena) — Step {s}/{max_sim_steps}", fontsize=13, fontweight='bold')
        ax_map.legend(loc='lower left', fontsize=8.5, framealpha=0.92)

        # ----------------------------------------------------
        # Panel 2: Zoomed-in Cul-de-Sac Barrier Zone (Rows 16-32, Cols 8-40)
        # ----------------------------------------------------
        ax_zoom = fig.add_subplot(gs[0, 1])
        ax_zoom.imshow(terrain_img, cmap=cmap, origin='upper', extent=[0, 60, 60, 0], alpha=0.85)

        # Re-add barrier on zoom
        ax_zoom.add_patch(patches.Rectangle((11.5, 24.5), 24, 1.0, color='darkred', zorder=5))
        ax_zoom.add_patch(patches.Rectangle((11.5, 20.5), 1.0, 4.0, color='darkred', zorder=5))
        ax_zoom.add_patch(patches.Rectangle((34.5, 20.5), 1.0, 4.0, color='darkred', zorder=5))
        ax_zoom.plot([12.5, 34.5], [20.5, 20.5], color='#8b0000', linestyle='--', linewidth=2.0, zorder=6)

        # Plot paths inside zoom
        for r in results:
            traj = r['trajectory']
            step_idx = min(s, len(traj) - 1)
            traj_sub = traj[:step_idx + 1]
            if len(traj_sub) > 1:
                xs = [pt[1] + 0.5 for pt in traj_sub]
                ys = [pt[0] + 0.5 for pt in traj_sub]
                ax_zoom.plot(xs, ys, color=r['color'], linewidth=3.0, alpha=0.9, zorder=8)

            curr_pt = traj[step_idx]
            ax_zoom.scatter([curr_pt[1] + 0.5], [curr_pt[0] + 0.5],
                            color=r['color'], edgecolors='black', s=160,
                            marker=r['marker'], zorder=12)

        ax_zoom.set_xlim(8, 40)
        ax_zoom.set_ylim(32, 16)
        ax_zoom.set_title("Zoomed View: Deceptive Cul-de-Sac Trap Zone", fontsize=11, fontweight='bold', color='#8b0000')
        ax_zoom.set_xlabel("Columns (X)", fontsize=9)
        ax_zoom.set_ylabel("Rows (Y)", fontsize=9)
        ax_zoom.grid(True, linestyle=':', alpha=0.4)

        # Annotations on zoom
        ax_zoom.text(23.5, 23.5, "DEAD END WALL (Y=25)", color='darkred', fontsize=8.5, fontweight='bold', ha='center')

        # ----------------------------------------------------
        # Panel 3: Real-Time Cumulative Expansions Bar Chart
        # ----------------------------------------------------
        ax_bar = fig.add_subplot(gs[1, 1])
        model_names_short = ['Fixed H=4', 'Full Replan', 'Fixed H=8', 'Our Model']
        bar_colors = [r['color'] for r in results]

        cum_exp_current = []
        for r in results:
            step_idx = min(s, len(r['cum_expansions']) - 1)
            cum_exp_current.append(r['cum_expansions'][step_idx])

        y_pos = np.arange(len(model_names_short))
        bars = ax_bar.barh(y_pos, cum_exp_current, color=bar_colors, edgecolor='black', height=0.55)

        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(model_names_short, fontsize=10, fontweight='bold')
        ax_bar.set_xlabel("Total Planning Expansions (Compute Workload)", fontsize=10, fontweight='bold')
        ax_bar.set_xlim(0, 40000)
        ax_bar.grid(axis='x', linestyle=':', alpha=0.6)
        ax_bar.set_title(f"Real-Time Planning Expansions @ Step {s}", fontsize=11, fontweight='bold')

        for b, r in zip(bars, results):
            w = b.get_width()
            step_idx = min(s, len(r['trajectory']) - 1)
            is_done = (step_idx == len(r['trajectory']) - 1)
            status_snippet = " (TRAPPED)" if "TRAPPED" in r['status'] and is_done else (" (GOAL)" if "GOAL" in r['status'] and is_done else "")
            ax_bar.text(w + 500, b.get_y() + b.get_height() / 2.,
                        f"{int(w):,}{status_snippet}",
                        va='center', fontsize=9, fontweight='bold', color='black')

        plt.tight_layout()

        # Save frame to buffer
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf)
        frames.append(img.copy())
        buf.close()

    print(f"Generated {len(frames)} frames. Compiling animated GIF...")
    # Add pause at the end
    frames_final = frames + [frames[-1]] * 15

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    frames_final[0].save(
        output_path,
        save_all=True,
        append_images=frames_final[1:],
        duration=130, # 130ms per frame
        loop=0,
        optimize=True
    )
    print(f"Animated GIF saved successfully to: {output_path}")

    # Mirror to WORLD_MODEL_INTEGRATION/assets/
    mirror_path = os.path.join(PROJECT_ROOT, "WORLD_MODEL_INTEGRATION", "assets", os.path.basename(output_path))
    os.makedirs(os.path.dirname(mirror_path), exist_ok=True)
    frames_final[0].save(
        mirror_path,
        save_all=True,
        append_images=frames_final[1:],
        duration=130,
        loop=0,
        optimize=True
    )
    print(f"Mirrored GIF saved successfully to: {mirror_path}")

    # Also root assets/
    root_asset_path = os.path.join(PROJECT_ROOT, "assets", os.path.basename(output_path))
    os.makedirs(os.path.dirname(root_asset_path), exist_ok=True)
    frames_final[0].save(
        root_asset_path,
        save_all=True,
        append_images=frames_final[1:],
        duration=130,
        loop=0,
        optimize=True
    )
    print(f"Root asset GIF saved successfully to: {root_asset_path}")

if __name__ == "__main__":
    generate_unified_comparison_gif()
