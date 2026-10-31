#!/usr/bin/env python3
"""
Generate a publication-quality animated GIF showing the live Adaptive Meta-Controller
navigating the 60x60 grid with an unmodeled deceptive U-trap cul-de-sac.
Shows the agent cruising at H=0 on open terrain, detecting stagnation, shifting gears
to H=4 and H=8 to escape, and returning to H=0 on the final stretch to the goal.
"""

import os
import sys
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph, ACTION_DELTAS
from WORLD_MODEL_INTEGRATION.env.drift_generators import PeriodicOscillationDrift
from WORLD_MODEL_INTEGRATION.env.oracle import TrueCostOracle
from WORLD_MODEL_INTEGRATION.models import load_saved_world_model
from WORLD_MODEL_INTEGRATION.models.critic import ModelBasedDijkstraCritic
from WORLD_MODEL_INTEGRATION.planner.truncated_moa import TruncatedMOASearch
from WORLD_MODEL_INTEGRATION.planner.tchebycheff import select_best_plan
from WORLD_MODEL_INTEGRATION.eval.baselines import build_meta_state
from WORLD_MODEL_INTEGRATION.test_deceptive_trap_adaptive_h8 import DeceptiveUTrapGridGraph

def generate_gif(output_path="assets/adaptive_navigation_demo.gif", sample_interval=2):
    print("Initializing environment and models for animated GIF...")
    test_graph = DeceptiveUTrapGridGraph(height=60, width=60, seed=777)
    clean_graph = GridGraph(height=60, width=60, seed=777)
    world_model = load_saved_world_model()
    critic = ModelBasedDijkstraCritic()
    critic.precompute(clean_graph, world_model)
    oracle = TrueCostOracle(test_graph)
    drift = PeriodicOscillationDrift(period=16, seed=888)
    planner = TruncatedMOASearch(max_expansions=15000)

    curr = test_graph.start
    curr_w = drift.reset()
    prev_w = curr_w.copy()
    w_last_deep = curr_w.copy()
    step = 0
    max_steps = 180

    tracker = {'best_dist': float('inf'), 'stagnant_steps': 0}
    last_exp = 0
    steps_since_deep = 0
    cached_plans = []

    trajectory = [curr]
    h_history = []
    stag_history = []
    w_history = [curr_w.copy()]
    exp_history = []

    print("Simulating trajectory...")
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
        stag_history.append(stagnation)

        if stagnation >= 0.5:
            H = 8
            eps = 0.05
        elif stagnation >= 0.2:
            H = 4
            eps = 0.05
        else:
            H = 0
            eps = 0.05

        h_history.append(H)
        if H >= 4:
            w_last_deep = curr_w.copy()
            steps_since_deep = 0
        else:
            steps_since_deep += 1

        plans, exp = planner.search(test_graph, curr, H, world_model, critic, eps)
        last_exp = exp
        exp_history.append(exp)
        cached_plans = plans

        plan, _ = select_best_plan(plans, curr_w, oracle.z_ideal, oracle.z_nadir)
        act = plan['first_action'] if plan else oracle.get_oracle_best_action(curr, curr_w)

        nxt, cost = test_graph.get_step_cost(curr, act)
        curr = nxt
        step += 1
        trajectory.append(curr)

        prev_w = curr_w.copy()
        curr_w = drift.step(energy_spent=float(cost[1]))
        w_history.append(curr_w.copy())

    print(f"Simulation completed in {step} steps. Rendering frames...")

    # Rendering frames
    frames = []
    # Sample every N steps, plus guarantee capture around the trap
    step_indices = []
    for s in range(0, step, sample_interval):
        step_indices.append(s)
    # Always include steps 35 to 65 densely
    for s in range(35, min(65, step)):
        if s not in step_indices:
            step_indices.append(s)
    step_indices.append(step - 1)
    step_indices = sorted(list(set(step_indices)))

    # Base terrain color grid for map
    # 0: Highway (pale green), 1: Rough (khaki), 2: Marsh (light cyan), 3: Hazard (light salmon)
    cmap = matplotlib.colors.ListedColormap(['#d4f0d4', '#e8dfbe', '#d0e8f2', '#ffd0d0'])
    terrain_img = test_graph.terrain_map

    total_frames = len(step_indices)
    for f_idx, s in enumerate(step_indices):
        fig = plt.figure(figsize=(15, 7), dpi=140)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1.0], height_ratios=[1.0, 1.0])

        # ----------------------------------------------------
        # Panel 1: Live 2D Grid Map
        # ----------------------------------------------------
        ax_map = fig.add_subplot(gs[:, 0])
        ax_map.imshow(terrain_img, cmap=cmap, origin='upper', extent=[0, 60, 60, 0], alpha=0.85)

        # Draw U-Trap Wall
        # Bottom wall: row 25, cols 12 to 35
        ax_map.add_patch(patches.Rectangle((11.5, 24.5), 24, 1.0, color='darkred', zorder=4))
        # Left wall: col 12, rows 21 to 25
        ax_map.add_patch(patches.Rectangle((11.5, 20.5), 1.0, 4.0, color='darkred', zorder=4))
        # Right wall: col 35, rows 21 to 25
        ax_map.add_patch(patches.Rectangle((34.5, 20.5), 1.0, 4.0, color='darkred', zorder=4, label='Impassable Barrier'))

        # Entrance mouth line (row 20)
        ax_map.plot([12.5, 34.5], [20.5, 20.5], color='navy', linestyle='--', linewidth=2, zorder=5, label='Cul-de-Sac Mouth')

        # Start and Goal markers
        ax_map.scatter([0.5], [0.5], color='blue', s=160, marker='o', zorder=6, label='Start (0,0)')
        ax_map.scatter([59.5], [59.5], color='gold', edgecolors='black', s=240, marker='*', zorder=6, label='Goal (59,59)')

        # Draw Trajectory up to step s with color based on H
        traj_sub = trajectory[:s + 1]
        for i in range(len(traj_sub) - 1):
            h_val = h_history[i]
            c = '#2ca02c' if h_val == 0 else ('#ff7f0e' if h_val == 4 else '#9467bd')
            lw = 2.0 if h_val == 0 else (3.0 if h_val == 4 else 3.8)
            r1, c1 = traj_sub[i]
            r2, c2 = traj_sub[i+1]
            ax_map.plot([c1 + 0.5, c2 + 0.5], [r1 + 0.5, r2 + 0.5], color=c, linewidth=lw, zorder=7)

        # Current Agent Position
        curr_r, curr_c = trajectory[s]
        curr_h = h_history[min(s, len(h_history) - 1)]
        agent_color = '#2ca02c' if curr_h == 0 else ('#ff7f0e' if curr_h == 4 else '#9467bd')
        ax_map.scatter([curr_c + 0.5], [curr_r + 0.5], color=agent_color, edgecolors='black', s=200, zorder=10)

        # Draw lookahead footprint circle
        if curr_h > 0:
            circle = patches.Circle((curr_c + 0.5, curr_r + 0.5), curr_h, color=agent_color, fill=False, linestyle='--', linewidth=2.0, zorder=8)
            ax_map.add_patch(circle)

        status_text = "CRUISING (H=0)" if curr_h == 0 else (f"ESCALATING LOOKAHEAD (H={curr_h})" if curr_h == 4 else "DEEP CUL-DE-SAC ESCAPE (H=8)")
        ax_map.set_title(f"Mission Navigation Map (Step {s}/{step})\nMode: {status_text}", fontsize=12, fontweight='bold', color=agent_color)
        ax_map.set_xlim(0, 60)
        ax_map.set_ylim(60, 0)
        ax_map.set_xlabel("Grid Columns (X)", fontsize=10)
        ax_map.set_ylabel("Grid Rows (Y)", fontsize=10)
        ax_map.legend(loc='lower left', fontsize=8, framealpha=0.9)

        # ----------------------------------------------------
        # Panel 2: Live Lookahead Horizon H(t) History
        # ----------------------------------------------------
        ax_h = fig.add_subplot(gs[0, 1])
        steps_axis = np.arange(s + 1)
        h_vals_plot = h_history[:s + 1]
        ax_h.step(steps_axis, h_vals_plot, where='post', color='#1f77b4', linewidth=2.5, label='Lookahead Depth H')
        ax_h.set_xlim(0, max(step, 145))
        ax_h.set_ylim(-0.5, 9.0)
        ax_h.set_yticks([0, 1, 2, 4, 8])
        ax_h.set_ylabel("Lookahead Depth (H)", fontsize=10)
        ax_h.grid(True, linestyle=':', alpha=0.6)
        ax_h.set_title("Dynamic Meta-Controller Lookahead Depth H(t)", fontsize=11, fontweight='bold')
        ax_h.axhspan(-0.5, 0.5, color='#d4f0d4', alpha=0.3, label='H=0: Zero Extra Compute')
        ax_h.axhspan(3.5, 8.5, color='#fff2cc', alpha=0.3, label='H>=4: Trap Avoidance')
        ax_h.legend(loc='upper right', fontsize=8)

        # ----------------------------------------------------
        # Panel 3: Live Drifting Preferences & Stagnation Level
        # ----------------------------------------------------
        ax_pref = fig.add_subplot(gs[1, 1])
        weights_now = w_history[min(s, len(w_history) - 1)]
        bars = ax_pref.bar(['Time Weight', 'Energy Weight', 'Risk Weight'], weights_now, color=['#3498db', '#e74c3c', '#9b59b6'], edgecolor='black', width=0.5)
        ax_pref.set_ylim(0, 1.0)
        ax_pref.set_ylabel("Preference Weight", fontsize=10)
        for b in bars:
            val = b.get_height()
            ax_pref.text(b.get_x() + b.get_width()/2., val + 0.03, f"{val:.2f}", ha='center', fontsize=9, fontweight='bold')

        stag_now = stag_history[min(s, len(stag_history) - 1)]
        cum_exp = sum(exp_history[:s + 1])
        ax_pref.set_title(f"Dynamic Preferences & Telemetry\nStagnation Gauge: {stag_now:.2f} | Total Expansions: {cum_exp:,}", fontsize=11, fontweight='bold')
        ax_pref.grid(axis='y', linestyle=':', alpha=0.5)

        plt.tight_layout()

        # Convert figure to PIL image
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf)
        frames.append(img.copy())
        buf.close()

    print(f"Total frames generated: {len(frames)}. Saving animated GIF...")
    # Add extra pause on final frame
    frames_with_pause = frames + [frames[-1]] * 12
    # Ensure parent directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    frames_with_pause[0].save(
        output_path,
        save_all=True,
        append_images=frames_with_pause[1:],
        duration=120,  # 120ms per frame
        loop=0,
        optimize=True
    )
    print(f"Animated GIF successfully saved to: {output_path}")

    # Also mirror to WORLD_MODEL_INTEGRATION/assets/
    mirror_path = os.path.join(PROJECT_ROOT, "WORLD_MODEL_INTEGRATION", "assets", os.path.basename(output_path))
    os.makedirs(os.path.dirname(mirror_path), exist_ok=True)
    frames_with_pause[0].save(
        mirror_path,
        save_all=True,
        append_images=frames_with_pause[1:],
        duration=120,
        loop=0,
        optimize=True
    )
    print(f"Mirrored GIF successfully saved to: {mirror_path}")

if __name__ == "__main__":
    generate_gif()
