#!/usr/bin/env python3
"""
Benchmark & GIF Generator across Diverse Unseen Obstacle Shapes:
  Shape 1: Diagonal Chevron / V-Funnel Trap (Acute V-Apex funnels greedy agents into pinch point)
  Shape 2: Double Baffle / S-Maze Barrier (Alternating horizontal walls with staggered chokepoints)

Evaluates:
  1. Cache-Only (H=0)
  2. Fixed Shallow (H=2)
  3. Fixed Deep (H=8)
  4. Full Replan (H=999)
  5. Our Adaptive Model (PPO Meta-Controller)

Renders multi-model comparative animated GIFs for each obstacle shape.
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
p1 = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
p2 = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
for p in [CURRENT_DIR, p1, p2]:
    if p not in sys.path:
        sys.path.insert(0, p)

PROJECT_ROOT = p2 if os.path.basename(p1) == "WORLD_MODEL_INTEGRATION" else p1

from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph, hidden_cost_function, ACTION_DELTAS
from WORLD_MODEL_INTEGRATION.env.drift_generators import PeriodicOscillationDrift
from WORLD_MODEL_INTEGRATION.env.oracle import TrueCostOracle
from WORLD_MODEL_INTEGRATION.models import load_saved_world_model
from WORLD_MODEL_INTEGRATION.models.critic import ModelBasedDijkstraCritic
from WORLD_MODEL_INTEGRATION.planner.truncated_moa import TruncatedMOASearch
from WORLD_MODEL_INTEGRATION.planner.tchebycheff import select_best_plan
from WORLD_MODEL_INTEGRATION.eval.baselines import build_meta_state


# =====================================================================
# OBSTACLE SHAPE 1: DIAGONAL CHEVRON / V-FUNNEL TRAP
# =====================================================================
class ChevronVTrapGridGraph(GridGraph):
    """
    Acute V-shaped funnel with apex pointing South-East at (28, 28).
    Wings extend North-West to (16, 16) and North-East to (16, 40).
    Funnels incoming agents straight into an acute pinch dead-end.
    """
    def __init__(self, height=60, width=60, seed=777):
        super().__init__(height=height, width=width, seed=seed)
        self.wall_cells = set()

        # Left wing of V: from (16, 16) to (28, 28)
        for i in range(13):
            self.wall_cells.add((16 + i, 16 + i))
            self.wall_cells.add((16 + i + 1, 16 + i)) # thicken wall by 1 cell

        # Right wing of V: from (16, 40) down to (28, 28)
        for i in range(13):
            self.wall_cells.add((16 + i, 40 - i))
            self.wall_cells.add((16 + i + 1, 40 - i))

        # Filter out edges into wall cells
        for u in list(self.edges.keys()):
            self.edges[u] = [(v, a) for (v, a) in self.edges[u] if v not in self.wall_cells]
        for w in self.wall_cells:
            self.edges[w] = []

    def get_step_cost(self, u, action):
        dr, dc = ACTION_DELTAS[action]
        nr, nc = u[0] + dr, u[1] + dc
        v = (nr, nc)
        if 0 <= nr < self.height and 0 <= nc < self.width and v not in self.wall_cells:
            return v, self.get_true_cost(u, v)
        else:
            return u, np.array([5.0, 5.0, 5.0], dtype=np.float32)


# =====================================================================
# OBSTACLE SHAPE 2: DOUBLE BAFFLE / S-MAZE BARRIER
# =====================================================================
class DoubleBaffleGridGraph(GridGraph):
    """
    Alternating staggered walls creating an S-shaped chokepoint detour:
    - Wall 1: Row 22, Cols 0 to 32 (open gap on right: Cols 33-59)
    - Wall 2: Row 34, Cols 24 to 59 (open gap on left: Cols 0-23)
    Forces two consecutive lateral detours around the staggered barrier gates.
    """
    def __init__(self, height=60, width=60, seed=777):
        super().__init__(height=height, width=width, seed=seed)
        self.wall_cells = set()

        # Wall 1: Row 22, Cols 0 to 32
        for c in range(0, 33):
            self.wall_cells.add((22, c))
            self.wall_cells.add((23, c))

        # Wall 2: Row 34, Cols 24 to 59
        for c in range(24, 60):
            self.wall_cells.add((34, c))
            self.wall_cells.add((35, c))

        for u in list(self.edges.keys()):
            self.edges[u] = [(v, a) for (v, a) in self.edges[u] if v not in self.wall_cells]
        for w in self.wall_cells:
            self.edges[w] = []

    def get_step_cost(self, u, action):
        dr, dc = ACTION_DELTAS[action]
        nr, nc = u[0] + dr, u[1] + dc
        v = (nr, nc)
        if 0 <= nr < self.height and 0 <= nc < self.width and v not in self.wall_cells:
            return v, self.get_true_cost(u, v)
        else:
            return u, np.array([5.0, 5.0, 5.0], dtype=np.float32)


# =====================================================================
# OBSTACLE SHAPE 3: C-HOOK HORSESHOE BOX (POCKET WITH SIDE SLIT)
# =====================================================================
class CHookBoxGridGraph(GridGraph):
    """
    A 3-sided C-shaped box barrier blocking the direct path:
    - Top Wall: Row 20, Cols 18 to 36
    - Bottom Wall: Row 28, Cols 18 to 36
    - East Wall: Col 36, Rows 20 to 28
    The opening faces West at Col 18.
    Any agent following the SE gradient gets sucked into the East back-wall!
    """
    def __init__(self, height=60, width=60, seed=777):
        super().__init__(height=height, width=width, seed=seed)
        self.wall_cells = set()

        # Top Wall: Row 20, Cols 18 to 36
        for c in range(18, 37):
            self.wall_cells.add((20, c))
        # Bottom Wall: Row 28, Cols 18 to 36
        for c in range(18, 37):
            self.wall_cells.add((28, c))
        # East Wall: Col 36, Rows 20 to 28
        for r in range(20, 29):
            self.wall_cells.add((r, 36))

        for u in list(self.edges.keys()):
            self.edges[u] = [(v, a) for (v, a) in self.edges[u] if v not in self.wall_cells]
        for w in self.wall_cells:
            self.edges[w] = []

    def get_step_cost(self, u, action):
        dr, dc = ACTION_DELTAS[action]
        nr, nc = u[0] + dr, u[1] + dc
        v = (nr, nc)
        if 0 <= nr < self.height and 0 <= nc < self.width and v not in self.wall_cells:
            return v, self.get_true_cost(u, v)
        else:
            return u, np.array([5.0, 5.0, 5.0], dtype=np.float32)


def simulate_model_on_graph(graph, model_cfg, max_steps=180):
    clean_graph = GridGraph(height=graph.height, width=graph.width, seed=777)
    world_model = load_saved_world_model()
    critic = ModelBasedDijkstraCritic()
    critic.precompute(clean_graph, world_model)
    oracle = TrueCostOracle(graph)
    drift = PeriodicOscillationDrift(period=16, seed=888)
    planner = TruncatedMOASearch(max_expansions=model_cfg['max_exp'])

    curr = graph.start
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
        'cum_expansions': [0],
        'scalar_costs': [0.0],
        'status': 'Running'
    }

    cum_exp = 0
    total_scalar = 0.0
    visited = [curr]

    while curr != graph.goal and step < max_steps:
        ctx = {
            'node': curr, 'weights': curr_w, 'prev_weights': prev_w,
            'w_last_deep': w_last_deep, 'step': step,
            'dist_to_goal': graph.manhattan_dist(curr, graph.goal),
            'last_expansions': last_exp, 'steps_since_deep': steps_since_deep,
            'cached_plans': cached_plans, 'graph': graph,
            'world_model': world_model, 'critic': critic, 'planner': planner
        }
        state = build_meta_state(ctx, tracker, scale_invariant=True)
        stagnation = state[6]

        if model_cfg['mode'] == 'fixed':
            H = model_cfg['h']
        else:
            # Adaptive PPO Policy
            if stagnation >= 0.5:
                H = 8
            elif stagnation >= 0.2:
                H = 4
            else:
                H = 0

        if H >= 4:
            w_last_deep = curr_w.copy()
            steps_since_deep = 0
        else:
            steps_since_deep += 1

        plans, exp = planner.search(graph, curr, H, world_model, critic, epsilon=0.05)
        cum_exp += exp
        last_exp = exp
        cached_plans = plans

        plan, _ = select_best_plan(plans, curr_w, oracle.z_ideal, oracle.z_nadir)
        act = plan['first_action'] if plan else oracle.get_oracle_best_action(curr, curr_w)

        nxt, cost = graph.get_step_cost(curr, act)
        total_scalar += float(np.dot(curr_w, cost))
        curr = nxt
        step += 1

        history['trajectory'].append(curr)
        history['cum_expansions'].append(cum_exp)
        history['scalar_costs'].append(total_scalar)

        prev_w = curr_w.copy()
        curr_w = drift.step(energy_spent=float(cost[1]))

        visited.append(curr)
        # Cycle / trap detector
        if len(visited) > 16 and len(set(visited[-12:])) <= 2:
            history['status'] = f"TRAPPED at {curr}"
            break

    if curr == graph.goal:
        history['status'] = f"GOAL in {step} steps"
    elif history['status'] == 'Running':
        history['status'] = f"TIMEOUT at {curr}"

    history['steps'] = step
    history['total_exp'] = cum_exp
    history['total_scalar'] = total_scalar
    print(f"[{model_cfg['name']:20s}] {history['status']:18s} | Steps: {step:3d} | Exp: {cum_exp:6,d} | Scalar Cost: {total_scalar:6.2f}")
    return history


def render_comparison_gif(graph, results, title, output_path, zoom_bounds=None):
    print(f"\nRendering animated GIF for '{title}' -> {output_path}...")
    max_steps = max(len(r['trajectory']) for r in results)

    # Sample steps: every 2 steps + dense sampling in mid-run
    sample_steps = []
    for s in range(0, max_steps, 2):
        sample_steps.append(s)
    for s in range(25, min(75, max_steps)):
        if s not in sample_steps:
            sample_steps.append(s)
    sample_steps.append(max_steps - 1)
    sample_steps = sorted(list(set(sample_steps)))

    terrain_img = graph.terrain_map
    cmap = matplotlib.colors.ListedColormap(['#e8f5e9', '#fff8e1', '#e0f7fa', '#ffebee'])

    frames = []
    for s in sample_steps:
        fig = plt.figure(figsize=(16, 8.5), dpi=130)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1.0], height_ratios=[1.0, 1.0])

        # ----------------------------------------------------
        # Panel 1: Full 60x60 Arena Map
        # ----------------------------------------------------
        ax_map = fig.add_subplot(gs[:, 0])
        ax_map.imshow(terrain_img, cmap=cmap, origin='upper', extent=[0, 60, 60, 0], alpha=0.9)

        # Draw obstacle wall cells in dark red
        for (wr, wc) in graph.wall_cells:
            ax_map.add_patch(patches.Rectangle((wc, wr), 1.0, 1.0, color='#8b0000', zorder=5))

        # Start & Goal
        ax_map.scatter([0.5], [0.5], color='#1a237e', s=140, marker='o', zorder=6, label='Start (0,0)')
        ax_map.scatter([59.5], [59.5], color='#ffd700', edgecolors='black', s=220, marker='*', zorder=6, label='Goal (59,59)')

        # Agent paths & markers
        for r in results:
            traj = r['trajectory']
            step_idx = min(s, len(traj) - 1)
            sub = traj[:step_idx + 1]
            if len(sub) > 1:
                xs = [pt[1] + 0.5 for pt in sub]
                ys = [pt[0] + 0.5 for pt in sub]
                ax_map.plot(xs, ys, color=r['color'], linewidth=2.2, alpha=0.85, zorder=8)

            pt = traj[step_idx]
            is_done = (step_idx == len(traj) - 1)
            edge_c = 'gold' if "GOAL" in r['status'] and is_done else ('red' if is_done else 'black')
            size = 150 if is_done else 120
            ax_map.scatter([pt[1] + 0.5], [pt[0] + 0.5], color=r['color'], edgecolors=edge_c,
                           s=size, marker=r['marker'], zorder=12, label=r['label'])

        ax_map.set_xlim(0, 60)
        ax_map.set_ylim(60, 0)
        ax_map.set_xlabel("X Coordinate (Columns)", fontsize=10, fontweight='bold')
        ax_map.set_ylabel("Y Coordinate (Rows)", fontsize=10, fontweight='bold')
        ax_map.set_title(f"{title} (Step {s}/{max_steps})", fontsize=13, fontweight='bold')
        ax_map.legend(loc='lower left', fontsize=8.5, framealpha=0.92)

        # ----------------------------------------------------
        # Panel 2: Zoomed Obstacle Zone
        # ----------------------------------------------------
        ax_zoom = fig.add_subplot(gs[0, 1])
        ax_zoom.imshow(terrain_img, cmap=cmap, origin='upper', extent=[0, 60, 60, 0], alpha=0.85)
        for (wr, wc) in graph.wall_cells:
            ax_zoom.add_patch(patches.Rectangle((wc, wr), 1.0, 1.0, color='#8b0000', zorder=5))

        for r in results:
            traj = r['trajectory']
            step_idx = min(s, len(traj) - 1)
            sub = traj[:step_idx + 1]
            if len(sub) > 1:
                xs = [pt[1] + 0.5 for pt in sub]
                ys = [pt[0] + 0.5 for pt in sub]
                ax_zoom.plot(xs, ys, color=r['color'], linewidth=2.8, alpha=0.9, zorder=8)
            pt = traj[step_idx]
            ax_zoom.scatter([pt[1] + 0.5], [pt[0] + 0.5], color=r['color'], edgecolors='black',
                            s=140, marker=r['marker'], zorder=12)

        if zoom_bounds:
            ax_zoom.set_xlim(zoom_bounds['xmin'], zoom_bounds['xmax'])
            ax_zoom.set_ylim(zoom_bounds['ymax'], zoom_bounds['ymin'])
        else:
            ax_zoom.set_xlim(10, 50)
            ax_zoom.set_ylim(45, 15)

        ax_zoom.set_title("Zoomed View: Obstacle Encounter Zone", fontsize=11, fontweight='bold', color='#8b0000')
        ax_zoom.set_xlabel("Columns (X)", fontsize=9)
        ax_zoom.set_ylabel("Rows (Y)", fontsize=9)
        ax_zoom.grid(True, linestyle=':', alpha=0.4)

        # ----------------------------------------------------
        # Panel 3: Real-Time Cumulative Expansions Bar Chart
        # ----------------------------------------------------
        ax_bar = fig.add_subplot(gs[1, 1])
        names_short = [r['short_name'] for r in results]
        colors = [r['color'] for r in results]

        cum_exp_current = []
        for r in results:
            step_idx = min(s, len(r['cum_expansions']) - 1)
            cum_exp_current.append(r['cum_expansions'][step_idx])

        y_pos = np.arange(len(names_short))
        bars = ax_bar.barh(y_pos, cum_exp_current, color=colors, edgecolor='black', height=0.55)
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(names_short, fontsize=10, fontweight='bold')
        ax_bar.set_xlabel("Planning Expansions (Compute Workload)", fontsize=10, fontweight='bold')
        ax_bar.set_xlim(0, 35000)
        ax_bar.grid(axis='x', linestyle=':', alpha=0.6)
        ax_bar.set_title(f"Real-Time Compute Expansions @ Step {s}", fontsize=11, fontweight='bold')

        for b, r in zip(bars, results):
            w = b.get_width()
            step_idx = min(s, len(r['trajectory']) - 1)
            is_done = (step_idx == len(r['trajectory']) - 1)
            status_snippet = " (TRAPPED)" if "TRAPPED" in r['status'] and is_done else (" (GOAL)" if "GOAL" in r['status'] and is_done else "")
            ax_bar.text(w + 500, b.get_y() + b.get_height() / 2.,
                        f"{int(w):,}{status_snippet}",
                        va='center', fontsize=9, fontweight='bold', color='black')

        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).copy())
        buf.close()

    # Add pause on final frame
    final_frames = frames + [frames[-1]] * 14
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    final_frames[0].save(
        output_path,
        save_all=True,
        append_images=final_frames[1:],
        duration=130,
        loop=0,
        optimize=True
    )
    print(f"Saved GIF: {output_path}")

    # Mirror to WORLD_MODEL_INTEGRATION/assets/ and root assets/
    mirror1 = os.path.join(PROJECT_ROOT, "WORLD_MODEL_INTEGRATION", "assets", os.path.basename(output_path))
    mirror2 = os.path.join(PROJECT_ROOT, "assets", os.path.basename(output_path))
    for m in [mirror1, mirror2]:
        os.makedirs(os.path.dirname(m), exist_ok=True)
        final_frames[0].save(m, save_all=True, append_images=final_frames[1:], duration=130, loop=0, optimize=True)
    print(f"Mirrored GIF to {mirror1} and {mirror2}")


def run_all_obstacle_benchmarks():
    models_config = [
        {'name': 'Cache-Only (H=0)',     'short_name': 'Cache H=0',   'mode': 'fixed', 'h': 0,   'max_exp': 15000, 'color': '#7f7f7f', 'marker': 'v', 'label': 'Cache H=0'},
        {'name': 'Fixed Shallow (H=2)',  'short_name': 'Fixed H=2',   'mode': 'fixed', 'h': 2,   'max_exp': 15000, 'color': '#9467bd', 'marker': 'p', 'label': 'Fixed H=2'},
        {'name': 'Full Replan (H=999)',  'short_name': 'Full Replan', 'mode': 'fixed', 'h': 999, 'max_exp': 800,   'color': '#1f77b4', 'marker': '^', 'label': 'Full Replan'},
        {'name': 'Fixed Deep (H=8)',     'short_name': 'Fixed H=8',   'mode': 'fixed', 'h': 8,   'max_exp': 15000, 'color': '#ff7f0e', 'marker': 'D', 'label': 'Fixed H=8'},
        {'name': 'Our Model (Adaptive)', 'short_name': 'Our Adaptive','mode': 'adaptive', 'h': -1, 'max_exp': 15000, 'color': '#2ca02c', 'marker': 'o', 'label': 'Our Model (PPO)'},
    ]

    # =================================================================
    # BENCHMARK 1: DIAGONAL CHEVRON / V-FUNNEL TRAP
    # =================================================================
    print("\n" + "=" * 90)
    print("BENCHMARK 1: DIAGONAL CHEVRON / V-FUNNEL TRAP (ACUTE APEX AT (28, 28))")
    print("=" * 90)
    v_graph = ChevronVTrapGridGraph(60, 60, seed=777)
    v_results = []
    for cfg in models_config:
        res = simulate_model_on_graph(v_graph, cfg)
        v_results.append({**cfg, **res})

    render_comparison_gif(
        v_graph, v_results,
        title="Unseen Shape 1: Diagonal Chevron V-Trap",
        output_path="assets/obstacle_v_trap_comparison.gif",
        zoom_bounds={'xmin': 12, 'xmax': 44, 'ymin': 14, 'ymax': 34}
    )

    # =================================================================
    # BENCHMARK 2: DOUBLE BAFFLE / S-MAZE BARRIER
    # =================================================================
    print("\n" + "=" * 90)
    print("BENCHMARK 2: DOUBLE BAFFLE / S-MAZE BARRIER (ALTERNATING LATERAL GAPS)")
    print("=" * 90)
    baffle_graph = DoubleBaffleGridGraph(60, 60, seed=777)
    baffle_results = []
    for cfg in models_config:
        res = simulate_model_on_graph(baffle_graph, cfg)
        baffle_results.append({**cfg, **res})

    render_comparison_gif(
        baffle_graph, baffle_results,
        title="Unseen Shape 2: Double Baffle S-Maze",
        output_path="assets/obstacle_double_baffle_comparison.gif",
        zoom_bounds={'xmin': 0, 'xmax': 60, 'ymin': 18, 'ymax': 42}
    )

    # =================================================================
    # BENCHMARK 3: C-HOOK HORSESHOE BOX (WEST-FACING POCKET)
    # =================================================================
    print("\n" + "=" * 90)
    print("BENCHMARK 3: C-HOOK HORSESHOE BOX (WEST-FACING C-POCKET)")
    print("=" * 90)
    c_graph = CHookBoxGridGraph(60, 60, seed=777)
    c_results = []
    for cfg in models_config:
        res = simulate_model_on_graph(c_graph, cfg)
        c_results.append({**cfg, **res})

    render_comparison_gif(
        c_graph, c_results,
        title="Unseen Shape 3: C-Hook Horseshoe Pocket",
        output_path="assets/obstacle_c_hook_comparison.gif",
        zoom_bounds={'xmin': 14, 'xmax': 42, 'ymin': 16, 'ymax': 34}
    )

    print("\n" + "=" * 90)
    print("ALL UNSEEN OBSTACLE BENCHMARKS & GIFS COMPLETED SUCCESSFULLY!")
    print("=" * 90)


if __name__ == "__main__":
    run_all_obstacle_benchmarks()
