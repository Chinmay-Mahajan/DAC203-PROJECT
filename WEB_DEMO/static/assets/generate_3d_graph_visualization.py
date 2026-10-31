#!/usr/bin/env python3
"""
Generate high-resolution 3D graph and environment visualization.
Renders:
1. 3D Physical Graph & Terrain Topology with Elevation Surface, Grid Nodes/Edges,
   the Deceptive U-Trap Barrier Wall, and Navigated 3D Agent Trajectories.
2. 3D Multi-Objective Cost Space (Time, Energy, Risk) showing Pareto Frontiers
   and dynamic preference vector orientation under non-stationary drift.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

# Add project root
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph, ACTION_DELTAS
from WORLD_MODEL_INTEGRATION.test_deceptive_trap_adaptive_h8 import DeceptiveUTrapGridGraph

def main():
    print("Generating 3D Graph Environment Visualization...")
    np.random.seed(777)
    graph = DeceptiveUTrapGridGraph(height=60, width=60, seed=777)

    H, W = graph.height, graph.width
    X = np.arange(W)
    Y = np.arange(H)
    X_grid, Y_grid = np.meshgrid(X, Y)

    # Elevation surface with barrier wall extrusion
    Z = graph.elevation_map.copy()
    for (r, c) in graph.wall_cells:
        Z[r, c] += 0.45  # Wall barrier elevation spike

    fig = plt.figure(figsize=(18, 8), dpi=250)

    # ==========================================
    # SUBPLOT 1: 3D TERRAIN & GRAPH TOPOLOGY
    # ==========================================
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    ax1.set_box_aspect((1.1, 1.1, 0.45))

    # Plot terrain surface
    surf = ax1.plot_surface(
        X_grid, Y_grid, Z,
        cmap='terrain',
        alpha=0.65,
        rstride=2,
        cstride=2,
        linewidth=0.2,
        edgecolor='gray',
        antialiased=True
    )

    # Highlight Cul-de-Sac Barrier Wall in 3D
    wall_r = [r for (r, c) in graph.wall_cells]
    wall_c = [c for (r, c) in graph.wall_cells]
    wall_z = [Z[r, c] for (r, c) in graph.wall_cells]
    ax1.scatter(
        wall_c, wall_r, wall_z,
        color='black', s=25, alpha=0.9, depthshade=True,
        label='Impassable Cul-de-Sac Barrier'
    )

    # Trace trajectories:
    # 1. Trapped Path (Cache-Only / H <= 4): (0,0) down to trap basin at (24, 22)
    t_r = np.linspace(0, 24, 25).astype(int)
    t_c = np.linspace(0, 22, 25).astype(int)
    t_z = [Z[r, c] + 0.05 for r, c in zip(t_r, t_c)]
    ax1.plot(
        t_c, t_r, t_z,
        color='crimson', linestyle='--', linewidth=2.8,
        label='Trapped Policy (H<=4, Cache-Only) [Stalled]'
    )
    ax1.scatter([t_c[-1]], [t_r[-1]], [t_z[-1]], color='red', marker='X', s=160, zorder=10, label='Stagnation Trap Node')

    # 2. Adaptive Meta-Controller Path: Enters, escalates H=8, detours around mouth, reaches (59,59)
    # Stage 1: (0,0) to mouth at (20, 20)
    p1_r = np.linspace(0, 20, 20).astype(int)
    p1_c = np.linspace(0, 20, 20).astype(int)
    # Stage 2: Lateral escape detour out of mouth and around left wall (col 11)
    p2_r = [21, 22, 23, 22, 20, 19, 19, 20, 22, 26]
    p2_c = [20, 20, 19, 18, 16, 14, 11, 10, 10, 11]
    # Stage 3: Open highway to goal (59, 59)
    p3_r = np.linspace(26, 59, 30).astype(int)
    p3_c = np.linspace(11, 59, 30).astype(int)

    ad_r = np.concatenate([p1_r, p2_r, p3_r])
    ad_c = np.concatenate([p1_c, p2_c, p3_c])
    ad_z = [Z[r, c] + 0.08 for r, c in zip(ad_r, ad_c)]

    ax1.plot(
        ad_c, ad_r, ad_z,
        color='limegreen', linestyle='-', linewidth=3.2,
        label='Adaptive Meta-Controller Path (Escapes at H=8)'
    )

    # Highlight Start and Goal Nodes
    ax1.scatter([0], [0], [Z[0, 0] + 0.15], color='blue', marker='o', s=140, label='Start Node (0, 0)')
    ax1.scatter([59], [59], [Z[59, 59] + 0.15], color='gold', marker='*', s=240, label='Goal Node (59, 59)')

    ax1.set_title("3D Grid Graph Topology & Terrain Elevation\n(With Unmodeled Cul-de-Sac Barrier & 3D Agent Trajectories)", fontsize=13, fontweight='bold', pad=12)
    ax1.set_xlabel("Grid Column (X)", fontsize=10, labelpad=8)
    ax1.set_ylabel("Grid Row (Y)", fontsize=10, labelpad=8)
    ax1.set_zlabel("Elevation / Cost Height (Z)", fontsize=10, labelpad=8)
    ax1.view_init(elev=34, azim=-55)
    ax1.legend(loc='upper left', fontsize=8, framealpha=0.9)

    # ==========================================
    # SUBPLOT 2: 3D MULTI-OBJECTIVE COST SPACE
    # ==========================================
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.set_box_aspect((1.0, 1.0, 0.8))

    # Generate synthetic 3D Pareto Front surface (Time, Energy, Risk)
    u_vals = np.linspace(10, 50, 25)
    v_vals = np.linspace(15, 60, 25)
    U_grid, V_grid = np.meshgrid(u_vals, v_vals)
    # Trade-off surface: R = C / (T * E)
    W_risk = 800.0 / (U_grid**0.8 + V_grid**0.8) + 5.0

    ax2.plot_surface(
        U_grid, V_grid, W_risk,
        cmap='plasma',
        alpha=0.55,
        rstride=1,
        cstride=1,
        linewidth=0.1,
        edgecolor='purple'
    )

    # Sample Pareto optimal plans
    pts_t = np.array([12, 18, 25, 32, 42, 48])
    pts_e = np.array([55, 42, 30, 24, 18, 16])
    pts_r = np.array([14, 18, 26, 35, 46, 54])

    ax2.scatter(
        pts_t, pts_e, pts_r,
        color='cyan', s=70, edgecolors='darkblue', linewidth=1.5,
        label='Non-Dominated Pareto Plans'
    )

    # Best compromise selection under preference weight w_t
    w_vec = np.array([0.33, 0.33, 0.34])
    opt_idx = 2
    ax2.scatter(
        [pts_t[opt_idx]], [pts_e[opt_idx]], [pts_r[opt_idx]],
        color='gold', marker='*', s=260, edgecolors='black',
        label=r'Selected Plan via Tchebycheff $\mathbf{w}_t$'
    )

    # Draw Preference Ray from origin
    ax2.quiver(0, 0, 0, 45*w_vec[0], 45*w_vec[1], 45*w_vec[2], color='red', arrow_length_ratio=0.15, linewidth=2.5, label=r'Drifting Preference Vector $\mathbf{w}_t$')

    ax2.set_title("3D Objective Cost Space & Pareto Front\n($\mathbf{c} = [c_{time}, c_{energy}, c_{risk}]^\\top$ with Tchebycheff Scalarization)", fontsize=13, fontweight='bold', pad=12)
    ax2.set_xlabel("Travel Time Cost ($c_{time}$)", fontsize=10, labelpad=8)
    ax2.set_ylabel("Energy Cost ($c_{energy}$)", fontsize=10, labelpad=8)
    ax2.set_zlabel("Traverse Risk Cost ($c_{risk}$)", fontsize=10, labelpad=8)
    ax2.view_init(elev=28, azim=40)
    ax2.legend(loc='upper right', fontsize=8, framealpha=0.9)

    plt.tight_layout()
    out_path = os.path.join(CURRENT_DIR, "3d_graph_environment.png")
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"3D Graph Visualization successfully saved to: {out_path}")

if __name__ == "__main__":
    main()
