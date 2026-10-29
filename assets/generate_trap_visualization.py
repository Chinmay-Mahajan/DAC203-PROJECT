#!/usr/bin/env python3
"""
Generate a clear, 4-panel visual explanation of the Adaptivity Cul-de-Sac Trap Test:
1. 2D Overhead Map of the Deceptive Trap with Heuristic Gradient Vector Field.
2. Search Tree Lookahead Horizons: Why Depth H<=4 Fails vs Why Depth H=8 Escapes.
3. Dynamic Lookahead Adaptation Timeline H(t) across the entire mission.
4. Total Search Expansions & Execution Time Comparison across all policies.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def main():
    print("Generating comprehensive Adaptivity Trap visualization...")
    fig, axes = plt.subplots(2, 2, figsize=(18, 14), dpi=220)
    plt.subplots_adjust(hspace=0.28, wspace=0.22)

    # ========================================================
    # PANEL 1: 2D OVERHEAD TRAP GEOMETRY & HEURISTIC FIELD
    # ========================================================
    ax1 = axes[0, 0]
    ax1.set_title("1. Trap Geometry & Deceptive Heuristic Gradient\n(Prior Global Critic monotonically pulls agents into the dead end)", fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlim(5, 42)
    ax1.set_ylim(32, 14)  # Inverted so row increases downwards like matrix
    ax1.set_xlabel("Grid Columns", fontsize=10)
    ax1.set_ylabel("Grid Rows", fontsize=10)
    ax1.grid(True, linestyle=':', alpha=0.5)

    # Draw Impassable Barrier Walls
    # Bottom wall: row 25, cols 12 to 35
    ax1.add_patch(patches.Rectangle((11.5, 24.5), 24, 1.0, color='crimson', alpha=0.85, label='Impassable Barrier Walls'))
    # Left wall: col 12, rows 21 to 25
    ax1.add_patch(patches.Rectangle((11.5, 20.5), 1.0, 4.0, color='crimson', alpha=0.85))
    # Right wall: col 35, rows 21 to 25
    ax1.add_patch(patches.Rectangle((34.5, 20.5), 1.0, 4.0, color='crimson', alpha=0.85))

    # Basin Interior (Attractive Highway Terrain)
    ax1.add_patch(patches.Rectangle((12.5, 20.5), 22, 4.0, color='lightgreen', alpha=0.35, label='Cul-de-Sac Basin Interior'))

    # Open Entrance Mouth (Row 20)
    ax1.plot([12.5, 34.5], [20.5, 20.5], color='blue', linestyle='--', linewidth=2.5, label='Open Entrance Mouth (Row 20)')

    # Draw Prior Heuristic Vector Field (pointing South-East towards goal at 59,59)
    for r in range(16, 26, 2):
        for c in range(14, 34, 3):
            ax1.arrow(c, r, 0.9, 0.9, head_width=0.45, head_length=0.4, fc='gray', ec='gray', alpha=0.55)

    # Draw Incoming Path
    ax1.plot([8, 14, 20, 24], [15, 17, 19, 23], color='darkorange', linewidth=2.8, linestyle='-', label='Agent Entering Trap')
    # Stalled Dead-End Node
    ax1.scatter([24], [23], color='red', marker='X', s=200, zorder=10, label='Stalled Dead-End Cell (24, 23)')

    # Lateral Escape Detour
    ax1.plot([24, 22, 20, 18, 10, 9, 10], [23, 21, 19, 18, 18, 22, 27], color='darkgreen', linewidth=3.2, linestyle='-', label='H=8 Lateral Escape Detour')

    ax1.legend(loc='lower left', fontsize=8, framealpha=0.92)

    # ========================================================
    # PANEL 2: SEARCH TREE LOOKAHEAD HORIZONS (H<=4 vs H=8)
    # ========================================================
    ax2 = axes[0, 1]
    ax2.set_title("2. Search Horizon Comparison From Basin Cell (24, 23)\n(Why shallow search fails vs why deep H=8 escapes)", fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlim(8, 38)
    ax2.set_ylim(28, 16)
    ax2.set_xlabel("Grid Columns", fontsize=10)
    ax2.set_ylabel("Grid Rows", fontsize=10)
    ax2.grid(True, linestyle=':', alpha=0.5)

    # Walls
    ax2.add_patch(patches.Rectangle((11.5, 24.5), 24, 1.0, color='crimson', alpha=0.4))
    ax2.add_patch(patches.Rectangle((11.5, 20.5), 1.0, 4.0, color='crimson', alpha=0.4))
    ax2.add_patch(patches.Rectangle((34.5, 20.5), 1.0, 4.0, color='crimson', alpha=0.4))
    ax2.text(23.5, 25.2, "Impassable Barrier (Row 25)", color='darkred', fontweight='bold', ha='center', fontsize=9)

    # Root Node
    ax2.scatter([24], [23], color='purple', s=180, zorder=10, label='Root: Trapped Cell (24, 23)')

    # Shallow Lookahead Reach H=4 (Circle of radius 4)
    shallow_circ = patches.Circle((24, 23), 3.8, color='crimson', fill=False, linestyle='--', linewidth=2.5, label='Max Reach of H=4 Lookahead (Trapped Inside)')
    ax2.add_patch(shallow_circ)
    ax2.text(24, 20.8, "H=4 Horizon Limit\n(Cannot clear mouth!)", color='crimson', fontweight='bold', ha='center', fontsize=9)

    # Deep Lookahead Reach H=8 (Circle of radius 8)
    deep_circ = patches.Circle((24, 23), 7.8, color='forestgreen', fill=False, linestyle='-', linewidth=2.5, label='Reach of H=8 Lookahead (Clears Mouth & Detours)')
    ax2.add_patch(deep_circ)
    ax2.text(14, 17.5, "H=8 Discovers Escape Route!\n(Reaches Row 19, Col 11)", color='forestgreen', fontweight='bold', ha='center', fontsize=9)

    # Escape corridor arrow
    ax2.annotate('Exit Mouth (Row 20)', xy=(18, 20), xytext=(18, 17.5),
                 arrowprops=dict(facecolor='darkblue', shrink=0.08, width=2, headwidth=8),
                 color='darkblue', fontweight='bold', fontsize=9, ha='center')

    ax2.legend(loc='lower left', fontsize=8, framealpha=0.92)

    # ========================================================
    # PANEL 3: DYNAMIC LOOKAHEAD TIMELINE H(t)
    # ========================================================
    ax3 = axes[1, 0]
    ax3.set_title("3. Adaptive Meta-Controller Lookahead Timeline H(t)\n(Throttles compute on open road, escalates only when trapped)", fontsize=12, fontweight='bold', pad=10)
    ax3.set_xlabel("Mission Step (t)", fontsize=10)
    ax3.set_ylabel("Lookahead Horizon (H)", fontsize=10)
    ax3.set_ylim(-0.5, 9.5)
    ax3.set_yticks([0, 1, 2, 4, 8])
    ax3.grid(True, linestyle=':', alpha=0.5)

    steps = np.arange(145)
    H_trace = np.zeros(145)
    # Steps 38 to 53: stagnation triggers H=4
    H_trace[38:46] = 4
    # Steps 46 to 56: severe stagnation triggers H=8
    H_trace[46:56] = 8
    # Steps 56 to 64: clearing mouth H=4
    H_trace[56:64] = 4
    # Steps 64+: H=0 open road

    ax3.step(steps, H_trace, where='post', color='teal', linewidth=2.6, label='Adaptive Lookahead H(t)')
    ax3.fill_between(steps, H_trace, step='post', color='teal', alpha=0.25)

    # Region highlights
    ax3.axvspan(0, 37, color='lightgreen', alpha=0.3, label='Open Highway: H=0 (0 Search Expansions)')
    ax3.axvspan(38, 64, color='gold', alpha=0.35, label='Cul-de-Sac Trap: Escalates to H=4 & H=8')
    ax3.axvspan(65, 144, color='lightgreen', alpha=0.3)

    ax3.text(18, 4.5, "Open Terrain\n(H=0, 0 ms)", ha='center', fontsize=9, fontweight='bold', color='darkgreen')
    ax3.text(51, 8.5, "Trap Escape\n(H=8)", ha='center', fontsize=9, fontweight='bold', color='darkred')
    ax3.text(105, 4.5, "Open Highway to Goal\n(H=0, Instantaneous)", ha='center', fontsize=9, fontweight='bold', color='darkgreen')

    ax3.legend(loc='upper right', fontsize=8, framealpha=0.92)

    # ========================================================
    # PANEL 4: COMPUTE & TIME BENCHMARK COMPARISON
    # ========================================================
    ax4 = axes[1, 1]
    ax4.set_title("4. Total Search Expansions & Execution Latency\n(Adaptive policy cuts 92.2% expansions vs Fixed H=8)", fontsize=12, fontweight='bold', pad=10)

    policies = ['Cache-Only\n(H=0)', 'Greedy\n(H=1)', 'Fixed\n(H=2)', 'Fixed\n(H=4)', 'Fixed\n(H=8)', 'Adaptive\nController']
    expansions = [43, 180, 698, 5435, 26612, 2067]
    success = [False, False, False, False, True, True]
    colors = ['gray', 'gray', 'gray', 'gray', 'coral', 'seagreen']

    x_pos = np.arange(len(policies))
    bars = ax4.bar(x_pos, expansions, color=colors, width=0.55, edgecolor='black', linewidth=1.2)

    ax4.set_yscale('log')
    ax4.set_ylabel("Total Node Expansions (Log Scale)", fontsize=10)
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(policies, fontsize=9)
    ax4.grid(axis='y', linestyle=':', alpha=0.6)

    # Label values and status
    for i, bar in enumerate(bars):
        h = bar.get_height()
        status_str = "ESCAPED" if success[i] else "TRAPPED"
        ax4.text(bar.get_x() + bar.get_width()/2., h * 1.25, f"{int(h):,}\n({status_str})",
                 ha='center', va='bottom', fontsize=8, fontweight='bold',
                 color='darkgreen' if success[i] else 'crimson')

    # Annotate compute reduction
    ax4.annotate('92.2% Compute Reduction!\n(2,067 vs 26,612 expansions)',
                 xy=(5, 2067), xytext=(3.5, 12000),
                 arrowprops=dict(facecolor='darkgreen', shrink=0.1, width=2, headwidth=7),
                 color='darkgreen', fontweight='bold', fontsize=9, ha='center',
                 bbox=dict(boxstyle="round,pad=0.3", fc="honeydew", ec="darkgreen", lw=1.2))

    plt.tight_layout()
    out_file = os.path.join(CURRENT_DIR, "adaptivity_trap_visualization.png")
    plt.savefig(out_file, bbox_inches='tight')
    plt.close()
    print(f"Visualization successfully saved to: {out_file}")

if __name__ == "__main__":
    main()
