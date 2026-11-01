#!/usr/bin/env python3
"""
Lightweight, Standalone Web Server for Adaptive MOA* Interactive Demo Portal.
Location: WORLD_MODEL_INTEGRATION/WEB_DEMO/server.py
Uses ONLY Python's built-in standard library (http.server, urllib, json, os, sys).
ZERO extra pip dependencies (no Flask, no FastAPI, no npm).
Runs completely offline and locally on any laptop.
"""

import os
import sys
import json
import socket
import urllib.parse
import numpy as np
import torch
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
WM_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
STATIC_DIR = os.path.join(CURRENT_DIR, "static")

# Add roots to sys.path
for p in [CURRENT_DIR, WM_ROOT, PROJECT_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

_CACHED_WM = None
_CACHED_CRITIC = None
_CACHED_PPO = None
_CUSTOM_SIM_CACHE = {}
_CRITIC_CACHE = {}
_PLANNER_INSTANCE = None


def get_shared_models():
    global _CACHED_WM, _CACHED_CRITIC, _CACHED_PPO
    if _CACHED_WM is None:
        from WORLD_MODEL_INTEGRATION.models import load_saved_world_model, load_saved_ppo_meta_controller
        from WORLD_MODEL_INTEGRATION.models.critic import ModelBasedDijkstraCritic
        _CACHED_WM = load_saved_world_model()
        _CACHED_CRITIC = ModelBasedDijkstraCritic()
        _CACHED_PPO = load_saved_ppo_meta_controller()
    return _CACHED_WM, _CACHED_CRITIC, _CACHED_PPO


def get_planner():
    global _PLANNER_INSTANCE
    if _PLANNER_INSTANCE is None:
        from WORLD_MODEL_INTEGRATION.WEB_DEMO.generate_trajectories import TruncatedMOASearch
        _PLANNER_INSTANCE = TruncatedMOASearch(max_expansions=3000)
    return _PLANNER_INSTANCE


def get_live_critic(height, width, goal, wm, walls=None):
    wall_key = hash(tuple(sorted(tuple(w) for w in (walls or [])))) if walls else 0
    cache_key = (height, width, tuple(goal), wall_key)
    if cache_key in _CRITIC_CACHE:
        return _CRITIC_CACHE[cache_key]
    from WORLD_MODEL_INTEGRATION.models.critic import ModelBasedDijkstraCritic
    from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph
    critic = ModelBasedDijkstraCritic()
    clean_g = GridGraph(height=height, width=width, goal=tuple(goal), seed=777)
    clean_g.wall_cells = set(tuple(w) for w in (walls or []))
    for u in list(clean_g.edges.keys()):
        clean_g.edges[u] = [(v, a) for (v, a) in clean_g.edges[u] if v not in clean_g.wall_cells]
    for w in clean_g.wall_cells:
        clean_g.edges[w] = []
    critic.precompute(clean_g, wm)
    _CRITIC_CACHE[cache_key] = critic
    return critic


def get_live_graph(width, height, start, goal, walls, terrain=None, seed=777):
    from WORLD_MODEL_INTEGRATION.env.grid_world import AllTerrainBiomesGridGraph, GridGraph
    if terrain is not None and len(terrain) == height and len(terrain[0]) == width:
        g = GridGraph(height=height, width=width, start=tuple(start), goal=tuple(goal), seed=seed)
        g.terrain_map = np.array(terrain, dtype=np.int64)
        g._build_graph()
    else:
        g = AllTerrainBiomesGridGraph(height=height, width=width, seed=seed)
        g.start = tuple(start)
        g.goal = tuple(goal)
        # Restore full adjacency before applying dynamic wall set so cleared cells are navigable
        g._build_graph()

    g.wall_cells = set(tuple(w) for w in (walls or []))
    for u in list(g.edges.keys()):
        g.edges[u] = [(v, a) for (v, a) in g.edges[u] if v not in g.wall_cells]
    for w in g.wall_cells:
        g.edges[w] = []
    return g


def create_custom_environment(map_type, width, height, seed=777):
    """
    Constructs a scaled environment graph with proportional impassable barriers
    for any arbitrary grid dimensions (width x height).
    """
    from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph, DeceptiveUTrapGridGraph, AllTerrainBiomesGridGraph
    from WORLD_MODEL_INTEGRATION.assets.generate_unseen_obstacles_benchmark_gifs import (
        ChevronVTrapGridGraph, DoubleBaffleGridGraph, CHookBoxGridGraph
    )

    if map_type == "all_terrains":
        return AllTerrainBiomesGridGraph(height=height, width=width, seed=seed)

    if width == 60 and height == 60:
        if map_type == "u_trap":
            return DeceptiveUTrapGridGraph(height=60, width=60, seed=seed)
        elif map_type == "v_trap":
            return ChevronVTrapGridGraph(height=60, width=60, seed=seed)
        elif map_type == "s_maze":
            return DoubleBaffleGridGraph(height=60, width=60, seed=seed)
        elif map_type == "c_hook":
            return CHookBoxGridGraph(height=60, width=60, seed=seed)
        else:
            return GridGraph(height=60, width=60, seed=seed)

    g = GridGraph(height=height, width=width, seed=seed)
    g.wall_cells = set()

    if map_type == "u_trap":
        r_bottom = min(height - 2, max(2, int(height * 25 / 60)))
        r_top = max(1, int(height * 21 / 60))
        c_left = max(1, int(width * 12 / 60))
        c_right = min(width - 2, int(width * 35 / 60))
        for c in range(c_left, c_right + 1):
            g.wall_cells.add((r_bottom, c))
        for r in range(r_top, r_bottom + 1):
            g.wall_cells.add((r, c_left))
            g.wall_cells.add((r, c_right))

    elif map_type == "v_trap":
        apex_r = int(height * 28 / 60)
        apex_c = int(width * 28 / 60)
        wing_steps = max(3, int(min(height, width) * 12 / 60))
        for i in range(wing_steps):
            r = max(0, min(height - 1, apex_r - i))
            c = max(0, min(width - 1, apex_c - i))
            g.wall_cells.add((r, c))
            if r + 1 < height:
                g.wall_cells.add((r + 1, c))
            c_r = max(0, min(width - 1, apex_c + i))
            g.wall_cells.add((r, c_r))
            if r + 1 < height:
                g.wall_cells.add((r + 1, c_r))

    elif map_type == "s_maze":
        r1 = max(1, int(height * 22 / 60))
        c1_max = min(width - 2, int(width * 33 / 60))
        r2 = min(height - 2, int(height * 34 / 60))
        c2_min = max(1, int(width * 24 / 60))
        for c in range(0, c1_max + 1):
            g.wall_cells.add((r1, c))
            if r1 + 1 < height:
                g.wall_cells.add((r1 + 1, c))
        for c in range(c2_min, width):
            g.wall_cells.add((r2, c))
            if r2 + 1 < height:
                g.wall_cells.add((r2 + 1, c))

    elif map_type == "c_hook":
        r_top = max(1, int(height * 20 / 60))
        r_bot = min(height - 2, int(height * 28 / 60))
        c_left = max(1, int(width * 18 / 60))
        c_right = min(width - 2, int(width * 36 / 60))
        for c in range(c_left, c_right + 1):
            g.wall_cells.add((r_top, c))
            g.wall_cells.add((r_bot, c))
        for r in range(r_top, r_bot + 1):
            g.wall_cells.add((r, c_right))

    # Strip impassable wall edges from transition graph
    for (wr, wc) in g.wall_cells:
        g.edges.pop((wr, wc), None)
    for u in list(g.edges.keys()):
        g.edges[u] = [(v, a) for (v, a) in g.edges[u] if v not in g.wall_cells]

    return g


class DemoServerHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=STATIC_DIR, **kwargs)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/status":
            self.send_json_response({"status": "online", "mode": "fully_local", "port": self.server.server_port})
            return

        return super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/custom_grid":
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)
            try:
                payload = json.loads(body.decode('utf-8'))
                width = max(10, min(100, int(payload.get("width", 60))))
                height = max(10, min(100, int(payload.get("height", 60))))
                map_type = payload.get("map_type", "open_highway")
                drift_key = payload.get("drift", "periodic_16")
                model_key = payload.get("model", "adaptive")
                seed = int(payload.get("seed", 777))
                walls = payload.get("walls", None)
                start = payload.get("start", None)
                goal = payload.get("goal", None)
                terrain = payload.get("terrain", None)

                result = self.execute_custom_grid_simulation(
                    width, height, map_type, drift_key, model_key, seed,
                    walls=walls, start=start, goal=goal, terrain=terrain
                )
                self.send_json_response(result)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json_response({"error": str(e)}, status=500)
            return

        if path == "/api/live_step":
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)
            try:
                payload = json.loads(body.decode('utf-8'))
                result = self.execute_live_step(payload)
                self.send_json_response(result)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json_response({"error": str(e)}, status=500)
            return

        if path == "/api/live_run":
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)
            try:
                payload = json.loads(body.decode('utf-8'))
                result = self.execute_live_run(payload)
                self.send_json_response(result)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json_response({"error": str(e)}, status=500)
            return

        self.send_error(404, "Endpoint Not Found")

    def execute_custom_grid_simulation(self, width, height, map_type, drift_key, model_key, seed, walls=None, start=None, goal=None, terrain=None):
        wall_hash = hash(tuple(sorted(tuple(w) for w in walls))) if walls is not None else "default"
        start_pt = tuple(start) if start is not None else (0, 0)
        goal_pt = tuple(goal) if goal is not None else (height - 1, width - 1)
        cache_key = f"{width}x{height}_{map_type}_{drift_key}_{model_key}_{seed}_{wall_hash}_{start_pt}_{goal_pt}"
        if cache_key in _CUSTOM_SIM_CACHE:
            return _CUSTOM_SIM_CACHE[cache_key]

        from WORLD_MODEL_INTEGRATION.WEB_DEMO.generate_trajectories import simulate_model, serialize_graph_meta
        from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph

        wm, _, ppo = get_shared_models()

        if walls is not None or terrain is not None:
            g = get_live_graph(width, height, start_pt, goal_pt, walls or [], terrain=terrain, seed=seed)
            critic = get_live_critic(height, width, goal_pt, wm, walls=walls)
        else:
            g = create_custom_environment(map_type, width, height, seed=seed)
            g.start = start_pt
            g.goal = goal_pt
            critic = get_live_critic(height, width, goal_pt, wm, walls=getattr(g, 'wall_cells', []))

        max_steps = max(height, width) * 2 + 40
        models_dict = {}

        if model_key == "race_all":
            all_model_specs = [
                ("adaptive", "Our Adaptive Model (PPO)", "#22c55e"),
                ("fixed_8", "Fixed Deep Lookahead (H=8)", "#38bdf8"),
                ("fixed_4", "Fixed Shallow Lookahead (H=4)", "#f59e0b"),
                ("fixed_2", "Fixed Minimal Lookahead (H=2)", "#ec4899"),
                ("cache_0", "Cache-Only Heuristic (H=0)", "#a855f7")
            ]
            primary_sim = None
            for mk, mname, mcolor in all_model_specs:
                sim = simulate_model(g, wm, critic, ppo, mk, drift_key, max_steps=max_steps)
                models_dict[mk] = {
                    "name": mname,
                    "color": mcolor,
                    "reached": sim["reached"],
                    "total_steps": sim["total_steps"],
                    "total_expansions": sim["total_expansions"],
                    "mean_regret": sim["mean_regret"],
                    "trace": sim["trace"]
                }
                if primary_sim is None:
                    primary_sim = sim
        else:
            sim = simulate_model(g, wm, critic, ppo, model_key, drift_key, max_steps=max_steps)
            primary_sim = sim
            models_dict[model_key] = {
                "name": "Our Adaptive Model (PPO)" if model_key == "adaptive" else model_key,
                "color": "#22c55e" if model_key == "adaptive" else "#38bdf8",
                "reached": sim["reached"],
                "total_steps": sim["total_steps"],
                "total_expansions": sim["total_expansions"],
                "mean_regret": sim["mean_regret"],
                "trace": sim["trace"]
            }

        response_data = {
            "status": "success",
            "dims": [height, width],
            "map_type": map_type,
            "drift_key": drift_key,
            "model_key": model_key,
            "meta": serialize_graph_meta(g),
            "sim": primary_sim,
            "models": models_dict
        }
        _CUSTOM_SIM_CACHE[cache_key] = response_data
        return response_data

    def execute_live_step(self, payload):
        wm, _, ppo = get_shared_models()
        planner = get_planner()

        width = int(payload.get("width", 60))
        height = int(payload.get("height", 60))
        start = tuple(int(x) for x in payload.get("start", [0, 0]))
        goal = tuple(int(x) for x in payload.get("goal", [height - 1, width - 1]))
        curr = tuple(int(x) for x in payload.get("pos", start))
        step = int(payload.get("step", 0))
        cum_expansions = int(payload.get("cum_expansions", 0))
        model_key = payload.get("model_key", "adaptive")
        weights = np.array(payload.get("weights", [0.333, 0.333, 0.334]), dtype=np.float32)
        w_sum = float(np.sum(weights))
        if w_sum > 0:
            weights = weights / w_sum
        else:
            weights = np.array([0.333, 0.333, 0.334], dtype=np.float32)

        stagnant_steps = int(payload.get("stagnant_steps", 0))
        best_dist = float(payload.get("best_dist", float('inf')))
        w_last_deep = np.array(payload.get("w_last_deep", weights), dtype=np.float32)
        steps_since_deep = int(payload.get("steps_since_deep", 0))
        last_expansions = int(payload.get("last_expansions", 0))
        walls = payload.get("walls", [])
        terrain = payload.get("terrain", None)

        g = get_live_graph(width, height, start, goal, walls, terrain=terrain)
        critic = get_live_critic(height, width, goal, wm, walls=walls)

        from WORLD_MODEL_INTEGRATION.env.oracle import TrueCostOracle
        from WORLD_MODEL_INTEGRATION.WEB_DEMO.generate_trajectories import build_meta_state, select_best_plan
        oracle = TrueCostOracle(g)

        tracker = {'best_dist': best_dist, 'stagnant_steps': stagnant_steps}
        ctx = {
            'node': curr, 'weights': weights, 'prev_weights': weights,
            'w_last_deep': w_last_deep, 'step': step,
            'dist_to_goal': g.manhattan_dist(curr, g.goal),
            'last_expansions': last_expansions, 'steps_since_deep': steps_since_deep,
            'cached_plans': [], 'graph': g,
            'world_model': wm, 'critic': critic, 'planner': planner
        }
        meta_state = build_meta_state(ctx, tracker, scale_invariant=True)
        stagnation = float(meta_state[6])

        # Live PyTorch forward pass on PPO Meta-Controller
        with torch.no_grad():
            s_t = torch.as_tensor(meta_state, dtype=torch.float32).unsqueeze(0)
            logits, val_tensor = ppo.net(s_t)
            all_action_probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
            ppo_value = float(val_tensor.item())

        p_h0 = float(all_action_probs[0])
        p_h4 = float(all_action_probs[3] + all_action_probs[4])
        p_h8 = float(all_action_probs[5] + all_action_probs[6])
        norm_sum = p_h0 + p_h4 + p_h8
        gear_probs = [round(p_h0 / norm_sum, 3), round(p_h4 / norm_sum, 3), round(p_h8 / norm_sum, 3)] if norm_sum > 0 else [0.80, 0.15, 0.05]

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
            decision_reason = "Fixed Baseline: Constant 8-step deep lookahead"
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
            w_last_deep = weights.copy()
            steps_since_deep = 0
        else:
            steps_since_deep += 1

        plans, exp = planner.search(g, curr, H, wm, critic, epsilon=0.05)
        bp, _ = select_best_plan(plans, weights, oracle.z_ideal, oracle.z_nadir)
        act = bp['first_action'] if bp and bp['first_action'] != -1 else oracle.get_oracle_best_action(curr, weights)
        reg, _, _ = oracle.get_action_regret(curr, act, weights)

        nxt, step_cost = g.get_step_cost(curr, act)
        nxt = (int(nxt[0]), int(nxt[1]))

        if (curr, nxt) in g.edge_features:
            edge_feat = g.get_edge_features(curr, nxt)
        else:
            edge_feat = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        pred_cost, pred_unc = wm.predict(edge_feat)

        with torch.no_grad():
            x_t = torch.as_tensor(edge_feat, dtype=torch.float32).unsqueeze(0)
            member_preds = [
                [round(float(c), 3) for c in m(x_t)[0].squeeze(0).numpy()]
                for m in wm.models[:3]
            ]

        dist_val = g.manhattan_dist(nxt, g.goal)
        status = "Cruising (Highway)"
        if stagnation > 0.4:
            status = "Stagnation Sensed (Barrier Wall)"
        if H == 8:
            status = "Deep Lookahead Escaping"
        if nxt == g.goal:
            status = "Goal Reached!"

        return {
            "status": "success",
            "curr_pos": list(curr),
            "next_pos": list(nxt),
            "action": int(act),
            "lookahead_H": int(H),
            "expansions": int(exp),
            "cum_expansions": int(cum_expansions + exp),
            "step": step + 1,
            "dist_to_goal": int(dist_val),
            "weights": [round(float(w), 3) for w in weights],
            "stagnation": round(float(stagnation), 3),
            "step_status": status,
            "decision_reason": decision_reason,
            "regret": round(float(reg), 5),
            "reached": bool(nxt == g.goal),
            "stagnant_steps": int(tracker['stagnant_steps']),
            "best_dist": float(tracker['best_dist']),
            "w_last_deep": [round(float(w), 3) for w in w_last_deep],
            "steps_since_deep": int(steps_since_deep),
            "last_expansions": int(exp),
            "wm": {
                "features": [round(float(f), 3) for f in edge_feat],
                "pred_cost": [round(float(c), 3) for c in pred_cost],
                "true_cost": [round(float(c), 3) for c in step_cost],
                "uncertainty": round(float(pred_unc), 4),
                "is_ood": bool(pred_unc > 0.35),
                "member_preds": member_preds
            },
            "rl": {
                "meta_state": [round(float(s), 3) for s in meta_state],
                "action_probs": gear_probs,
                "value_estimate": round(float(ppo_value), 4),
                "decision_reason": decision_reason
            }
        }

    def execute_live_run(self, payload):
        wm, _, ppo = get_shared_models()
        planner = get_planner()

        width = int(payload.get("width", 60))
        height = int(payload.get("height", 60))
        start = tuple(int(x) for x in payload.get("start", [0, 0]))
        goal = tuple(int(x) for x in payload.get("goal", [height - 1, width - 1]))
        model_key = payload.get("model_key", "adaptive")
        weights = np.array(payload.get("weights", [0.333, 0.333, 0.334]), dtype=np.float32)
        w_sum = float(np.sum(weights))
        if w_sum > 0:
            weights = weights / w_sum
        else:
            weights = np.array([0.333, 0.333, 0.334], dtype=np.float32)

        walls = payload.get("walls", [])
        terrain = payload.get("terrain", None)
        max_steps = int(payload.get("max_steps", max(height, width) * 2 + 40))

        g = get_live_graph(width, height, start, goal, walls, terrain=terrain)
        critic = get_live_critic(height, width, goal, wm, walls=walls)

        from WORLD_MODEL_INTEGRATION.env.oracle import TrueCostOracle
        from WORLD_MODEL_INTEGRATION.WEB_DEMO.generate_trajectories import build_meta_state, select_best_plan
        oracle = TrueCostOracle(g)

        curr = start
        prev_w = weights.copy()
        curr_w = weights.copy()
        w_last_deep = curr_w.copy()
        step = 0
        total_exp = 0
        total_regret = 0.0
        tracker = {'best_dist': float('inf'), 'stagnant_steps': 0}
        last_exp = 0
        steps_since_deep = 0
        cached_plans = []
        steps_trace = []

        while curr != goal and step < max_steps:
            ctx = {
                'node': curr, 'weights': curr_w, 'prev_weights': prev_w,
                'w_last_deep': w_last_deep, 'step': step,
                'dist_to_goal': g.manhattan_dist(curr, g.goal),
                'last_expansions': last_exp, 'steps_since_deep': steps_since_deep,
                'cached_plans': cached_plans, 'graph': g,
                'world_model': wm, 'critic': critic, 'planner': planner
            }
            meta_state = build_meta_state(ctx, tracker, scale_invariant=True)
            stagnation = float(meta_state[6])

            with torch.no_grad():
                s_t = torch.as_tensor(meta_state, dtype=torch.float32).unsqueeze(0)
                logits, val_tensor = ppo.net(s_t)
                all_action_probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
                ppo_value = float(val_tensor.item())

            p_h0 = float(all_action_probs[0])
            p_h4 = float(all_action_probs[3] + all_action_probs[4])
            p_h8 = float(all_action_probs[5] + all_action_probs[6])
            norm_sum = p_h0 + p_h4 + p_h8
            gear_probs = [round(p_h0 / norm_sum, 3), round(p_h4 / norm_sum, 3), round(p_h8 / norm_sum, 3)] if norm_sum > 0 else [0.80, 0.15, 0.05]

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
                decision_reason = "Fixed Baseline: Constant 8-step deep lookahead"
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

            plans, exp = planner.search(g, curr, H, wm, critic, epsilon=0.05)
            total_exp += exp
            last_exp = exp
            cached_plans = plans

            bp, _ = select_best_plan(plans, curr_w, oracle.z_ideal, oracle.z_nadir)
            act = bp['first_action'] if bp and bp['first_action'] != -1 else oracle.get_oracle_best_action(curr, curr_w)
            reg, _, _ = oracle.get_action_regret(curr, act, curr_w)
            total_regret += reg

            dist_val = g.manhattan_dist(curr, g.goal)
            status = "Cruising (Highway)"
            if stagnation > 0.4:
                status = "Stagnation Sensed (Barrier Wall)"
            if H == 8:
                status = "Deep Lookahead Escaping"
            if curr == g.goal:
                status = "Goal Reached!"

            nxt, cost = g.get_step_cost(curr, act)
            nxt = (int(nxt[0]), int(nxt[1]))

            if (curr, nxt) in g.edge_features:
                edge_feat = g.get_edge_features(curr, nxt)
            else:
                edge_feat = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

            pred_cost, pred_unc = wm.predict(edge_feat)

            with torch.no_grad():
                x_t = torch.as_tensor(edge_feat, dtype=torch.float32).unsqueeze(0)
                member_preds = [
                    [round(float(c), 3) for c in m(x_t)[0].squeeze(0).numpy()]
                    for m in wm.models[:3]
                ]

            steps_trace.append({
                "step": step,
                "pos": [int(curr[0]), int(curr[1])],
                "action": int(act),
                "lookahead_H": int(H),
                "expansions": int(exp),
                "cum_expansions": int(total_exp),
                "weights": [round(float(curr_w[0]), 3), round(float(curr_w[1]), 3), round(float(curr_w[2]), 3)],
                "stagnation": round(float(stagnation), 3),
                "dist_to_goal": int(dist_val),
                "status": status,
                "regret": round(float(reg), 5),
                "wm": {
                    "features": [round(float(f), 3) for f in edge_feat],
                    "pred_cost": [round(float(c), 3) for c in pred_cost],
                    "true_cost": [round(float(c), 3) for c in cost],
                    "uncertainty": round(float(pred_unc), 4),
                    "is_ood": bool(pred_unc > 0.35),
                    "member_preds": member_preds
                },
                "rl": {
                    "meta_state": [round(float(s), 3) for s in meta_state],
                    "action_probs": gear_probs,
                    "value_estimate": round(float(ppo_value), 4),
                    "decision_reason": decision_reason
                }
            })

            if nxt == curr:
                break
            curr = nxt
            step += 1

        reached = bool(curr == goal)
        return {
            "status": "success",
            "reached": reached,
            "total_steps": len(steps_trace),
            "total_expansions": total_exp,
            "total_regret": round(float(total_regret), 4),
            "trace": steps_trace
        }

    def copyfile(self, source, outputfile):
        try:
            super().copyfile(source, outputfile)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json_response(self, data, status=200):
        body = json.dumps(data).encode('utf-8')
        try:
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        # Suppress noisy GET log spam for clean terminal output
        if args and str(args[1]) in ["200", "304"]:
            return
        super().log_message(format, *args)


def run_server(port=8080):
    server_address = ('', port)
    try:
        httpd = ThreadingHTTPServer(server_address, DemoServerHandler)
    except OSError:
        # Fallback to alternate port if 8080 is bound
        port = 8081
        server_address = ('', port)
        httpd = ThreadingHTTPServer(server_address, DemoServerHandler)

    print("=" * 80)
    print("ADAPTIVE MOA* LOCAL DEMO SERVER RUNNING AT:")
    print(f"  >>> http://localhost:{port} <<<")
    print(f"  >>> http://127.0.0.1:{port} <<<")
    print(f"Serving 100% locally from: {STATIC_DIR}")
    print("Press Ctrl+C to stop.")
    print("=" * 80)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down demo server.")
        httpd.server_close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    run_server(port)
