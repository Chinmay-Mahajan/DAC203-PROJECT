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


def get_shared_models():
    global _CACHED_WM, _CACHED_CRITIC, _CACHED_PPO
    if _CACHED_WM is None:
        from WORLD_MODEL_INTEGRATION.models import load_saved_world_model, load_saved_ppo_meta_controller
        from WORLD_MODEL_INTEGRATION.models.critic import ModelBasedDijkstraCritic
        _CACHED_WM = load_saved_world_model()
        _CACHED_CRITIC = ModelBasedDijkstraCritic()
        _CACHED_PPO = load_saved_ppo_meta_controller()
    return _CACHED_WM, _CACHED_CRITIC, _CACHED_PPO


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

                result = self.execute_custom_grid_simulation(width, height, map_type, drift_key, model_key, seed)
                self.send_json_response(result)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json_response({"error": str(e)}, status=500)
            return

        self.send_error(404, "Endpoint Not Found")

    def execute_custom_grid_simulation(self, width, height, map_type, drift_key, model_key, seed):
        cache_key = f"{width}x{height}_{map_type}_{drift_key}_{model_key}_{seed}"
        if cache_key in _CUSTOM_SIM_CACHE:
            return _CUSTOM_SIM_CACHE[cache_key]

        from WORLD_MODEL_INTEGRATION.WEB_DEMO.generate_trajectories import simulate_model, serialize_graph_meta
        from WORLD_MODEL_INTEGRATION.env.grid_world import GridGraph

        wm, critic, ppo = get_shared_models()

        g = create_custom_environment(map_type, width, height, seed=seed)
        clean_g = GridGraph(height=height, width=width, seed=seed)
        critic.precompute(clean_g, wm)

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
