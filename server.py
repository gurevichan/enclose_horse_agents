#!/usr/bin/env python3
import http.server
import json
import os
from pathlib import Path
import numpy as np
from env import HorseEnclosureEnv
from greedy_agent import GreedyAgent

PORT = 8080
LEVELS_FILE = Path(__file__).parent / "saved_levels" / "levels.json"

game_env = None

class LevelHandler(http.server.SimpleHTTPRequestHandler):
    def send_json(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    
    def read_body(self):
        content_length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(content_length).decode()) if content_length else {}
    
    def do_GET(self):
        if self.path == "/api/levels":
            if LEVELS_FILE.exists():
                data = json.loads(LEVELS_FILE.read_text())
            else:
                data = []
            self.send_json(data)
        elif self.path == "/api/game/state":
            global game_env
            if game_env is None:
                self.send_json({"error": "no game started"}, 400)
            else:
                self.send_json({
                    "grid": game_env.grid.tolist(),
                    "gridSize": game_env.grid_size,
                    "barriersRemaining": game_env.barriers_remaining,
                    "done": game_env.done,
                    "canEscape": game_env._can_escape(),
                    "territorySize": game_env._get_enclosed_territory_size() if not game_env._can_escape() else 0
                })
        else:
            super().do_GET()
    
    def do_POST(self):
        global game_env
        
        if self.path == "/api/levels":
            try:
                levels = self.read_body()
                LEVELS_FILE.parent.mkdir(parents=True, exist_ok=True)
                LEVELS_FILE.write_text(json.dumps(levels, indent=2))
                self.send_json({"ok": True})
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
        
        elif self.path == "/api/game/reset":
            body = self.read_body()
            grid_size = body.get("gridSize", 11)
            water_density = body.get("waterDensity", 0.3)
            num_barriers = body.get("numBarriers", 10)
            seed = body.get("seed")
            
            game_env = HorseEnclosureEnv(grid_size, water_density, num_barriers)
            game_env.reset(seed)
            
            self.send_json({
                "grid": game_env.grid.tolist(),
                "gridSize": game_env.grid_size,
                "barriersRemaining": game_env.barriers_remaining,
                "done": game_env.done,
                "canEscape": game_env._can_escape(),
                "territorySize": 0
            })
        
        elif self.path == "/api/game/step":
            if game_env is None:
                self.send_json({"error": "no game started"}, 400)
                return
            
            body = self.read_body()
            x, y = body.get("x"), body.get("y")
            
            if x is None or y is None:
                self.send_json({"error": "x and y required"}, 400)
                return
            
            grid, reward, done, info = game_env.step((x, y))
            
            self.send_json({
                "grid": grid.tolist(),
                "gridSize": game_env.grid_size,
                "barriersRemaining": game_env.barriers_remaining,
                "done": done,
                "reward": reward,
                "info": info,
                "canEscape": game_env._can_escape() if not done else (not info.get("trapped", True)),
                "territorySize": info.get("territory_size", 0)
            })
        
        elif self.path == "/api/game/load":
            body = self.read_body()
            grid_data = body.get("grid")
            num_barriers = body.get("numBarriers", 10)
            
            if not grid_data:
                self.send_json({"error": "grid required"}, 400)
                return
            
            grid_size = len(grid_data)
            game_env = HorseEnclosureEnv(grid_size, 0, num_barriers)
            game_env.reset()
            game_env.grid = np.array(grid_data, dtype=np.int8)
            
            self.send_json({
                "grid": game_env.grid.tolist(),
                "gridSize": game_env.grid_size,
                "barriersRemaining": game_env.barriers_remaining,
                "done": game_env.done,
                "canEscape": game_env._can_escape(),
                "territorySize": 0
            })
        
        elif self.path == "/api/greedy/solve":
            body = self.read_body()
            grid_data = body.get("grid")
            num_barriers = body.get("numBarriers", 10)
            max_actions = body.get("maxActions", 100)
            stop_on_solution = body.get("stopOnSolution", True)
            resume_state = body.get("resumeState")
            
            if not grid_data:
                self.send_json({"error": "grid required"}, 400)
                return
            
            from greedy_agent import solve_grid
            stats = solve_grid(grid_data, num_barriers, max_actions=max_actions, 
                             stop_on_solution=stop_on_solution, resume_state=resume_state)
            
            actions = [list(a) for a in stats.actions]
            
            self.send_json({
                "actions": actions,
                "steps": stats.steps,
                "trapped": stats.trapped,
                "enclosedSize": stats.enclosed_size,
                "solutionsFound": stats.solutions_found,
                "timedOut": stats.timed_out,
                "searchExhausted": stats.search_exhausted,
                "searchState": stats.search_state if stats.search_state else None
            })
        
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()


if __name__ == "__main__":
    os.chdir(Path(__file__).parent)
    print(f"Server running at http://localhost:{PORT}")
    print(f"Levels saved to: {LEVELS_FILE}")
    http.server.HTTPServer(("", PORT), LevelHandler).serve_forever()
