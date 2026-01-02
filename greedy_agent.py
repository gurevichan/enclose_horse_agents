#!/usr/bin/env python3
from __future__ import annotations
import argparse
import time
from dataclasses import dataclass, field
import numpy as np
from env import HorseEnclosureEnv
from utils import find_escape_path, can_escape, get_enclosed_size

MAX_SOLVE_TIME = 30.0

@dataclass
class AgentStats:
    steps: int = 0
    enclosed_size: int = 0
    trapped: bool = False
    timed_out: bool = False
    actions: list = field(default_factory=list)


class GreedyAgent:
    def __init__(self, grid: np.ndarray, num_barriers: int):
        self.original_grid = grid.copy()
        self.grid = grid.copy()
        self.grid_size = len(grid)
        self.center = self.grid_size // 2
        self.num_barriers = num_barriers
        self.placed_barriers: list[tuple[int, int]] = []
        self.stats = AgentStats()
        
    def _is_valid_placement(self, x: int, y: int) -> bool:
        if not (0 <= x < self.grid_size and 0 <= y < self.grid_size):
            return False
        if x == self.center and y == self.center:
            return False
        return self.grid[y, x] == 0
    
    def _place_barrier(self, x: int, y: int):
        self.grid[y, x] = 2
        self.placed_barriers.append((x, y))
        self.stats.actions.append(("place", x, y))
        self.stats.steps += 1
    
    def _remove_barrier(self, x: int, y: int):
        self.grid[y, x] = self.original_grid[y, x]
        self.placed_barriers.remove((x, y))
        self.stats.actions.append(("remove", x, y))
    
    def _get_best_placement(self) -> tuple[int, int] | None:
        """Find furthest valid position on escape path."""
        path = find_escape_path(self.grid, (self.center, self.center))
        if path is None:
            return None
        
        for x, y in reversed(path):
            if self._is_valid_placement(x, y):
                return (x, y)
        return None
    
    def _find_barrier_to_relocate_from(self, current_path: list[tuple[int, int]], 
                                         eligible: list[tuple[int, int]]) -> tuple[int, int] | None:
        """Find barrier from eligible list that's furthest from the current escape path."""
        if not eligible:
            return None
        
        path_set = set(current_path)
        
        # Only consider barriers NOT adjacent to the current path
        candidates = []
        for bx, by in eligible:
            is_adjacent = any(abs(bx - px) + abs(by - py) == 1 for px, py in path_set)
            if not is_adjacent:
                candidates.append((bx, by))
        
        if not candidates:
            return None
        
        def min_dist_to_path(pos: tuple[int, int]) -> int:
            x, y = pos
            return min(abs(x - px) + abs(y - py) for px, py in path_set)
        
        return max(candidates, key=min_dist_to_path)
    
    def solve(self, render: bool = False, max_relocations: int = 50, max_time: float = MAX_SOLVE_TIME) -> AgentStats:
        self.stats = AgentStats()
        seen_states: set[bytes] = set()
        relocations = 0
        recently_placed: set[tuple[int, int]] = set()
        start_time = time.time()
        
        while True:
            if time.time() - start_time > max_time:
                self.stats.timed_out = True
                break
            
            state_hash = self.grid.tobytes()
            if state_hash in seen_states:
                break
            seen_states.add(state_hash)
            
            if not can_escape(self.grid, (self.center, self.center)):
                self.stats.trapped = True
                self.stats.enclosed_size = get_enclosed_size(self.grid, (self.center, self.center))
                break
            
            path = find_escape_path(self.grid, (self.center, self.center))
            if path is None:
                self.stats.trapped = True
                self.stats.enclosed_size = get_enclosed_size(self.grid, (self.center, self.center))
                break
            
            if len(self.placed_barriers) < self.num_barriers:
                # Still have barriers to place
                placement = self._get_best_placement()
                if placement:
                    self._place_barrier(*placement)
                    if render:
                        self._render()
                else:
                    break
            else:
                # Out of barriers - try relocating
                if relocations >= max_relocations:
                    break
                
                # Exclude recently placed barriers from relocation candidates
                eligible = [b for b in self.placed_barriers if b not in recently_placed]
                if not eligible:
                    recently_placed.clear()
                    eligible = self.placed_barriers[:]
                
                barrier_to_move = self._find_barrier_to_relocate_from(path, eligible)
                if barrier_to_move is None:
                    break
                
                # New placement must be ON the path (blocking it directly)
                path_set = set(path)
                new_placement = None
                for x, y in reversed(path):
                    if self._is_valid_placement(x, y) and (x, y) in path_set:
                        new_placement = (x, y)
                        break
                
                if new_placement is None:
                    break
                
                self._remove_barrier(*barrier_to_move)
                self._place_barrier(*new_placement)
                recently_placed.add(new_placement)
                relocations += 1
                
                if render:
                    self._render()
        
        return self.stats
    
    def _render(self):
        for y in range(self.grid_size):
            line = ""
            for x in range(self.grid_size):
                if x == self.center and y == self.center:
                    line += "🐴"
                elif self.grid[y, x] == 0:
                    line += "🟩"
                elif self.grid[y, x] == 1:
                    line += "🟦"
                else:
                    line += "🟥"
            print(line)
        print(f"Barriers: {len(self.placed_barriers)}/{self.num_barriers}, Steps: {self.stats.steps}")
        print()


def solve_grid(grid: list[list[int]], num_barriers: int = 10) -> AgentStats:
    """Solve a given grid and return stats with actions."""
    grid_arr = np.array(grid, dtype=np.int8)
    agent = GreedyAgent(grid_arr, num_barriers)
    return agent.solve()


def run_agent(seed: int = None, grid_size: int = 11, water_density: float = 0.3, 
              num_barriers: int = 10, render: bool = False) -> AgentStats:
    env = HorseEnclosureEnv(grid_size=grid_size, water_density=water_density, num_barriers=num_barriers)
    env.reset(seed=seed)
    
    if render:
        print("Initial state:")
        env.render()
        print()
    
    agent = GreedyAgent(env.grid.copy(), num_barriers)
    stats = agent.solve(render=render)
    
    if render:
        print(f"Result: trapped={stats.trapped}, enclosed_size={stats.enclosed_size}, steps={stats.steps}")
    
    return stats


def main():
    parser = argparse.ArgumentParser(description="Greedy agent for horse enclosure puzzle")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--grid-size", type=int, default=11)
    parser.add_argument("--water-density", type=float, default=0.3)
    parser.add_argument("--num-barriers", type=int, default=10)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--num-episodes", type=int, default=1)
    args = parser.parse_args()
    
    if args.num_episodes == 1:
        stats = run_agent(
            seed=args.seed,
            grid_size=args.grid_size,
            water_density=args.water_density,
            num_barriers=args.num_barriers,
            render=args.render
        )
        print(f"Steps: {stats.steps}, Enclosed: {stats.enclosed_size}, Trapped: {stats.trapped}")
    else:
        total_trapped = 0
        total_enclosed = 0
        total_steps = 0
        
        for i in range(args.num_episodes):
            seed = args.seed + i if args.seed is not None else None
            stats = run_agent(
                seed=seed,
                grid_size=args.grid_size,
                water_density=args.water_density,
                num_barriers=args.num_barriers,
                render=False
            )
            total_trapped += stats.trapped
            total_enclosed += stats.enclosed_size
            total_steps += stats.steps
        
        print(f"Episodes: {args.num_episodes}")
        print(f"Trap rate: {total_trapped / args.num_episodes:.2%}")
        print(f"Avg enclosed: {total_enclosed / args.num_episodes:.2f}")
        print(f"Avg steps: {total_steps / args.num_episodes:.2f}")


if __name__ == "__main__":
    main()
