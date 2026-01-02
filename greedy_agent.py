#!/usr/bin/env python3
from __future__ import annotations
import argparse
import time
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from env import HorseEnclosureEnv
from utils import find_escape_path, can_escape, get_enclosed_size, DIRECTIONS

MAX_SOLVE_TIME = 30.0


@dataclass
class AgentStats:
    steps: int = 0
    enclosed_size: int = 0
    trapped: bool = False
    timed_out: bool = False
    search_exhausted: bool = False
    solutions_found: int = 0
    actions: list = field(default_factory=list)
    search_state: dict = field(default_factory=dict)  # For continuing search


@dataclass 
class Solution:
    enclosed_size: int
    barriers: list[tuple[int, int]]
    actions: list


class GreedyAgent:
    def __init__(self, grid: np.ndarray, num_barriers: int):
        self.original_grid = grid.copy()
        self.grid = grid.copy()
        self.grid_size = len(grid)
        self.center = self.grid_size // 2
        self.num_barriers = num_barriers
        self.placed_barriers: list[tuple[int, int]] = []
        self.actions: list = []
        self.stats = AgentStats()
        self.best_solution: Optional[Solution] = None
        
    def _is_valid_placement(self, x: int, y: int) -> bool:
        if not (0 <= x < self.grid_size and 0 <= y < self.grid_size):
            return False
        if x == self.center and y == self.center:
            return False
        return self.grid[y, x] == 0
    
    def _place_barrier(self, x: int, y: int):
        self.grid[y, x] = 2
        self.placed_barriers.append((x, y))
        self.actions.append(("place", x, y))
    
    def _remove_barrier(self, x: int, y: int):
        self.grid[y, x] = self.original_grid[y, x]
        self.placed_barriers.remove((x, y))
        self.actions.append(("remove", x, y))
    
    def _get_path_placements(self) -> list[tuple[int, int]]:
        """Get all valid placements on the escape path, ordered from furthest to closest."""
        path = find_escape_path(self.grid, (self.center, self.center))
        if path is None:
            return []
        
        placements = []
        for x, y in reversed(path):
            if self._is_valid_placement(x, y):
                placements.append((x, y))
        return placements
    
    def _get_reachable_cells(self) -> set[tuple[int, int]]:
        """Get all cells reachable from the horse position."""
        from collections import deque
        start = (self.center, self.center)
        visited = {start}
        queue = deque([start])
        
        while queue:
            x, y = queue.popleft()
            for dx, dy in DIRECTIONS:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                    continue
                if (nx, ny) in visited:
                    continue
                if self.grid[ny, nx] != 0:
                    continue
                visited.add((nx, ny))
                queue.append((nx, ny))
        
        return visited
    
    def _remove_inaccessible_barriers(self) -> int:
        """Remove barriers that are not adjacent to any reachable cell. Returns count removed."""
        if not self.placed_barriers:
            return 0
        
        reachable = self._get_reachable_cells()
        removed = 0
        
        # Check each barrier
        barriers_to_remove = []
        for bx, by in self.placed_barriers:
            is_adjacent_to_reachable = False
            for dx, dy in DIRECTIONS:
                nx, ny = bx + dx, by + dy
                if (nx, ny) in reachable:
                    is_adjacent_to_reachable = True
                    break
            
            if not is_adjacent_to_reachable:
                barriers_to_remove.append((bx, by))
        
        for barrier in barriers_to_remove:
            self._remove_barrier(*barrier)
            removed += 1
        
        return removed
    
    def _save_solution(self):
        """Save current state as a solution if it's the best so far."""
        enclosed = get_enclosed_size(self.grid, (self.center, self.center))
        self.stats.solutions_found += 1
        
        if self.best_solution is None or enclosed < self.best_solution.enclosed_size:
            self.best_solution = Solution(
                enclosed_size=enclosed,
                barriers=self.placed_barriers[:],
                actions=self.actions[:]
            )
    
    def solve(self, render: bool = False, max_time: float = MAX_SOLVE_TIME, max_actions: int = 100, 
              stop_on_solution: bool = True, resume_state: dict = None) -> AgentStats:
        self.stats = AgentStats()
        start_time = time.time()
        
        # Resume from saved state or start fresh
        if resume_state:
            self.grid = np.array(resume_state['grid'], dtype=np.int8)
            self.placed_barriers = [tuple(b) for b in resume_state['placed_barriers']]
            self.actions = [tuple(a) for a in resume_state['actions']]
            seen_states = set(bytes(s) for s in resume_state['seen_states'])
            choice_stack = [(bytes(h), [tuple(p) for p in alts]) for h, alts in resume_state['choice_stack']]
            self.stats.solutions_found = resume_state.get('solutions_found', 0)
            if resume_state.get('best_solution'):
                bs = resume_state['best_solution']
                self.best_solution = Solution(
                    enclosed_size=bs['enclosed_size'],
                    barriers=[tuple(b) for b in bs['barriers']],
                    actions=[tuple(a) for a in bs['actions']]
                )
            # Need to backtrack to continue searching
            if not self._backtrack_to_alternative(choice_stack, seen_states):
                self.stats.search_exhausted = True
                return self._finalize_stats(choice_stack, seen_states)
        else:
            self.actions = []
            seen_states = set()
            choice_stack = []
        
        while True:
            if time.time() - start_time > max_time:
                self.stats.timed_out = True
                break
            
            if len(self.actions) >= max_actions:
                break
            
            state_hash = self.grid.tobytes()
            
            # Check if horse is trapped
            if not can_escape(self.grid, (self.center, self.center)):
                self._save_solution()
                
                if render:
                    self._render()
                    print(f"Solution #{self.stats.solutions_found}: enclosed={get_enclosed_size(self.grid, (self.center, self.center))}")
                
                if stop_on_solution:
                    break
                
                # Backtrack to try alternatives
                if not self._backtrack_to_alternative(choice_stack, seen_states):
                    break
                continue
            
            # Skip if we've seen this exact state
            if state_hash in seen_states:
                if not self._backtrack_to_alternative(choice_stack, seen_states):
                    break
                continue
            
            seen_states.add(state_hash)
            
            # Check if we have barriers left
            if len(self.placed_barriers) >= self.num_barriers:
                if not self._backtrack_to_alternative(choice_stack, seen_states):
                    break
                continue
            
            # Get possible placements on current escape path
            placements = self._get_path_placements()
            
            if not placements:
                if not self._backtrack_to_alternative(choice_stack, seen_states):
                    break
                continue
            
            # Save alternatives for later exploration
            if len(placements) > 1:
                choice_stack.append((state_hash, placements[1:]))
            
            # Place the best (furthest) barrier
            chosen = placements[0]
            self._place_barrier(*chosen)
            
            # Remove any barriers that became inaccessible
            self._remove_inaccessible_barriers()
            
            if render:
                self._render()
        
        return self._finalize_stats(choice_stack, seen_states)
    
    def _finalize_stats(self, choice_stack: list = None, seen_states: set = None) -> AgentStats:
        # Finalize stats with best solution
        if self.best_solution:
            self.stats.trapped = True
            self.stats.enclosed_size = self.best_solution.enclosed_size
            self.stats.actions = self.best_solution.actions
            self.stats.steps = len([a for a in self.best_solution.actions if a[0] == "place"])
        else:
            self.stats.actions = self.actions
            self.stats.steps = len([a for a in self.actions if a[0] == "place"])
        
        # Save search state for potential continuation
        if choice_stack is not None and seen_states is not None and choice_stack:
            self.stats.search_state = {
                'grid': self.grid.tolist(),
                'placed_barriers': list(self.placed_barriers),
                'actions': list(self.actions),
                'seen_states': [list(s) for s in seen_states],
                'choice_stack': [[list(h), [list(p) for p in alts]] for h, alts in choice_stack],
                'solutions_found': self.stats.solutions_found,
                'best_solution': {
                    'enclosed_size': self.best_solution.enclosed_size,
                    'barriers': list(self.best_solution.barriers),
                    'actions': list(self.best_solution.actions)
                } if self.best_solution else None
            }
        
        return self.stats
    
    def _backtrack_to_alternative(self, choice_stack: list[tuple[bytes, list[tuple[int, int]]]], 
                                   seen_states: set[bytes]) -> bool:
        """Backtrack until we find an unexplored alternative. Returns False if exhausted."""
        while choice_stack:
            target_state, alternatives = choice_stack[-1]
            
            # Backtrack grid to target state
            while self.placed_barriers and self.grid.tobytes() != target_state:
                last = self.placed_barriers[-1]
                self._remove_barrier(*last)
            
            if not alternatives:
                choice_stack.pop()
                continue
            
            # Try next alternative
            next_choice = alternatives.pop(0)
            
            # Verify it's still valid in current state
            if self._is_valid_placement(*next_choice):
                self._place_barrier(*next_choice)
                self._remove_inaccessible_barriers()
                return True
            
            # If not valid, try next alternative
            continue
        
        return False
    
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
        print(f"Barriers: {len(self.placed_barriers)}/{self.num_barriers}, Solutions: {self.stats.solutions_found}")
        print()


def solve_grid(grid: list[list[int]], num_barriers: int = 10, max_actions: int = 100, 
               stop_on_solution: bool = True, resume_state: dict = None) -> AgentStats:
    """Solve a given grid and return stats with actions."""
    grid_arr = np.array(grid, dtype=np.int8)
    agent = GreedyAgent(grid_arr, num_barriers)
    return agent.solve(max_actions=max_actions, stop_on_solution=stop_on_solution, resume_state=resume_state)


def run_agent(seed: int = None, grid_size: int = 11, water_density: float = 0.3, 
              num_barriers: int = 10, render: bool = False, max_time: float = MAX_SOLVE_TIME) -> AgentStats:
    env = HorseEnclosureEnv(grid_size=grid_size, water_density=water_density, num_barriers=num_barriers)
    env.reset(seed=seed)
    
    if render:
        print("Initial state:")
        env.render()
        print()
    
    agent = GreedyAgent(env.grid.copy(), num_barriers)
    stats = agent.solve(render=render, max_time=max_time)
    
    if render:
        print(f"Result: trapped={stats.trapped}, enclosed_size={stats.enclosed_size}, "
              f"solutions_found={stats.solutions_found}, steps={stats.steps}")
    
    return stats


def main():
    parser = argparse.ArgumentParser(description="Greedy agent for horse enclosure puzzle")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--grid-size", type=int, default=11)
    parser.add_argument("--water-density", type=float, default=0.3)
    parser.add_argument("--num-barriers", type=int, default=10)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--max-time", type=float, default=MAX_SOLVE_TIME)
    args = parser.parse_args()
    
    if args.num_episodes == 1:
        stats = run_agent(
            seed=args.seed,
            grid_size=args.grid_size,
            water_density=args.water_density,
            num_barriers=args.num_barriers,
            render=args.render,
            max_time=args.max_time
        )
        print(f"Steps: {stats.steps}, Enclosed: {stats.enclosed_size}, Trapped: {stats.trapped}, "
              f"Solutions: {stats.solutions_found}, TimedOut: {stats.timed_out}")
    else:
        total_trapped = 0
        total_enclosed = 0
        total_steps = 0
        total_solutions = 0
        
        for i in range(args.num_episodes):
            seed = args.seed + i if args.seed is not None else None
            stats = run_agent(
                seed=seed,
                grid_size=args.grid_size,
                water_density=args.water_density,
                num_barriers=args.num_barriers,
                render=False,
                max_time=args.max_time
            )
            total_trapped += stats.trapped
            total_enclosed += stats.enclosed_size
            total_steps += stats.steps
            total_solutions += stats.solutions_found
        
        print(f"Episodes: {args.num_episodes}")
        print(f"Trap rate: {total_trapped / args.num_episodes:.2%}")
        print(f"Avg enclosed: {total_enclosed / args.num_episodes:.2f}")
        print(f"Avg steps: {total_steps / args.num_episodes:.2f}")
        print(f"Avg solutions found: {total_solutions / args.num_episodes:.2f}")


if __name__ == "__main__":
    main()
