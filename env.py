#!/usr/bin/env python3
import numpy as np
from typing import Optional
import random
from utils import can_escape, get_enclosed_size


class HorseEnclosureEnv:
    def __init__(self, grid_size: int = 11, water_density: float = 0.3, num_barriers: int = 10):
        self.grid_size = grid_size
        self.water_density = water_density
        self.num_barriers = num_barriers
        self.center = grid_size // 2
        self.horse_pos = (self.center, self.center)
        self.grid = None
        self.barriers_remaining = 0
        self.done = False
        
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int8)
        for y in range(self.grid_size):
            for x in range(self.grid_size):
                if x == self.center and y == self.center:
                    continue
                if random.random() < self.water_density:
                    self.grid[y, x] = 1
        
        self.barriers_remaining = self.num_barriers
        self.done = False
        return self.grid.copy()
    
    def step(self, action: tuple[int, int]) -> tuple[np.ndarray, float, bool, dict]:
        x, y = action
        
        if self.done:
            return self.grid.copy(), 0.0, True, {"error": "game already done"}
        
        if not self._is_valid_action(x, y):
            return self.grid.copy(), 0.0, False, {"error": "invalid action"}
        
        self.grid[y, x] = 2
        self.barriers_remaining -= 1
        
        if not can_escape(self.grid, self.horse_pos):
            reward = float(get_enclosed_size(self.grid, self.horse_pos))
            self.done = True
            return self.grid.copy(), reward, True, {"trapped": True, "territory_size": int(reward)}
        
        if self.barriers_remaining == 0:
            self.done = True
            return self.grid.copy(), 0.0, True, {"trapped": False}
        
        return self.grid.copy(), 0.0, False, {}
    
    def _is_valid_action(self, x: int, y: int) -> bool:
        if not (0 <= x < self.grid_size and 0 <= y < self.grid_size):
            return False
        if x == self.center and y == self.center:
            return False
        if self.grid[y, x] != 0:
            return False
        return True
    
    def get_valid_actions(self) -> list[tuple[int, int]]:
        actions = []
        for y in range(self.grid_size):
            for x in range(self.grid_size):
                if self._is_valid_action(x, y):
                    actions.append((x, y))
        return actions
    
    def render(self):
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
        print(f"Barriers remaining: {self.barriers_remaining}")
