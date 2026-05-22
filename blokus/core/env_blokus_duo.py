
import random
from copy import deepcopy
from typing import List, Tuple, Optional

Coord = Tuple[int, int]

def rotate(shape: List[Coord]) -> List[Coord]:
    return [(-y, x) for (x, y) in shape]

def reflect(shape: List[Coord]) -> List[Coord]:
    return [(-x, y) for (x, y) in shape]

def normalize(shape: List[Coord]) -> List[Coord]:
    minx = min(x for x, _ in shape)
    miny = min(y for _, y in shape)
    return sorted([(x - minx, y - miny) for x, y in shape])

def unique_orientations(shape: List[Coord]) -> List[List[Coord]]:
    variants = []
    s = shape
    for _ in range(4):
        s = rotate(s)
        variants.append(normalize(s))
        variants.append(normalize(reflect(s)))
    uniq = []
    for v in variants:
        if v not in uniq:
            uniq.append(v)
    return uniq

def translate(shape: List[Coord], dx: int, dy: int) -> List[Coord]:
    return [(x + dx, y + dy) for x, y in shape]

class BlokusDuoEnv:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.size = 14
        self.board = [[0]*self.size for _ in range(self.size)]
        self.turn = 0
        # Start squares sit 4 cells in from each corner (official Blokus Duo).
        self.start_squares = {0: (4,4), 1: (self.size-1-4, self.size-1-4)}
        self.piece_library = self._define_21_pieces()
        self.remaining = {0: set(range(len(self.piece_library))), 1: set(range(len(self.piece_library)))}
        self.passed_last = [False, False]
        self.move_history = []
        self.scores = [0, 0]
        self.step_count = 0

    def reset(self, seed: Optional[int]=None):
        if seed is not None:
            self.rng.seed(seed)
        self.board = [[0]*self.size for _ in range(self.size)]
        self.turn = 0
        self.remaining = {0: set(range(len(self.piece_library))), 1: set(range(len(self.piece_library)))}
        self.passed_last = [False, False]
        self.move_history = []
        self.scores = [0, 0]
        self.step_count = 0
        return self._obs()

    def _define_21_pieces(self):
        mono = [(0,0)]
        domino = [(0,0),(1,0)]
        l3 = [(0,0),(0,1),(1,0)]
        i3 = [(0,0),(1,0),(2,0)]
        i4 = [(0,0),(1,0),(2,0),(3,0)]
        o4 = [(0,0),(1,0),(0,1),(1,1)]
        l4 = [(0,0),(0,1),(0,2),(1,0)]
        t4 = [(0,0),(1,0),(2,0),(1,1)]
        s4 = [(1,0),(2,0),(0,1),(1,1)]
        F  = [(1,0),(0,1),(1,1),(2,1),(0,2)]
        I5 = [(0,0),(1,0),(2,0),(3,0),(4,0)]
        L5 = [(0,0),(0,1),(0,2),(0,3),(1,0)]
        P  = [(0,0),(1,0),(0,1),(1,1),(0,2)]
        N  = [(1,0),(2,0),(0,1),(1,1),(3,0)]
        T5 = [(0,0),(1,0),(2,0),(1,1),(1,2)]
        U  = [(0,0),(2,0),(0,1),(1,1),(2,1)]
        V  = [(0,0),(0,1),(0,2),(1,2),(2,2)]
        W  = [(0,0),(1,1),(2,2),(1,0),(2,1)]
        X  = [(1,0),(0,1),(1,1),(2,1),(1,2)]
        Y  = [(0,0),(1,0),(2,0),(3,0),(1,1)]
        Z  = [(2,0),(0,1),(1,1),(2,1),(0,2)]
        pieces = [mono, domino, l3, i3, i4, o4, l4, t4, s4,
                  F, I5, L5, P, N, T5, U, V, W, X, Y, Z]
        return [normalize(p) for p in pieces]

    def _corner_neighbors(self, x, y):
        return [(x-1,y-1),(x+1,y-1),(x-1,y+1),(x+1,y+1)]
    def _edge_neighbors(self, x, y):
        return [(x-1,y),(x+1,y),(x,y-1),(x,y+1)]
    def _in_bounds(self, x, y): return 0 <= x < self.size and 0 <= y < self.size

    def legal_moves(self, player: int):
        moves = []
        first_move = (len(self.remaining[player]) == len(self.piece_library))
        start = self.start_squares[player]
        for pid in self.remaining[player]:
            for oid, oshape in enumerate(unique_orientations(self.piece_library[pid])):
                maxx = max(x for x,_ in oshape)
                maxy = max(y for _,y in oshape)
                for x in range(self.size - maxx):
                    for y in range(self.size - maxy):
                        cells = translate(oshape, x, y)
                        if any(self.board[cy][cx] != 0 for cx, cy in cells):
                            continue
                        if first_move and start not in cells:
                            continue
                        corner_ok = False
                        edge_bad = False
                        for cx, cy in cells:
                            for nx, ny in self._edge_neighbors(cx, cy):
                                if self._in_bounds(nx, ny) and self.board[ny][nx] == (player+1):
                                    edge_bad = True
                                    break
                            if edge_bad: break
                            for nx, ny in self._corner_neighbors(cx, cy):
                                if self._in_bounds(nx, ny) and self.board[ny][nx] == (player+1):
                                    corner_ok = True
                        if edge_bad: continue
                        if not first_move and not corner_ok: continue
                        moves.append((pid, oid, x, y, cells))
        return moves

    def apply_move(self, player: int, move):
        if move is None:
            self.passed_last[player] = True
            self.move_history.append({"player": player, "action": "pass", "scores": self.scores[:]})
            self.step_count += 1
            return
        pid, oid, x, y, cells = move
        for cx, cy in cells: self.board[cy][cx] = player+1
        self.remaining[player].remove(pid)
        self.scores[player] += len(cells)
        self.passed_last[player] = False
        self.move_history.append({"player": player, "action": {"piece_id": pid, "orient_idx": oid, "x": x, "y": y, "cells": cells}, "scores": self.scores[:]})
        self.step_count += 1

    def is_terminal(self) -> bool:
        if all(len(self.legal_moves(p))==0 for p in [0,1]): return True
        if all(self.passed_last): return True
        return False

    def _obs(self):
        return {"board": [row[:] for row in self.board], "scores": self.scores[:], "turn": self.turn}

    def step(self, move):
        player = self.turn
        self.apply_move(player, move)
        self.turn = 1 - self.turn
        done = self.is_terminal()
        reward = [0.0, 0.0]
        if done:
            reward[0] = float(self.scores[0] - self.scores[1])
            reward[1] = float(self.scores[1] - self.scores[0])
        return self._obs(), reward, done, {}
