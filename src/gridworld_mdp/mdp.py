from abc import ABC, abstractmethod
from typing import List, Tuple, Dict
import numpy as np
from numpy.typing import NDArray
from structures import Action, Policy, State, ValueFunc, Cell


class GridMdp:
    def __init__(self, grid: NDArray[np.int64], gamma: float = 0.9):
        assert len(grid.shape) == 2, "Map is invalid"
        self.grid = grid
        self.gamma: float = gamma

        # locate START
        starts = np.argwhere(self.grid == Cell.START)
        assert len(starts) == 1, "Expected exactly one START cell"
        self.start: State = (int(starts[0][0]), int(starts[0][1]))

        # locate GOAL if any
        goals = np.argwhere(self.grid == Cell.GOAL)
        self.goal: State | None = None
        if len(goals) >= 1:
            self.goal = (int(goals[0][0]), int(goals[0][1]))

        # build WL tables
        self._precompute_wonderland()

    # ----------------- helpers -----------------
    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.grid.shape[0] and 0 <= c < self.grid.shape[1]

    def cell(self, s: State) -> Cell:
        return Cell(int(self.grid[s[0], s[1]]))

    def _delta(self, a: Action) -> tuple[int, int]:
        return {
            Action.NORTH: (-1, 0),
            Action.SOUTH: (1, 0),
            Action.WEST: (0, -1),
            Action.EAST: (0, 1),
        }.get(a, (0, 0))

    def _resolve_target(self, tgt: Tuple[int, int]) -> State:
        rr, cc = tgt
        if not self.in_bounds(rr, cc):
            return self.start
        ct = self.cell((rr, cc))
        if ct == Cell.CLIFF:
            return self.start
        return (rr, cc)

    # ----------------- wonderland tables -----------------
    def _precompute_wonderland(self) -> None:
        """Precompute valid neighbors and breakdown count for each WL."""
        self._wl_valid: Dict[State, List[State]] = {}
        self._wl_break: Dict[State, int] = {}
        M, N = self.grid.shape
        for r in range(M):
            for c in range(N):
                if Cell(int(self.grid[r, c])) != Cell.WONDERLAND:
                    continue
                wl = (r, c)
                valids: List[State] = []
                breaks = 0
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    rr, cc = r + dr, c + dc
                    if (not self.in_bounds(rr, cc)) or Cell(int(self.grid[rr, cc])) == Cell.CLIFF:
                        breaks += 1
                    else:
                        valids.append((rr, cc))
                self._wl_valid[wl] = valids
                self._wl_break[wl] = breaks

    # ----------------- admissible actions -----------------
    def get_admissible_actions(self, s: State) -> List[Action]:
        t = self.cell(s)
        if t == Cell.GOAL:
            return [Action.STAY]
        if t == Cell.CLIFF:
            return [Action.ABANDON]
        if t == Cell.WONDERLAND:
            return []  # pas de contrôle dans WL

        r, c = s
        acts: List[Action] = []
        for a in (Action.NORTH, Action.WEST, Action.SOUTH, Action.EAST):
            dr, dc = self._delta(a)
            nr, nc = r + dr, c + dc
            if self.in_bounds(nr, nc) and self.cell((nr, nc)) != Cell.CLIFF:
                acts.append(a)
        acts.append(Action.ABANDON)
        return acts

    # ----------------- successors -----------------
    def successors(self, s: State, a: Action) -> List[Tuple[State, float, float]]:
        s = (int(s[0]), int(s[1]))
        a = Action(int(a))
        t = self.cell(s)
        START = self.start
        r, c = s

        # GOAL
        if t == Cell.GOAL and a == Action.STAY:
            return [(s, 1.0, 50.0)]

        # ABANDON
        if a == Action.ABANDON:
            return [(START, 1.0, -10.0)]

        # CLIFF
        if t == Cell.CLIFF:
            return [(START, 1.0, -10.0)]

        # WL (no control)
        if t == Cell.WONDERLAND:
            valids = self._wl_valid[s]
            breaks = self._wl_break[s]
            options = len(valids) + breaks
            if options <= 0:
                return [(START, 1.0, -10.0)]
            share = 1.0 / options
            succ = []
            if breaks > 0:
                succ.append((START, share * breaks, -10.0))
            for v in valids:
                succ.append((v, share, 3.0))
            return self._merge_succ(succ)

        # otherwise only cardinal moves
        if a not in (Action.NORTH, Action.SOUTH, Action.WEST, Action.EAST):
            return []

        # time cost
        time_cost = -1.0 if t in (Cell.GRASS, Cell.START) else (-2.0 if t == Cell.SWAMP else 0.0)

        # movement distribution
        outs: List[Tuple[Tuple[int, int], float]] = []
        dirs = [Action.NORTH, Action.WEST, Action.SOUTH, Action.EAST]

        if t in (Cell.GRASS, Cell.START):
            for d in dirs:
                dr, dc = self._delta(d)
                tr, tc = r + dr, c + dc
                p = 0.75 if d == a else (0.25 / 3.0)
                outs.append(((tr, tc), p))

        elif t == Cell.SWAMP:
            for d in dirs:
                dr, dc = self._delta(d)
                tr, tc = r + dr, c + dc
                p = 0.5 if d == a else (0.25 / 3.0)
                outs.append(((tr, tc), p))
            outs.append(((r, c), 0.2))  # stuck
            outs.append((START, 0.05))  # explicit breakdown

        succ = []
        for (tr, tc), p in outs:

            # stuck
            if (tr, tc) == (r, c):
                succ.append(((r, c), p, time_cost))
                continue

            # explicit swamp breakdown
            if (tr, tc) == START and t == Cell.SWAMP and abs(p - 0.05) < 1e-12:
                succ.append((START, p, time_cost - 10.0))
                continue

            final = self._resolve_target((tr, tc))

            # OOB/CLIFF breakdown
            if final == START and (tr, tc) != self.start:
                succ.append((START, p, time_cost - 10.0))
                continue

            # entry into WL
            if self.cell(final) == Cell.WONDERLAND:
                wl = final
                valids = self._wl_valid[wl]
                breaks = self._wl_break[wl]

                forb = (r, c)  # exclude origin
                options = (len(valids) - (1 if forb in valids else 0)) + breaks
                if options <= 0:
                    succ.append((START, p, time_cost - 10.0))
                else:
                    share = p / options
                    if breaks > 0:
                        succ.append((START, share * breaks, time_cost - 10.0))
                    for v in valids:
                        if v != forb:
                            succ.append((v, share, time_cost + 3.0))
                continue

            # normal cell
            succ.append((final, p, time_cost))

        return self._merge_succ(succ)

    # fuse successor duplicates
    @staticmethod
    def _merge_succ(succ_list: List[Tuple[State, float, float]]) -> List[Tuple[State, float, float]]:
        acc_p: Dict[State, float] = {}
        acc_pr: Dict[State, float] = {}
        for ns, p, r in succ_list:
            acc_p[ns] = acc_p.get(ns, 0.0) + p
            acc_pr[ns] = acc_pr.get(ns, 0.0) + p * r
        merged = []
        for ns, p_sum in acc_p.items():
            r_bar = acc_pr[ns] / p_sum if p_sum > 0 else 0.0
            merged.append((ns, p_sum, r_bar))
        return merged

    # ----------------- cache -----------------
    def build_cache(self):
        self._precompute_wonderland()
        self.controllable_states: List[State] = []
        self.acts_by_state: Dict[State, List[Action]] = {}
        self.succ_by_sa: Dict[Tuple[int, int, int], List[Tuple[State, float, float]]] = {}

        M, N = self.grid.shape
        for i in range(M):
            for j in range(N):
                s = (i, j)
                acts = self.get_admissible_actions(s)
                if acts:
                    self.controllable_states.append(s)
                    self.acts_by_state[s] = acts
                    for a in acts:
                        self.succ_by_sa[(i, j, int(a))] = self.successors(s, a)

    # canonical get P
    def get_transition_prob(self, s: State, a: Action, ns: State) -> float:
        if not hasattr(self, "succ_by_sa"):
            self.build_cache()
        key = (s[0], s[1], int(a))
        if key in self.succ_by_sa:
            return sum(p for (sp, p, _r) in self.succ_by_sa[key] if sp == ns)
        return 0.0

    # fast O(1)
    def get_transition_prob_fast(self, s: State, a: Action, ns: State) -> float:
        key = (s[0], s[1], int(a))
        succ = self.succ_by_sa.get(key)
        if succ is None:
            return 0.0
        return sum(p for (sp, p, _r) in succ if sp == ns)

    # reward
    def stage_reward(self, s: State, a: Action, ns: State) -> float:
        pr_sum = 0.0
        p_sum = 0.0
        for sp, p, r in self.successors(s, a):
            if sp == ns:
                p_sum += p
                pr_sum += p * r
        return pr_sum / p_sum if p_sum > 0 else 0.0


class GridMdpSolver(ABC):
    @staticmethod
    @abstractmethod
    def solve(grid_mdp: GridMdp) -> tuple[ValueFunc, Policy]:
        pass
