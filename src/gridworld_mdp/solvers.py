import numpy as np
from typing import List, Tuple
from mdp import GridMdp, GridMdpSolver
from structures import Policy, ValueFunc, Action, Cell
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

class ValueIteration(GridMdpSolver):
    @staticmethod
    def solve(grid_mdp: GridMdp) -> Tuple[ValueFunc, Policy]:

        grid_mdp.build_cache()  # ✅ indispensable

        M, N = grid_mdp.grid.shape
        gamma = grid_mdp.gamma
        V = np.zeros((M, N))
        Pi = np.zeros((M, N), dtype=int)

        THETA = 1e-3
        states = grid_mdp.controllable_states
        acts_by = grid_mdp.acts_by_state
        succ = grid_mdp.succ_by_sa

        # Gauss–Seidel
        while True:
            delta = 0.0
            for s in states:
                best = -1e300
                for a in acts_by[s]:
                    q = 0.0
                    for sp, p, r in succ[(s[0], s[1], int(a))]:
                        q += p * (r + gamma * V[sp])
                    if q > best:
                        best = q
                dv = abs(best - V[s])
                if dv > delta:
                    delta = dv
                V[s] = best
            if delta < THETA:
                break

        # greedy policy
        for s in states:
            acts = acts_by[s]
            best = -1e300
            best_a = acts[0]
            for a in acts:
                q = 0.0
                for sp, p, r in succ[(s[0], s[1], int(a))]:
                    q += p * (r + gamma * V[sp])
                if q > best:
                    best = q
                    best_a = a
            Pi[s] = int(best_a)

        return V, Pi




def _policy_eval_linear(grid_mdp: GridMdp, V: ValueFunc, Pi: Policy, gamma: float):
    S = grid_mdp.controllable_states
    if not S:
        return
    idx = {s: k for k, s in enumerate(S)}
    n = len(S)
    succ = grid_mdp.succ_by_sa

    rows, cols, data = [], [], []
    rhs = np.zeros(n)

    for s in S:
        i = idx[s]
        a = int(Pi[s])

        rows.append(i)
        cols.append(i)
        data.append(1.0)

        r_exp = 0.0
        shift_to_T = 0.0
        for sp, p, r in succ[(s[0], s[1], a)]:
            r_exp += p * r
            if sp in idx:
                rows.append(i)
                cols.append(idx[sp])
                data.append(-gamma * p)
            else:
                shift_to_T += p * V[sp]

        rhs[i] = r_exp + gamma * shift_to_T

    A = csr_matrix((data, (rows, cols)), shape=(n, n))
    V_S = spsolve(A, rhs)

    for s in S:
        V[s] = V_S[idx[s]]


class PolicyIteration(GridMdpSolver):
    @staticmethod
    def solve(grid_mdp: GridMdp):

        grid_mdp.build_cache()  # ✅ IMPORTANT

        M, N = grid_mdp.grid.shape
        gamma = grid_mdp.gamma

        V = np.zeros((M, N))
        Pi = np.zeros((M, N), dtype=int)

        controllables = grid_mdp.controllable_states
        acts_by = grid_mdp.acts_by_state
        succ = grid_mdp.succ_by_sa

        # init policy
        for s in controllables:
            Pi[s] = int(min(acts_by[s], key=int))

        # PI loop
        while True:
            _policy_eval_linear(grid_mdp, V, Pi, gamma)

            stable = True
            for s in controllables:
                acts = acts_by[s]
                best = -1e300
                best_a = acts[0]
                for a in acts:
                    q = 0.0
                    for sp, p, r in succ[(s[0], s[1], int(a))]:
                        q += p * (r + gamma * V[sp])
                    if q > best:
                        best = q
                        best_a = a
                if best_a != Action(Pi[s]):
                    Pi[s] = int(best_a)
                    stable = False

            if stable:
                break

        return V, Pi

