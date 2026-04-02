# Gridworld MDP Solver

A Python implementation of a stochastic gridworld Markov Decision Process (MDP) solved with **Value Iteration** and **Policy Iteration**.

## Overview

This project models a robot navigation problem as a **stationary Markov Decision Process** on a 2D grid.

A robot starts from a base and must reach a target location while moving through different terrain types. The environment is stochastic: the robot may fail to move exactly as intended, may get stuck, may break down, and may be affected by special teleportation cells.

The objective is to compute an **optimal policy** that maximizes the expected discounted reward.

## Problem Description

The environment is represented as an `M x N` grid. Each cell has a specific meaning:

- **START**: the robot base
- **GOAL**: the destination to reach
- **GRASS**: standard terrain with low movement cost
- **SWAMP**: more difficult terrain with higher movement cost and risk
- **WONDERLAND**: special teleportation cell
- **CLIFF**: forbidden terrain causing robot breakdown

At each state, the robot can choose among actions such as moving **NORTH**, **SOUTH**, **EAST**, **WEST**, or **ABANDON**. Once the robot reaches the goal, it can only **STAY**.

## Dynamics

The environment is **stochastic**, meaning that an intended action does not always produce the intended result.

### Grass

- Intended move succeeds with probability `0.75`
- The remaining probability is distributed across the 3 other directions
- No breakdown risk

### Swamp

- Intended move succeeds with probability `0.5`
- Other directions may occur with smaller probability
- The robot may stay in place
- The robot may break down and return to the start

### Wonderland

- Entering a wonderland cell triggers an instantaneous teleportation
- The robot is teleported uniformly to one of the adjacent cells, excluding the previous one
- Teleportation may still lead to failure if it sends the robot outside the map or into a cliff

### Cliff

- The robot cannot intentionally move into a cliff
- Reaching a cliff through stochastic dynamics causes a breakdown

### Goal

- The goal is an absorbing state through the `STAY` action

## Reward Structure

The policy aims to maximize profit under the following reward model:

- `+50` reward for staying at the goal
- negative time cost for movement
- `-10` penalty when abandoning or when the robot breaks down
- `+3` reward for passing through a wonderland when teleportation does not end in failure

## Algorithms

This project implements two classic dynamic programming methods for solving MDPs.

### Value Iteration

Value Iteration repeatedly applies the Bellman optimality update until convergence, then extracts the greedy optimal policy.

### Policy Iteration

Policy Iteration alternates between:

1. **policy evaluation**
2. **policy improvement**

In this project, policy evaluation is performed efficiently by solving a sparse linear system.

## Project Structure

```text
gridworld-mdp-solver/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   └── gridworld_mdp/
│       ├── __init__.py
│       ├── structures.py
│       ├── mdp.py
│       └── solvers.py
├── examples/
│   └── run_example.py
└── tests/
    ├── test_mdp.py
    └── test_solvers.py
```

## Files

- `structures.py`: defines the main enums and type aliases used across the project, including actions, cell types, states, policies, and value functions.
- `mdp.py`: implements the Gridworld Markov Decision Process, including transition dynamics, reward logic, admissible actions, and cached successors.
- `solvers.py`: contains the dynamic programming solvers, including Value Iteration and Policy Iteration.
- `run_example.py`: provides a minimal runnable example to test the environment and solvers on a sample grid.

## Installation

Create a virtual environment if needed, then install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the example script with:

```bash
python -m examples.run_example
```

## Expected Output

The example script should print:

- the input grid
- the value function computed by Value Iteration
- the policy computed by Value Iteration
- the value function computed by Policy Iteration
- the policy computed by Policy Iteration

## What This Project Demonstrates

This project highlights several important concepts in dynamic programming and reinforcement learning:

- Markov Decision Process modeling
- stochastic transitions
- reward design
- Bellman optimality updates
- Value Iteration
- Policy Iteration
- sparse linear policy evaluation

## Future Improvements

Possible next steps for this project include:

- visualization of the value function as a heatmap
- policy visualization with arrows
- random grid generation
- benchmark comparison between Value Iteration and Policy Iteration
- additional unit tests for transition probabilities and solver correctness

## Author

Ilias Drissi