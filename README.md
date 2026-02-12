# Reinforcement Learning Assignment 1

This repository contains solutions to four reinforcement learning problems exploring MDP formulation, Value Iteration, and Monte Carlo methods.

## 📚 Table of Contents

- [Problem 1: Pick-and-Place Robot MDP](#problem-1-pick-and-place-robot-mdp)
- [Problem 2: 2×2 Gridworld Value Iteration](#problem-2-22-gridworld-value-iteration)
- [Problem 3: 5×5 Gridworld Implementation](#problem-3-55-gridworld-implementation)
- [Problem 4: Off-Policy Monte Carlo](#problem-4-off-policy-monte-carlo)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)

---

## Problem 1: Pick-and-Place Robot MDP

### Objective
Design a reinforcement learning problem as a Markov Decision Process (MDP) for controlling a robot arm in a repetitive pick-and-place task with fast and smooth movements.

### MDP Components

#### 1. State Space (S)
The state is a continuous vector containing:

**Arm States:**
- Joint angles: θ₁, θ₂, ..., θₙ
- Joint angular velocities: θ̇₁, θ̇₂, ..., θ̇ₙ
- End-effector position: (x, y, z)
- End-effector orientation: quaternion (qw, qx, qy, qz)

**Gripper States:**
- Finger joint angles and velocities
- Gripper width
- Contact forces and sensors
- Grasp status

**Task-related States:**
- Object position and orientation
- Distance to goal
- Previous action (for smoothness calculation)

#### 2. Action Space (A)
Continuous vector for direct motor control:
- Joint torque commands: τ₁, τ₂, ..., τₙ
- OR Joint velocity commands: θ̇₁ᶜᵐᵈ, ..., θ̇ₙᶜᵐᵈ
- Gripper control: finger torques or target width

#### 3. Reward Function R(s,a,s')

```
R_total = R_task + R_time + R_smooth + R_grasp + R_safety + R_distance
```

- **Task Success:** +100 (accurate placement), +10 (successful grasp)
- **Time Penalty:** -0.1 per step (encourages fast completion)
- **Smoothness:** -λ||aₜ - aₜ₋₁||² (penalizes jerk)
- **Gripper Force:** -λ||F - F_optimal||²
- **Safety:** -50 (collision), -100 (drop), -20 (damage)
- **Distance Shaping:** -0.01 × d_goal (optional)

#### 4. Key Design Rationale
- **Fast motions:** Time penalty encourages quick task completion
- **Smooth motions:** Jerk penalty discourages abrupt control changes
- **Direct motor control:** Low-level commands enable precise trajectory control
- **Safety-aware:** Large negative penalties prevent dangerous behaviors

---

## Problem 2: 2×2 Gridworld Value Iteration

### Environment Setup

```
┌─────┬─────┐
│ s1  │ s2  │  Rewards: s1=5, s2=10
│ R=5 │ R=10│           s3=1, s4=2
├─────┼─────┤  Discount factor (γ) = 0.9
│ s3  │ s4  │  Initial policy: up for all states
│ R=1 │ R=2 │
└─────┴─────┘
```

### Manual Calculation Results

#### Iteration 1
```
V₁(s1) = 5
V₁(s2) = 10
V₁(s3) = 1
V₁(s4) = 2
```

#### Iteration 2
Using Bellman equation: V₂(s) = max_a [R(s) + γV₁(s')]

**State s1:**
- δ(s1, right) = 5 + 0.9×10 = **14** ← Maximum
- Policy: **Right**

**State s2:**
- δ(s2, up) = 10 + 0.9×10 = **19** ← Maximum
- δ(s2, right) = 10 + 0.9×10 = **19** ← Maximum
- Policy: **Up or Right**

**State s3:**
- δ(s3, up) = 1 + 0.9×5 = **5.5** ← Maximum
- Policy: **Up**

**State s4:**
- δ(s4, up) = 2 + 0.9×10 = **11** ← Maximum
- Policy: **Up**

### Key Insights
- Value propagates backward from high-reward states
- Greedy policy emerges naturally from value updates
- Convergence achieved through iterative Bellman updates

---

## Problem 3: 5×5 Gridworld Implementation

### Environment Description

```
Grid Layout (5×5):
- Terminal/Goal state: (4,4) → Reward: +10
- Grey states (obstacles): (1,2), (3,0), (0,4) → Reward: -5
- Regular states → Reward: -1
- Actions: {Right, Left, Down, Up}
- Discount factor (γ) = 0.9
- Convergence threshold (θ) = 0.05
```

### Implementation Details

Two variants of Value Iteration implemented:

#### Task 1: Standard Value Iteration
```python
# Uses two arrays: V and V_new
# Batch update: all states calculated before applying
for iteration in range(max_iterations):
    V_new = copy(V)
    for each state s:
        V_new[s] = max_a [R(s,a) + γ × V[s']]
    V = V_new
```

#### Task 2: In-Place Value Iteration
```python
# Uses single array: V
# Immediate update: values used as soon as computed
for iteration in range(max_iterations):
    for each state s:
        V[s] = max_a [R(s,a) + γ × V[s']]  # Uses latest values
```

### Performance Comparison

| Metric | Standard VI | In-Place VI | Winner |
|--------|-------------|-------------|--------|
| **Iterations to Converge** | 9 | 9 | Tie |
| **Memory Usage** | O(2\|S\|) | O(\|S\|) | ✅ In-Place (50% less) |
| **Operations** | 1,125 | 900 | ✅ In-Place (20% less) |
| **Copy Overhead** | 18 copies | 0 copies | ✅ In-Place |
| **Solution Quality** | Optimal | Optimal | Tie |

### Optimal Value Function V*
```
[[-0.43  0.63  1.81  3.12  4.58]
 [ 0.63  1.81  3.12  4.58  6.2 ]
 [ 1.81  3.12  4.58  6.2   8.  ]
 [ 3.12  4.58  6.2   8.   10.  ]
 [ 4.58  6.2   8.   10.    0.  ]]
```

### Key Findings
- Both methods converge in 9 iterations with identical solutions
- In-Place VI saves 50% memory and eliminates copy operations
- In-Place VI is preferred for production systems
- Standard VI easier for parallel implementations

---

## Problem 4: Off-Policy Monte Carlo

### Objective
Estimate value function using Off-Policy Monte Carlo with Importance Sampling on the same 5×5 Gridworld environment.

### Algorithm Overview

#### Key Concepts
- **Behavior Policy (b):** Random exploration (uniform distribution)
- **Target Policy (π):** Greedy policy (what we're learning)
- **Importance Sampling:** Weight episodes by π(a|s) / b(a|s)

#### Weighted Importance Sampling Update
```python
for each episode:
    G = 0  # Return
    W = 1  # Importance sampling weight

    for t in reversed(episode):
        G = γ × G + reward[t]
        C[s,a] += W
        Q[s,a] += (W / C[s,a]) × (G - Q[s,a])
        π[s] = argmax_a Q[s,a]  # Greedy update

        if action ≠ π[s]:
            break  # Off-policy constraint

        W = W × 4.0  # π(a|s)/b(a|s) = 1.0/0.25
```

### Training Parameters
- Episodes: 50,000
- Discount factor (γ): 0.9
- Behavior policy: Random (uniform)
- Target policy: Greedy

### Results

#### Monte Carlo Value Function
```
[[ 0.    0.63  1.81  3.12  4.58]
 [ 0.63  1.81  3.12  4.58  6.2 ]
 [ 1.81  3.12  4.58  6.2   8.  ]
 [ 3.12  4.58  6.2   8.   10.  ]
 [ 4.58  6.2   8.   10.    0.  ]]
```

#### Performance Comparison

| Metric | Monte Carlo | Value Iteration | Analysis |
|--------|-------------|-----------------|----------|
| **Time** | 6.40 sec | 0.0022 sec | VI is ~2900× faster |
| **Samples/Iterations** | 50,000 episodes | 9 iterations | MC needs ~5556× more |
| **Approach** | Sample-based | Model-based | Different paradigms |
| **Max Error** | 0.4341 | - | State (0,0) poorly visited |
| **Mean Abs Error** | 0.0174 | - | Good overall accuracy |

### Key Insights

#### Why (0,0) Has Different Value?
1. **Low visit frequency:** Only 4% chance as starting point (1/25 states)
2. **Far from goal:** 8 steps minimum (longest distance)
3. **Low success rate:** Random policy rarely reaches goal from (0,0)
4. **Sample inefficiency:** Needs 500,000+ episodes for convergence

#### Monte Carlo vs Value Iteration

**Monte Carlo Strengths:**
- ✅ No model required (works in unknown environments)
- ✅ Can learn from real interaction
- ✅ Handles large/continuous state spaces

**Monte Carlo Weaknesses:**
- ❌ Very slow (50,000 episodes vs 9 iterations)
- ❌ High variance in estimates
- ❌ Inefficient sampling (some states rarely visited)

**Value Iteration Strengths:**
- ✅ Fast convergence
- ✅ Exact optimal solution
- ✅ Updates all states equally

**Value Iteration Weaknesses:**
- ❌ Requires complete model (R, P)
- ❌ Not feasible for very large state spaces
- ❌ Can't learn from real experience

### When to Use Each?

| Scenario | Best Choice |
|----------|-------------|
| Known environment (games, simulations) | Value Iteration |
| Unknown environment (robotics, real world) | Monte Carlo |
| Small state space | Value Iteration |
| Large/continuous state space | Monte Carlo |
| Need guaranteed optimality | Value Iteration |
| Learning from interaction | Monte Carlo |

---

## Installation

### Requirements
```bash
pip install numpy matplotlib pandas
```

### Optional (for Jupyter Notebook)
```bash
pip install jupyter
```

---

## Usage

### Running the Jupyter Notebook
```bash
jupyter notebook assignment1.ipynb
```

### Running Individual Problems

#### Problem 3: Value Iteration
```python
from gridworld import GridWorld
from value_iteration import Agent, standard_value_iteration, inplace_value_iteration

# Create environment
env = GridWorld(env_size=5)

# Run Standard VI
agent_standard, iters = standard_value_iteration(env, theta=0.05, gamma=0.9)

# Run In-Place VI
agent_inplace, iters = inplace_value_iteration(env, theta=0.05, gamma=0.9)
```

#### Problem 4: Monte Carlo
```python
from gridworld import GridWorld
from mc_agent import MCAgent, train_monte_carlo

# Create environment
env = GridWorld(env_size=5)

# Train MC agent
agent_mc, training_time = train_monte_carlo(env, num_episodes=50000, gamma=0.9)
```

---

## Results

### Visualizations

The notebook includes:
1. **Value function heatmaps** for each method
2. **Optimal policy visualizations** with directional arrows
3. **Comparison plots** between Monte Carlo and Value Iteration
4. **Difference analysis** showing convergence accuracy

### Performance Tables

Detailed performance metrics comparing:
- Convergence speed
- Memory usage
- Computational complexity
- Solution quality

---

## File Structure

```
.
├── assignment1.ipynb          # Main Jupyter notebook
├── gridworld.py              # GridWorld environment class
├── value_iteration.py        # Value Iteration implementations
├── value_iteration_agent.py  # Agent class for VI
├── mc_agent.py              # Monte Carlo agent with Importance Sampling
├── main_mc.py               # Monte Carlo training script
└── README.md                # This file
```

---

## Key Takeaways

### Problem 1
- MDP formulation requires careful design of state, action, and reward spaces
- Reward shaping is crucial for learning desired behaviors
- Safety constraints prevent dangerous robot behaviors

### Problem 2
- Value Iteration systematically computes optimal values
- Bellman equation enables step-by-step convergence
- Greedy policy emerges naturally from optimal values

### Problem 3
- In-Place VI saves 50% memory with identical results
- Both variants converge equally fast
- Model-based DP is extremely efficient for small MDPs

### Problem 4
- Monte Carlo learns from experience without a model
- Importance sampling enables off-policy learning
- Sample efficiency is much lower than model-based methods
- Requires many more episodes for comparable accuracy

---

## References

- Sutton & Barto: *Reinforcement Learning: An Introduction* (2nd Edition)
- Course Lecture Notes (Lecture 3, 4)

---

## Author

Assignment completed for Reinforcement Learning course

**Date:** February 2026
