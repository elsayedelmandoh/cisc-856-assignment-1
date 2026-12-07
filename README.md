# CISC 856 Assignment 1: Implementing and Analyzing a Basic RL Algorithm

Elsayed Elmandouh - 20596379 - CISC 856 Assignment 1 - Reinforcement Learning - Queen's University

## Table of Contents

- [Overview](#overview)
- [Setup](#setup)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Results](#results)
- [Author](#author)

---

## Overview

This project implements a 5x5 GridWorld Markov decision process (MDP) solved using three approaches:

- **Linear system solver**: closed-form solution for deterministic case
- **Value iteration**: iterative Bellman optimality algorithm
- **Policy iteration**: alternating evaluation and improvement

### Problem parameters

| Parameter | Value |
|-----------|-------|
| Grid size | 5x5 |
| Goal | Cell 14 (+5.0) |
| Dangers | Cells 2, 18, 21 (-5.0) |
| Blocked | Cells 6, 7, 11, 12 |
| Discount factors | 0.75, 0.95 |
| Noise levels | 0.0, 0.2 |

---

## Setup

```bash
# clone repository
git clone https://github.com/elsayedelmandoh/cisc-856-assignment-1
cd cisc-856-assignment-1

# create environment
conda create -n cisc856 python=3.12 -y
conda activate cisc856

# install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
# run main program
python main.py
```

---

## Project structure

```
cisc-856-assignment-1/
├── main.py                # main execution
├── README.md              
├── requirements.txt       # dependencies
├── .env.example           # configuration
├── .gitignore             
├── src/
│   ├── utils/
│   │   ├── gridworld.py   # mdp class
│   │   ├── helpers.py     # vi/pi algorithms
│   │   └── actions.py     # action definitions
│   └── config/
│       └── settings.py    # config loader
├── notebooks/
│   └── 01-assignment-1-code-snippet.ipynb
└── docs/
    ├── 01-assignment/     # assignment
    ├── 02-results/        # visualizations
    └── 03-deliverables/
        └── 01-report.md
```

---

## Results

### Convergence summary

| Algorithm | Configuration | Iterations |
|-----------|---------------|------------|
| Linear solver | γ=0.95, noise=0.0 | 1 |
| Linear solver | γ=0.75, noise=0.0 | 1 |
| Value iteration | γ=0.95, noise=0.0 | 12 |
| Value iteration | γ=0.75, noise=0.0 | 12 |
| Value iteration | γ=0.95, noise=0.2 | 15 |
| Value iteration | γ=0.75, noise=0.2 | 7 |
| Policy iteration | γ=0.95, noise=0.0 | 10 |

### Value iteration output (γ=0.95, noise=0.0)

```
  3.15   2.99  -5.00   4.51   4.75
  3.32   ----   ----   4.75   5.00
  3.49   ----   ----   5.00   goal
  3.68   3.87   4.07  -5.00   5.00
  3.49  -5.00   4.29   4.51   4.75
```

### Visualizations

![Linear solver γ=0.95](docs/02-results/linear_solver_gamma0.95_noise0.0.png)
![Linear solver γ=0.75](docs/02-results/linear_solver_gamma0.75_noise0.0.png)

![Value iteration γ=0.95 noise=0.0](docs/02-results/vi_gamma0.95_noise0.0.png)
![Value iteration γ=0.95 noise=0.2](docs/02-results/vi_gamma0.95_noise0.2.png)

![Value iteration γ=0.75 noise=0.0](docs/02-results/vi_gamma0.75_noise0.0.png)
![Value iteration γ=0.75 noise=0.2](docs/02-results/vi_gamma0.75_noise0.2.png)

![Policy iteration](docs/02-results/pi_gamma0.95_noise0.0.png)
![Optimal policy](docs/02-results/optimal_policy_gamma0.95.png)

## Author

Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
