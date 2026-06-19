# MemEvolve-Exp

This repository is an experimental fork of MemEvolve / Flash-Searcher for the SAI assessment.

It contains the reproduced Flash-Searcher + EvolveLab evaluation setup and two new memory-evolution ideas implemented as runnable memory providers.

## What Is Included

### 1. Reproduction Setup

Main code is under:

```text
Flash-Searcher-main/
```

Useful runner:

```text
Flash-Searcher-main/run_xbench_three_memories_resumable.py
```

Environment template:

```text
Flash-Searcher-main/experiment.env.example
```

The runner supports resumable xBench experiments with configurable providers, task indices, step limits, timeout, output directory, and storage reset behavior.

### 2. Sample-Routed Hybrid Memory

Branch name:

```text
feature/sample-routed-hybrid-memory
```

Provider name:

```text
sample_routed_hybrid_memory
```

Core file:

```text
Flash-Searcher-main/EvolveLab/providers/sample_routed_hybrid_memory_provider.py
```

Idea: use a MoE-style sample router. For each task, the router extracts task features and dynamically selects a small mixture of memory roles:

```text
episodic -> agent_kb
procedural -> dynamic_cheatsheet
semantic/tool -> cerebra_fusion_memory
```

The goal is to avoid using one fixed memory system for all tasks and avoid blindly concatenating every memory.

### 3. Contrastive Memory Evolution

Branch name:

```text
feature/contrastive-memory-evolution
```

Provider name:

```text
contrastive_memory_evolution
```

Core file:

```text
Flash-Searcher-main/EvolveLab/providers/contrastive_memory_evolution_provider.py
```

Idea: successful trajectories generate reusable memories, while failed trajectories are used only as negative boundaries. Failure cases do not provide factual knowledge directly; they restrict when a successful memory should be applied.

Each retrieved memory is organized as:

```text
Do: what to do
Use when: when the strategy applies
Use with caution: when the strategy may fail
Negative boundary checks: wrong patterns to avoid
```

## Registration

Both new providers are registered in:

```text
Flash-Searcher-main/EvolveLab/memory_types.py
Flash-Searcher-main/EvolveLab/config.py
```

## Quick Start

Install dependencies following the original MemEvolve / Flash-Searcher setup, then create `.env` from:

```bash
cp Flash-Searcher-main/experiment.env.example Flash-Searcher-main/.env
```

Run a small xBench test:

```bash
cd Flash-Searcher-main

PROVIDERS=sample_routed_hybrid_memory \
TASK_INDICES=1-5 \
MAX_STEPS=40 \
TASK_TIMEOUT=900 \
OUTPUT_DIR=xbench_routed_output \
RUNS_DIR=runs/xbench_routed \
OUTPUT_SUFFIX=_max40 \
python3 run_xbench_three_memories_resumable.py
```

```bash
cd Flash-Searcher-main

PROVIDERS=contrastive_memory_evolution \
TASK_INDICES=1-5 \
MAX_STEPS=40 \
TASK_TIMEOUT=900 \
OUTPUT_DIR=xbench_contrastive_output \
RUNS_DIR=runs/xbench_contrastive \
OUTPUT_SUFFIX=_max40 \
python3 run_xbench_three_memories_resumable.py
```

## Preliminary Results

Small-scale xBench observations:

```text
sample_routed_hybrid_memory
- tasks 1-5: 5/5
- tasks 16-18: 2/3

contrastive_memory_evolution
- tasks 1-5: 5/5
- tasks 16-18: 1/3
- task 16 after negative-boundary update: 1/1
```

These are preliminary experiments, not a full benchmark.

## Safety Notes

Do not commit:

```text
.env
runs/
xbench_*_output/
storage/
trajectory html files
decrypted benchmark data
```

The `.gitignore` is configured to exclude local outputs, model caches, benchmark checkouts, and sensitive environment files.

