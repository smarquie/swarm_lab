# INVALID: not the saturating model

These runs were produced with scripts/topology/run_topology_sat.py without TOPO_PARAMS set, so run_topology.py loaded
runs/learning_gpt/lean-r0-fit/params.json. That file has no K, so the saturation factor was 1: these are runs of the
additive (lean) model, duplicating runs/topology/main. Found 5 Dec 2026 when the one-type swarms reproduced the
additive model's Qwen lock-in. The runner now defaults to the sat parameters and stops if K is missing.
Kept for the record; do not use.
