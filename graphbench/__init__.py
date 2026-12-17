"""graphbench — reproducible cross-hardware benchmark of graph frameworks.

Benchmarks spla (OpenCL), Gunrock (CUDA/HIP) and LAGraph (CPU) on four
algorithms (bfs, sssp, pr, tc) across a set of real-world sparse graphs.

The package is pure stdlib: a bare ``git clone`` runs it with plain
``python3 -m graphbench ...`` from the repo root — no venv, no install.
"""

__version__ = "0.1.0"
