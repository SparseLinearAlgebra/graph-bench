"""Gunrock driver: invokes the per-backend build's algorithm examples."""

import os
import subprocess
import tempfile

from . import config, dataset, driver

__all__ = ["DriverGunrock"]


class DriverGunrock(driver.Driver):
    """
    Gunrock v2.x ("essentials") driver.

    Note: the v2.x examples use a different CLI than v1.x:
      * graph file is passed via ``--market`` (was ``--graph-file``)
      * runs count is ``--num_runs`` (was ``--num-runs``)
      * ``--undirected`` / ``--graph-type`` / ``--device`` were removed
      * only the *last* run's time is printed as ``GPU Elapsed Time : X (ms)``

    Because only one time is printed per invocation, we collect samples by
    invoking the executable repeatedly (first invocation = warm-up).

    Gunrock is built per vendor backend into separate build dirs:
      * ``build-nvidia`` (CUDA backend, NVIDIA GPUs)
      * ``build-amd``    (HIP backend, AMD GPUs)
    The driver picks the dir by the ``backend`` argument; benchmark.py selects
    the backend from the device vendor in results/hosts.json.
    """

    def __init__(self, backend="nvidia"):
        super().__init__()
        if backend not in ("nvidia", "amd"):
            raise ValueError(f"Unsupported gunrock backend: {backend}")
        self.backend = backend
        self.exec_dir = config.DEPS / "gunrock" / f"build-{backend}" / "bin"
        self.bfs = "bfs" + config.EXECUTABLE_EXT
        self.sssp = "sssp" + config.EXECUTABLE_EXT
        self.pr = "pr" + config.EXECUTABLE_EXT
        self.tc = "tc" + config.EXECUTABLE_EXT

    def name(self):
        return "gunrock"

    def _run(self, exe, graph, source_vertex=None, num_iterations=10, extra_args=None):
        """Invoke the gunrock example num_iterations+1 times and collect times."""
        times = []
        tmp = self._symmetric_mtx(graph)
        try:
            for _ in range(num_iterations + 1):
                # NOTE: no --num_runs: the tc example has its own minimal
                # parameters_t that does not register it (passing it throws
                # cxxopts::option_not_exists_exception -> SIGABRT). The shared
                # parameters_t used by bfs/sssp/pr defaults to num_runs=1,
                # which is what we want (the driver loops for timing).
                cmd = [str(self.exec_dir / exe), f"--market={tmp}"]
                if source_vertex is not None:
                    cmd.append(f"--src={source_vertex}")
                if extra_args:
                    cmd.extend(extra_args)
                output = subprocess.check_output(cmd, timeout=self.params.get("timeout"))
                times.append(self._parse_time(output))
        finally:
            os.unlink(tmp)
        return driver.ExecutionResult(times[0], times[1:])

    @staticmethod
    def _symmetric_mtx(graph):
        """Convert the undirected .conv (general storage, both directions listed)
        into a proper symmetric MTX (upper triangle only) in a temp file.

        gunrock v2.x needs this for two reasons:
          * util::is_market() only accepts .mtx/.mmio file extensions
            (anything else prints usage and exits 0)
          * tc/mst examples require the `symmetric` banner (they check
            properties.symmetric); the mm loader mirrors upper-triangle
            entries, reproducing the same undirected graph

        Streaming two-pass (count, then write): keeping the entries in a
        Python list OOM'd on mycielskian19 (451M tuples ~= 50GB of Python
        objects on a 57GB host).
        """
        path = graph.path()
        fd, tmp = tempfile.mkstemp(suffix=".mtx", prefix=f"gunrock_{graph.id}_")
        os.close(fd)

        def scan():
            """Yield (is_dims, i_str, j_str, weight_str) per data line of the .conv.

            The first non-comment line is the dims line (rows cols nnz);
            every later line is an edge (i j [w]).
            """
            first = True
            with open(path) as f:
                for line in f:
                    if line.startswith("%") or not line.strip():
                        continue
                    parts = line.split()
                    if first:
                        first = False
                        yield True, parts[0], parts[1], ""
                    elif len(parts) >= 2:
                        yield False, parts[0], parts[1], parts[2] if len(parts) > 2 else "1"

        dims = None
        count = 0
        for is_dims, i, j, _w in scan():
            if is_dims:
                dims = (i, j)
            elif int(i) < int(j):
                count += 1

        with open(tmp, "w") as f:
            # real (not pattern): preserve edge weights so sssp solves the
            # same weighted problem as spla/lagraph. The mm loader mirrors
            # upper-triangle entries, reproducing the undirected graph.
            f.write("%%MatrixMarket matrix coordinate real symmetric\n")
            f.write(f"{dims[0]} {dims[1]} {count}\n")  # type: ignore[index]  # dims set by the header line
            for is_dims, i, j, w in scan():
                if not is_dims and int(i) < int(j):
                    f.write(f"{i} {j} {w}\n")
        return tmp

    def run_bfs(
        self, graph: dataset.Graph, source_vertex, num_iterations
    ) -> driver.ExecutionResult:
        return self._run(self.bfs, graph, source_vertex, num_iterations)

    def run_sssp(
        self, graph: dataset.Graph, source_vertex, num_iterations
    ) -> driver.ExecutionResult:
        return self._run(self.sssp, graph, source_vertex, num_iterations)

    def run_pr(self, graph: dataset.Graph, num_iterations) -> driver.ExecutionResult:
        return self._run(self.pr, graph, None, num_iterations)

    def run_tc(self, graph: dataset.Graph, num_iterations) -> driver.ExecutionResult:
        # --reduce makes tc::run also sum the per-vertex counts into a single
        # total. NOTE: that total is 3x the TRUE triangle count (each triangle
        # is counted at all 3 of its vertices), so it does NOT match what
        # spla/lagraph report -- compare tc across tools per-vertex instead
        # (`graphbench reference compare tc`). Without --reduce the total
        # stays 0.
        return self._run(self.tc, graph, None, num_iterations, extra_args=["--reduce"])

    @staticmethod
    def _parse_time(output):
        for line in output.decode("ASCII").replace("\r", "").split("\n"):
            if line.startswith("GPU Elapsed Time"):
                # e.g. "GPU Elapsed Time : 12.34 (ms)"
                return float(line.split(":")[1].split("(")[0].strip())
        raise ValueError("Could not parse 'GPU Elapsed Time' from gunrock output")
