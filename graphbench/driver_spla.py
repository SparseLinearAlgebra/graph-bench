"""spla driver: invokes the algorithm examples in deps/spla/build/.

Data contract: spla benchmarks the UNDIRECTED CLOSURE for every algorithm
(``--undirected=1``), matching gunrock/lagraph's ``.conv`` input (which is the
undirected closure). On symmetric-banner graphs this is a no-op (the loader
auto-expands the stored half); on general/directed-banner graphs it adds the
reverse arcs so all three tools measure the same graph. It is unconditional --
the benchmark's data contract, not a user option.
"""

import os
import pathlib
import subprocess

from . import config, dataset, driver

__all__ = ["DriverSpla"]


class DriverSpla(driver.Driver):
    """
    SPLA library driver.

    Use `BENCH_DRIVER_SPLA` env variable to specify custom path to spla driver
    """

    def __init__(self):
        super().__init__()
        self.exec_dir = config.DEPS / "spla" / "build"
        self.spla_bfs = "bfs" + config.EXECUTABLE_EXT
        self.spla_sssp = "sssp" + config.EXECUTABLE_EXT
        self.spla_pr = "pr" + config.EXECUTABLE_EXT
        self.spla_tc = "tc" + config.EXECUTABLE_EXT
        # Undirected closure for every algo (the benchmark's data contract; see
        # the module docstring). Always 1 -- not a user option.
        self.undirected = 1
        self.run_cpu = False

        try:
            self.exec_dir = pathlib.Path(os.environ["BENCH_DRIVER_SPLA"])
            print("Set spla exec dir to:", self.exec_dir)
        except KeyError:
            pass

    def name(self) -> str:
        return "spla"

    def run_bfs(
        self, graph: dataset.Graph, source_vertex, num_iterations
    ) -> driver.ExecutionResult:
        output = subprocess.check_output(
            [
                str(self.exec_dir / self.spla_bfs),
                f"--mtxpath={graph.path_original()}",
                f"--niters={num_iterations}",
                f"--source={source_vertex}",
                f"--run-cpu={self.run_cpu}",
                f"--undirected={self.undirected}",
                self._get_platform(),
                self._get_device(),
            ],
            timeout=self.params.get("timeout"),
        )
        return DriverSpla._parse_output(output)

    def run_sssp(
        self, graph: dataset.Graph, source_vertex, num_iterations
    ) -> driver.ExecutionResult:
        output = subprocess.check_output(
            [
                str(self.exec_dir / self.spla_sssp),
                f"--mtxpath={graph.path_original()}",
                f"--niters={num_iterations}",
                f"--source={source_vertex}",
                f"--run-cpu={self.run_cpu}",
                f"--undirected={self.undirected}",
                self._get_platform(),
                self._get_device(),
            ],
            timeout=self.params.get("timeout"),
        )
        return DriverSpla._parse_output(output)

    def run_pr(self, graph: dataset.Graph, num_iterations) -> driver.ExecutionResult:
        output = subprocess.check_output(
            [
                str(self.exec_dir / self.spla_pr),
                f"--mtxpath={graph.path_original()}",
                f"--run-cpu={self.run_cpu}",
                f"--niters={num_iterations}",
                f"--undirected={self.undirected}",
                self._get_platform(),
                self._get_device(),
            ],
            timeout=self.params.get("timeout"),
        )
        return DriverSpla._parse_output(output)

    def run_tc(self, graph: dataset.Graph, num_iterations) -> driver.ExecutionResult:
        output = subprocess.check_output(
            [
                str(self.exec_dir / self.spla_tc),
                f"--mtxpath={graph.path_original()}",
                f"--run-cpu={self.run_cpu}",
                f"--niters={num_iterations}",
                f"--undirected={self.undirected}",
                self._get_platform(),
                self._get_device(),
            ],
            timeout=self.params.get("timeout"),
        )
        return DriverSpla._parse_output(output)

    @staticmethod
    def _parse_output(output):
        """Parse the `env:` accelerator line and the `gpu(ms):` timing line.

        The examples print one value per --niters: the first is the warm-up
        (kernel load/compile), the rest are the timed iterations, followed by
        a trailing comma. At least 3 values (1 warm-up + 2 timed) are needed
        for a meaningful stdev, i.e. --num-iterations >= 3.

        The examples also print an `env:` line naming the accelerator actually
        used. On a CPU fallback (no accelerator available - a stale OpenCL
        index, or a mid-run ICD failure after the pre-run mapping check) it
        reads `env: none`, and the `gpu(ms):` timings are then CPU timings
        mislabeled as GPU; we refuse to parse them so the bench loop records
        an error cell. An absent `env:` line (older builds) is tolerated.
        """
        lines = output.decode("ASCII").replace("\r", "").split("\n")
        for line in lines:
            if line.startswith("env:"):
                if line.split(":", 1)[1].strip() == "none":
                    raise ValueError(
                        "spla ran on CPU fallback (env: none); no accelerator available"
                    )
                break
        for line in reversed(lines):
            if line.startswith("gpu(ms):"):
                vals = [float(v) for v in line.split(":", 1)[1].split(",") if v.strip()]
                if len(vals) < 3:
                    raise ValueError(
                        f"spla reported only {len(vals)} gpu timing value(s); "
                        f"need at least 3 (1 warm-up + 2 timed) - "
                        f"use --num-iterations >= 3"
                    )
                return driver.ExecutionResult(vals[0], vals[1:])
        raise ValueError("no 'gpu(ms):' line in spla output")

    def _get_platform(self):
        return f"--platform={self.params['platform']}"

    def _get_device(self):
        return f"--device={self.params['device']}"
