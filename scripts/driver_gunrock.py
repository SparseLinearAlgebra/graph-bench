import subprocess
import driver
import config
import dataset

__all__ = [
    "DriverGunrock"
]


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
    """

    def __init__(self):
        super().__init__()
        self.exec_dir = config.DEPS / "gunrock" / "build" / "bin"
        self.bfs = "bfs"
        self.sssp = "sssp"
        self.pr = "pr"
        self.tc = "tc"

    def name(self):
        return "gunrock"

    def _run(self, exe, graph, source_vertex=None, num_iterations=10):
        """Invoke the gunrock example num_iterations+1 times and collect times."""
        times = []
        for _ in range(num_iterations + 1):
            cmd = [str(self.exec_dir / exe),
                   f"--market={graph.path()}",
                   f"--num_runs=1"]
            if source_vertex is not None:
                cmd.append(f"--src={source_vertex}")
            output = subprocess.check_output(cmd)
            times.append(self._parse_time(output))
        return driver.ExecutionResult(times[0], times[1:])

    def run_bfs(self, graph: dataset.Graph, source_vertex, num_iterations) -> driver.ExecutionResult:
        return self._run(self.bfs, graph, source_vertex, num_iterations)

    def run_sssp(self, graph: dataset.Graph, source_vertex, num_iterations) -> driver.ExecutionResult:
        return self._run(self.sssp, graph, source_vertex, num_iterations)

    def run_pr(self, graph: dataset.Graph, num_iterations) -> driver.ExecutionResult:
        return self._run(self.pr, graph, None, num_iterations)

    def run_tc(self, graph: dataset.Graph, num_iterations) -> driver.ExecutionResult:
        return self._run(self.tc, graph, None, num_iterations)

    @staticmethod
    def _parse_time(output):
        for line in output.decode("ASCII").replace("\r", "").split("\n"):
            if line.startswith("GPU Elapsed Time"):
                # e.g. "GPU Elapsed Time : 12.34 (ms)"
                return float(line.split(":")[1].split("(")[0].strip())
        raise ValueError("Could not parse 'GPU Elapsed Time' from gunrock output")
