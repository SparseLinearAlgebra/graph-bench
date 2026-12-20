"""LAGraph driver: invokes the benchmark demos in build_git/src/benchmark/."""

import os
import pathlib
import subprocess
import tempfile

from . import config, dataset, driver

__all__ = ["DriverLaGraph"]

LaGRAPH_PATH = config.DEPS / "lagraph" / "build_git"


class DriverLaGraph(driver.Driver):
    """
    LaGraph library driver

    Use `BENCH_DRIVER_LAGRAPH` env variable to specify custom path to lagraph driver
    """

    def __init__(self, lagraph_build_root: pathlib.Path = LaGRAPH_PATH):
        super().__init__()
        self.exec_dir = lagraph_build_root / "src" / "benchmark"
        self.lagraph_bfs = "bfs_demo" + config.EXECUTABLE_EXT
        self.lagraph_sssp = "sssp_demo" + config.EXECUTABLE_EXT
        self.lagraph_pr = "gappagerank_demo" + config.EXECUTABLE_EXT
        self.lagraph_tc = "tc_demo" + config.EXECUTABLE_EXT

        try:
            self.exec_dir = pathlib.Path(os.environ["BENCH_DRIVER_LAGRAPH"])
            print("Set lagraph exec dir to:", self.exec_dir)
        except KeyError:
            pass

    def name(self) -> str:
        return "lagraph"

    def run_bfs(
        self, graph: dataset.Graph, source_vertex, num_iterations
    ) -> driver.ExecutionResult:
        with TemporarySourcesFile([source_vertex + 1] * num_iterations) as sources_file:
            output = subprocess.check_output(
                [str(self.exec_dir / self.lagraph_bfs), graph.path(), sources_file.name],
                timeout=self.params.get("timeout"),
            )
            return DriverLaGraph._parse_output(output, "parent only", 9, "warmup", 4)

    def run_sssp(
        self, graph: dataset.Graph, source_vertex, num_iterations
    ) -> driver.ExecutionResult:
        with TemporarySourcesFile([source_vertex + 1] * num_iterations) as sources_file:
            output = subprocess.check_output(
                [str(self.exec_dir / self.lagraph_sssp), graph.path(), sources_file.name],
                timeout=self.params.get("timeout"),
            )
            return DriverLaGraph._parse_output(output, "sssp", 8)

    def run_pr(self, graph: dataset.Graph, num_iterations) -> driver.ExecutionResult:
        output = subprocess.check_output(
            [str(self.exec_dir / self.lagraph_pr), graph.path()], timeout=self.params.get("timeout")
        )
        return DriverLaGraph._parse_output(output, "trial:", 3)

    def run_tc(self, graph: dataset.Graph, num_iterations) -> driver.ExecutionResult:
        output = subprocess.check_output(
            [str(self.exec_dir / self.lagraph_tc), graph.path()], timeout=self.params.get("timeout")
        )
        return DriverLaGraph._parse_output(output, "trial ", 2, "nthreads: ", 3)

    @staticmethod
    def _parse_output(
        output: bytes,
        trial_line_start: str,
        trial_line_token: int,
        warmup_line_start: str | None = None,
        warmup_line_token: int | None = None,
    ):
        time_factor = 1000
        lines = output.decode("ASCII").split("\n")
        trials = []
        for trial_line in lines_startswith(lines, trial_line_start):
            trials.append(float(tokenize(trial_line)[trial_line_token]) * time_factor)
        warmup: float = 0
        if warmup_line_start is not None:
            # Callers pass warmup_line_start and warmup_line_token together.
            warmup = (
                float(tokenize(lines_startswith(lines, warmup_line_start)[0])[warmup_line_token])  # type: ignore[index]
                * time_factor
            )
        return driver.ExecutionResult(warmup, trials)


def lines_startswith(lines: list[str], token) -> list[str]:
    return list(filter(lambda s: s.startswith(token), lines))


def tokenize(line: str) -> list[str]:
    return list(filter(lambda x: x, line.split(" ")))


class TemporarySourcesFile:
    def __init__(self, sources: list[int]):
        self.sources = sources

    def __enter__(self):
        # mkstemp: a unique, atomically created file in the system temp dir.
        # The old name (sources_<time.ctime()>_.mtx) contained ':' -- illegal
        # in Windows file names -- and lived in the CWD.
        fd, self.name = tempfile.mkstemp(suffix=".mtx", prefix="lagraph_sources_")
        with os.fdopen(fd, "wb") as sources_file:
            sources_file.write(make_sources_content(self.sources))
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        os.remove(self.name)


def make_sources_content(sources: list[int]):
    n = len(sources)
    # Rebinds the list param to its serialized form; kept as-is (callers rely
    # on the returned content only).
    sources = "\n".join(map(str, sources))  # type: ignore[assignment]

    return f"""
%%MatrixMarket matrix array real general
%-------------------------------------------------------------------------------
% Temporary sources file
%-------------------------------------------------------------------------------
{n} 1
{sources}
""".encode("ascii")
