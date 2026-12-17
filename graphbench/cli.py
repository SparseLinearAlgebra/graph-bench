"""Command-line facade for the graphbench pipeline.

Every subcommand mirrors one of the original ``scripts/*.py`` entry points
1:1 (same flags, same defaults). Subcommand modules are imported lazily at
dispatch time so the base CLI stays stdlib-only: e.g. ``render figures``
pulls in matplotlib only when it is actually invoked.
"""

import argparse
import importlib
import sys

# Direct commands: name -> (module, help).
_COMMANDS = {
    "bench": ("benchmark", "Run benchmarks on this host (appends to runs.jsonl)"),
    "collect": ("collect", "Survey this host and register it in results/hosts.json"),
    "convert": ("convert", "Convert dataset .mtx graphs to .conv (needs built spla)"),
    "data": ("prepare_dataset", "Materialize the dataset from dataset.zip"),
    "label": ("label_devices", "Set human-readable device display labels"),
    "opencl": ("discover_opencl", "Enumerate/audit the OpenCL platform-device mapping"),
    "reference": ("reference", "Reference implementations and output comparison"),
    "summarize": ("summarize_results", "Print a markdown summary of results/runs.jsonl"),
    "synth": ("gen_smoke_graphs", "Generate small synthetic smoke-test graphs"),
    "validate": ("validate", "Validate results/hosts.json and results/runs.jsonl"),
    "verify": ("verify", "Run correctness self-checks for a host/device/tool"),
    "merge": ("merge", "Merge a per-host working file into the canonical results"),
}

# Grouped commands: group -> subcommand -> (module, help).
_GROUPS = {
    "build": {
        "gunrock": ("build_gunrock", "Build Gunrock (CUDA/HIP)"),
        "lagraph": ("build_lagraph", "Build LAGraph + SuiteSparse:GraphBLAS"),
        "spla": ("build_spla", "Build spla (OpenCL)"),
    },
    "render": {
        "dashboard": ("render_dashboard", "Render dashboard/index.html"),
        "figures": ("render_figures", "Render static publication figures (needs matplotlib)"),
    },
}


def _root_parser() -> argparse.ArgumentParser:
    """Root parser, used for help output and top-level command recognition."""
    parser = argparse.ArgumentParser(
        prog="graphbench",
        description=(
            "Reproducible cross-hardware benchmark of graph frameworks "
            "(spla/OpenCL, gunrock/CUDA-HIP, LAGraph/CPU)."
        ),
    )
    # add_help=False: the subcommand modules own their own --help (full flag
    # listings); these stubs only recognize the command name for dispatch.
    sub = parser.add_subparsers(dest="command", metavar="command")
    for name in sorted(_COMMANDS):
        sub.add_parser(
            name, help=_COMMANDS[name][1], description=_COMMANDS[name][1], add_help=False
        )
    for name in sorted(_GROUPS):
        subs = _GROUPS[name]
        sub.add_parser(
            name,
            help=" | ".join(f"{s} — {h}" for s, (_, h) in sorted(subs.items())),
            description=f"graphbench {name} subcommands",
            add_help=False,
        )
    return parser


def _group_parser(group: str) -> argparse.ArgumentParser:
    """Parser listing a group's subcommands, for help output."""
    parser = argparse.ArgumentParser(
        prog=f"graphbench {group}",
        description=f"graphbench {group} subcommands",
    )
    sub = parser.add_subparsers(dest="subcommand", metavar="subcommand")
    for name in sorted(_GROUPS[group]):
        sub.add_parser(
            name, help=_GROUPS[group][name][1], description=_GROUPS[group][name][1], add_help=False
        )
    return parser


def main(argv=None) -> int:
    """Dispatch to a subcommand module. Returns a process exit code."""
    if argv is None:
        argv = sys.argv[1:]
    ns, rest = _root_parser().parse_known_args(argv)
    if ns.command is None:
        _root_parser().print_help(sys.stderr)
        return 2
    if ns.command in _GROUPS:
        if not rest or rest[0] in ("-h", "--help"):
            _group_parser(ns.command).print_help(sys.stdout if rest else sys.stderr)
            return 0 if rest else 2
        sub = rest[0]
        if sub not in _GROUPS[ns.command]:
            print(f"graphbench {ns.command}: unknown subcommand '{sub}'", file=sys.stderr)
            return 2
        module, _ = _GROUPS[ns.command][sub]
        rest = rest[1:]
    else:
        module, _ = _COMMANDS[ns.command]
    fn = importlib.import_module(f"graphbench.{module}").main
    rc = fn(rest)
    return rc if isinstance(rc, int) else 0
