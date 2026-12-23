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
    "data": ("prepare_dataset", "Materialize the dataset (Zenodo download / dataset.zip)"),
    "detect": ("detect", "Survey this machine's hardware (read-only; suggests a host id)"),
    "doctor": ("doctor", "Capability preflight: what will `run` do on this host (read-only)"),
    "label": ("label_devices", "Set human-readable device display labels"),
    "opencl": ("discover_opencl", "Enumerate/audit the OpenCL platform-device mapping"),
    "register": ("register", "Register this machine in results/hosts.json (fingerprint-driven)"),
    "reference": ("reference", "Reference implementations and output comparison"),
    "run": ("run", "One-command pipeline: build -> register -> data -> bench"),
    "smoke": ("smoke", "Smoke bench: tiny graphs on every available cell + capability floor"),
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
        "hub": ("render_hub", "Render the site hub page (hub/index.html)"),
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
        if ns.command == "build" and (not rest or rest[0].startswith("-")):
            # Bare `build` (or `build --flag ...`) builds every tool this
            # host can build (build_all, which owns the flags); `build <tool>`
            # is a single-tool subcommand.
            module = "build_all"
        elif not rest:
            # The other groups just show their subcommand help.
            _group_parser(ns.command).print_help(sys.stderr)
            return 2
        elif rest[0] in ("-h", "--help"):
            _group_parser(ns.command).print_help(sys.stdout)
            return 0
        else:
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
