import itertools
import os
import subprocess
import config
import argparse

GUNROCK_PATH = config.DEPS / "gunrock"
GUNROCK_BUILD = GUNROCK_PATH / "build"
GUNROCK_TARGETS = ["bfs", "sssp", "pr", "tc"]


def build(args):
    try:
        env = os.environ.copy()
        if args.cc:
            env["CC"] = args.cc
        if args.cxx:
            env["CXX"] = args.cxx
        if args.cudacxx:
            env["CUDAHOSTCXX"] = args.cudacxx

        # Gunrock v2.x ("essentials") requires exactly one backend to be ON.
        if args.backend == "nvidia":
            backend_flags = ["-DESSENTIALS_NVIDIA_BACKEND=ON",
                             "-DESSENTIALS_AMD_BACKEND=OFF"]
            arch_flag = f"-DCMAKE_CUDA_ARCHITECTURES={args.arch}"
        else:
            backend_flags = ["-DESSENTIALS_AMD_BACKEND=ON",
                             "-DESSENTIALS_NVIDIA_BACKEND=OFF"]
            arch_flag = f"-DCMAKE_HIP_ARCHITECTURES={args.arch}"

        # Unit tests: gunrock defaults to ON for NVIDIA, OFF for AMD.
        if args.tests:
            backend_flags.append(
                f"-DESSENTIALS_BUILD_TESTS={'ON' if args.tests == 'on' else 'OFF'}")

        print(f"Build gunrock ({args.backend} backend) inside {GUNROCK_PATH} directory")
        print(f"Using env: CC={env.get('CC')} CXX={env.get('CXX')} CUDAHOSTCXX={env.get('CUDAHOSTCXX')}")
        subprocess.check_call(["cmake", str(GUNROCK_PATH), "-B", str(GUNROCK_BUILD),
                               *backend_flags, arch_flag, *args.extra_cmake],
                              env=env)
        subprocess.check_call(["cmake", "--build", str(GUNROCK_BUILD)] +
                              list(itertools.chain(*[["-t", t] for t in GUNROCK_TARGETS])) +
                              ["-j", str(args.j)])
    except subprocess.CalledProcessError as error:
        print("Failed to build gunrock. Error:", error)
        return 1

    print("Done!")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--j", default=4, help="Number of threads used to build")
    parser.add_argument("--backend", default="nvidia", choices=["nvidia", "amd"],
                        help="GPU backend to build for (nvidia=CUDA, amd=HIP)")
    parser.add_argument("--arch", default="70",
                        help="Target architecture. NVIDIA: compute cap e.g. 70 (V100), 80 (A100). "
                             "AMD: gfx target e.g. gfx90a, gfx90c, gfx942")
    parser.add_argument("--cc", default=None, help="Path to CC compiler")
    parser.add_argument("--cxx", default=None, help="Path to CXX compiler")
    parser.add_argument("--cudacxx", default=None, help="Path to CUDAHOSTCXX compiler")
    parser.add_argument("--tests", default=None, choices=["on", "off"],
                        help="Build unit tests (gunrock default: on for nvidia, off for amd)")
    parser.add_argument("--extra-cmake", nargs="*", default=[],
                        help="Extra cmake -D flags. NOTE: values starting with '-' "
                             "must use the '=' form, e.g. --extra-cmake=-DFOO=bar")
    args = parser.parse_args()
    return build(args)


if __name__ == '__main__':
    exit(main())
