#!/usr/bin/env bash
# Comprehensive hardware survey for benchmark hosts.
# Prints a structured, grep-friendly report to stdout.
set +e
echo "=== HOST: $(hostname) ==="
echo "--- OS ---"
uname -a
grep -E "^(PRETTY_NAME|VERSION)=" /etc/os-release 2>/dev/null | head -2
echo "--- CPU ---"
lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\):|Thread|Core|Socket|MHz|Architecture|Flags" | sed 's/Flags.*/Flags: <see cpuinfo>/'
echo "CPU flags (avx/avx2/fma/bmi):"
grep -m1 -oE "avx512[a-z_]*|avx2|avx|fma|bmi2|bmi1" /proc/cpuinfo 2>/dev/null | sort -u | tr '\n' ' '; echo
echo "--- RAM ---"
free -h | head -2
echo "--- GPU (lspci) ---"
lspci 2>/dev/null | grep -iE "vga|3d|display" || echo "(lspci unavailable)"
echo "--- NVIDIA ---"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv 2>/dev/null
else
  echo "(no nvidia-smi)"
fi
echo "--- AMD / ROCm ---"
if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi --showproductname --showmeminfo vram 2>/dev/null | head -20
elif ls -d /opt/rocm* >/dev/null 2>&1; then
  echo "ROCm present: $(ls -d /opt/rocm* 2>/dev/null | tr '\n' ' ')"
else
  echo "(no ROCm)"
fi
echo "--- OpenCL (clinfo -l) ---"
if command -v clinfo >/dev/null 2>&1; then
  clinfo -l 2>/dev/null
else
  echo "(no clinfo)"
fi
echo "--- PoCL ---"
if command -v pocl-info >/dev/null 2>&1; then
  pocl-info 2>/dev/null | head -5
else
  echo "(no pocl-info)"
fi
echo "--- Toolchain ---"
printf "gcc:   "; gcc --version 2>/dev/null | head -1 || echo "(none)"
printf "g++:   "; g++ --version 2>/dev/null | head -1 || echo "(none)"
printf "clang: "; clang --version 2>/dev/null | head -1 || echo "(none)"
printf "cmake: "; cmake --version 2>/dev/null | head -1 || echo "(none)"
printf "ninja: "; ninja --version 2>/dev/null || echo "(none)"
printf "nvcc:  "; nvcc --version 2>/dev/null | grep "release" || echo "(none)"
echo "--- Disk (/home) ---"
df -h /home 2>/dev/null | tail -1
echo "=== END $(hostname) ==="
