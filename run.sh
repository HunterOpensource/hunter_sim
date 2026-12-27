#!/usr/bin/env bash
set -euo pipefail

app_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$app_dir"

# A driver update leaves the previous NVIDIA module loaded until reboot.
# Select Mesa for this process while the installed NVIDIA libraries mismatch.
mesa_egl=/usr/share/glvnd/egl_vendor.d/50_mesa.json
if [[ -r /sys/module/nvidia/version && -r "$mesa_egl" ]] && command -v modinfo >/dev/null; then
    loaded_nvidia_version=$(cat /sys/module/nvidia/version)
    installed_nvidia_version=$(modinfo -F version nvidia 2>/dev/null || true)
    if [[ -n "$installed_nvidia_version" && "$loaded_nvidia_version" != "$installed_nvidia_version" ]]; then
        export LIBGL_ALWAYS_SOFTWARE=1
        export QT_XCB_GL_INTEGRATION=xcb_egl
        export __EGL_VENDOR_LIBRARY_FILENAMES="$mesa_egl"
        export __GLX_VENDOR_LIBRARY_NAME=mesa
    fi
fi

runtime_dir="$app_dir/runtime/ubuntu24.04-amd64"
if [[ -d "$runtime_dir/python" && -x /usr/bin/python3.12 && "$(uname -m)" == x86_64 ]]; then
    unset PYTHONHOME
    export PYTHONPATH="$runtime_dir/python"
    export LD_LIBRARY_PATH="$runtime_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec /usr/bin/python3.12 -B -S -m hunter_sim "$@"
fi

if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' '便携运行需要 Ubuntu 24.04 amd64 和系统 Python 3.12。其他环境可按 README.md 安装 Python 依赖。' >&2
    exit 1
fi

if [[ -r .venv/lib/libxcb-cursor.so.0 ]]; then
    export LD_LIBRARY_PATH="$app_dir/.venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec .venv/bin/python -m hunter_sim "$@"
