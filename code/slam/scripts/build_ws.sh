#!/usr/bin/env bash
# Build FAST-LIO2 (and the Livox message stub it compiles against) in the ROS environment.
set -eo pipefail
source "$(dirname "$0")/ros_env.sh"
cd "$LIOSLAM/ws"
# FAST-LIO2's CMake asks for PythonLibs (for a plotting header nothing uses): point it at this environment's.
# This conda Python reports a static LDLIBRARY (libpython3.14.a) that the package does not ship, so name the .so.
PY_INCLUDE=$(python -c "import sysconfig; print(sysconfig.get_paths()['include'])")
PY_LIBRARY=$(python -c "import sysconfig, os; print(os.path.join(sysconfig.get_config_var('LIBDIR'), 'libpython%s.so' % sysconfig.get_config_var('LDVERSION')))")
colcon build --symlink-install --parallel-workers 2 --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$CONDA_PREFIX/bin/python" -DPYTHON_EXECUTABLE="$CONDA_PREFIX/bin/python" \
  -DPYTHON_INCLUDE_DIR="$PY_INCLUDE" -DPYTHON_LIBRARY="$PY_LIBRARY"
echo "BUILD_DONE"
