#!/bin/bash
set -eu
mkdir -p "$ABP_HOME/instances"
ln -sfn /opt/abp/tools "$ABP_HOME/tools"
ln -sfn /game "$ABP_HOME/runtime"
exec xvfb-run -a -s "-screen 0 ${ISAAC_XVFB_SCREEN:-640x480x24} -nolisten tcp -noreset" "$@"
