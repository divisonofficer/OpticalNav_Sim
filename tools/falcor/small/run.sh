#!/bin/bash
# small/run.sh <xml> <name>: Mitsuba reference + export + Falcor render + mean ratio (GPU $G, default 1)
set -e; cd /root/opticalnav_falcor; G=${G:-1}; N=$2; CAM="2.5 1.6 2.5 -1.5 0.9 -1.5"
PY=/root/opticalnav-build/venv/bin/python; M=/root/opticalnav_mi_sg/build; R=$PWD/src/build/linux-gcc/bin/Release
( source /root/opticalnav-build/env.sh; export CUDA_VISIBLE_DEVICES=$G PYTHONPATH=$M/python:/root/opticalnav_rb LD_LIBRARY_PATH=$M:$M/python/mitsuba:$M/ext/drjit/drjit:$LD_LIBRARY_PATH
  $PY -u export_scene.py $(realpath $1) scenes/$N 256 $CAM 640 480 2>&1 | grep -E "Error|error" || true )
cp $1 scenes/$N/scene.xml; $PY -I to_falcor.py scenes/$N scenes/${N}_falcor_rgbn rgbn > /dev/null
[ -f scenes/$N/env.exr ] && cp scenes/$N/env.exr scenes/${N}_falcor_rgbn/ || rm -f scenes/${N}_falcor_rgbn/env.exr
OPTICALNAV_ENV_ROT=0 LD_LIBRARY_PATH=$R OPTICALNAV_FALCOR_BUILD=1 OPTICALNAV_FALCOR_PASS=OpticalNavPT VK_ICD_FILENAMES=/tmp/claude-0/s/291680619947/scratchpad/vk/nvidia_egl.json LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
  $PY -I falcor_render.py scenes/${N}_falcor_rgbn out/$N.exr 256 $CAM 640 480 $G 2>&1 | grep -E "Fatal" || true
$PY -I -c "
import numpy as np; m=np.load('scenes/$N/mi_ref.npy')[...,:3].reshape(-1,3).mean(0); f=np.load('out/$N.npy')[...,:3].reshape(-1,3).mean(0)
print('$N', 'mi', m.round(4), 'falcor', f.round(4), 'ratio', (f/m).round(3))"
