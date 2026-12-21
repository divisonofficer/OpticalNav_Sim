#!/bin/bash
# Mitsuba vs Falcor on one GPU, r136 135 deg, 640x480. Usage: bench.sh <gpu>
G=$1; cd /root/opticalnav_falcor; PY=/root/opticalnav-build/venv/bin/python
MP=$(cut -d'|' -f1 /tmp/claude-0/s/291680619947/scratchpad/pose135.txt); FT=$(cut -d'|' -f2 /tmp/claude-0/s/291680619947/scratchpad/pose135.txt)
mkdir -p out/bench
pk() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G -lms 250 > out/bench/vram_$1.txt & SP=$!; trap "kill $SP; echo \"   peak VRAM \$(sort -n out/bench/vram_$1.txt|tail -1) MiB\"" EXIT; }
mi() ( pk mi$1; M=/root/opticalnav_mi_sg/build; export OPTICALNAV_CROP_TO_RECORDED=0 OPTICALNAV_RUNTIME_SETTINGS=1 OPTICALNAV_SCENEPACK=1 OPTICALNAV_GLASS_NEE=0 OPTICALNAV_FAR_ALBEDO=0 DRJIT_OPTIX_SPLIT=1 GPU=$G OPTICALNAV_SIM_CACHE=/tmp/claude-0/s/291680619947/scratchpad/gg/cache; source /root/opticalnav-build/env.sh; export PYTHONPATH=$M/python:/root/opticalnav_rb LD_LIBRARY_PATH=$M:$M/python/mitsuba:$M/ext/drjit/drjit:$LD_LIBRARY_PATH; timeout 2400 $PY -u mi_view.py blend_LOADFIX_CAFE_BUNDANG11_08_r136 out/bench/mi_$1.npy $1 $MP 640 480 2>&1 | grep -E "^\[mitsuba\]|rror|xception|memory" )
fa() ( pk fa$2; R=$PWD/src/build/linux-gcc/bin/Release; export OPTICALNAV_NO_VBUFFER=1 OPTICALNAV_ENV_ROT=0 LD_LIBRARY_PATH=$R OPTICALNAV_FALCOR_BUILD=1 OPTICALNAV_FALCOR_PASS=OpticalNavPT VK_ICD_FILENAMES=/tmp/claude-0/s/291680619947/scratchpad/vk/nvidia_egl.json LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 OPTICALNAV_DEBUG=$2; timeout 2400 $PY -I falcor_render.py scenes/r136_falcor_bc7 out/bench/fa$2.exr $1 $FT 640 480 $G 2>&1 | grep -E "^\[falcor\]|rror|Fatal" )
echo "== GPU $G $(date +%T)"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -i $G
for d in 0 10 11; do echo "-- falcor debug $d"; fa 4,8,16,64,256 $d; done
for s in 4 8 16 64 256; do echo "-- mitsuba $s"; mi $s; done
echo "-- mitsuba ref 2048"; mi 2048
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -i $G; echo "== done $(date +%T)"
