# OpticalNavPT (Falcor 렌더 백엔드)

## 개요

Falcor(FalcorComp 기반, BSD-3) 위에 만든 OpticalNavPT 렌더 패스다.
- Mitsuba BSDF(pplastic, roughconductor(Beckmann), conductor, dielectric, diffuse, blendbsdf, twosided)를 편광 없이
  RGBN(R, G, B, NIR) 4채널 한 패스로 이식했다 (`OpticalNavPT/OpticalNavPT.rt.slang`).
- Cycles 절차 텍스처 노드(noise/fbm, math, mix, ramp, brick, bump 등)를 셰이더에서 직접 계산한다
  (`OpticalNavPT/CyclesNodes.slang`. Cycles SVM에서 옮긴 부분은 Apache 2.0, Perlin noise는 OSL BSD-3).
- 패스 뼈대는 Falcor의 MinimalPathTracer(NVIDIA BSD-3 헤더 유지).

폴더:
- `OpticalNavPT/`: 렌더 패스 소스 (Falcor `Source/RenderPasses/OpticalNavPT/`에 넣는다)
- `tools/`: 장면 변환, 렌더 스크립트
- `falcor_changed/`: Falcor 원본에서 고친 파일 (FILES.md 참고)

## Falcor 저장소

- remote: https://github.com/juhyeonkim95/FalcorComp.git (branch master)
- commit: f1876d231b4d0bf125f306a175fc3d35df8a6bdc (로컬 master = origin/master, 우리 수정은 커밋 안 된 작업 트리 변경)

## 빌드 (3090 로컬 디스크에서)

```
cd /root/opticalnav_falcor/src
PATH=$PWD/tools/.packman/cmake/bin:$PWD/tools/.packman/ninja:$PATH
cmake --build build/linux-gcc --config Release -j 32 --target OpticalNavPT
```

- 소스 빌드가 필요한 이유: Python API(wheel)로는 직접 만든 패스에 장면을 붙일 수 없다.
- 의존성은 packman으로 받았고, USD/미디어 관련은 빼서 줄였다.
- `OpticalNavPT/`를 `Source/RenderPasses/`에 넣고 `Source/RenderPasses/CMakeLists.txt`에
  `add_subdirectory(OpticalNavPT)`를 추가한다 (`falcor_changed/Source/RenderPasses/CMakeLists.txt`).

## 실행 환경

- python: `/root/opticalnav-build/venv/bin/python -I` (py3.10)
- 환경 변수:
  - `LD_LIBRARY_PATH=<build>/bin/Release` (`/root/opticalnav_falcor/src/build/linux-gcc/bin/Release`)
  - `OPTICALNAV_FALCOR_BUILD=1` (소스 빌드의 `falcor` 모듈 사용, 없으면 wheel `falcorcomp`)
  - `OPTICALNAV_FALCOR_PASS=OpticalNavPT` (없으면 Falcor 기본 PathTracer)
  - `VK_ICD_FILENAMES=<json>`: `libEGL_nvidia.so.0`을 가리키는 ICD json. 컨테이너에 NVIDIA Vulkan ICD가 등록돼 있지 않고,
    libGLX는 headless에서 실패한다.
  - `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6` (conda의 libstdc++는 너무 오래됨)
- GPU는 명시적으로 넘긴다 (falcor_render.py 마지막 인자, 기본 4). GPU 0은 다른 사용자 것이다.
- `OPTICALNAV_DEBUG=1|2|3|4`: 카메라 첫 히트에서 lobe0 반사율, lobe1 반사율, blend weight, 법선을 보여준다.
- 기타: `OPTICALNAV_CLAMP` (RGB clamp indirect, NIR은 clamp 안 함), `OPTICALNAV_FALCOR_BUDGET` (초 단위 등시간 렌더),
  `OPTICALNAV_FALCOR_NO_GLASS` (유리 메시 제외).

## 장면 변환 흐름

1. `tools/export_scene.py <scene> <export dir>`: Mitsuba 장면(렌더 서버가 로드한 그대로) → `geometry.npz`, `scene.json`,
   `tex/*.npy`, `scene.xml`, `env.exr`. Mitsuba 빌드의 `OPTICALNAV_*` 환경이 필요하다.
2. `tools/to_falcor.py <export dir> <out dir> rgbn`: Falcor 장면 데이터 → `falcor_scene.json`, `ply/`, `tex/`,
   `onmat.f32` (재질마다 float4 12줄), `ctprog.f32` (노드 프로그램), `ctramps.f32` (ramp 표).
   `lights_nir.f32` (분석 광원별 NIR 세기)는 장면 로드 때 `tools/opticalnav.pyscene`이 쓴다.
3. `tools/falcor_render.py <scene dir> <out.exr> <spp> [ox oy oz tx ty tz] [w h] [gpu]`.
   `opticalnav.pyscene`은 `/root/opticalnav_falcor/opticalnav.pyscene` 경로로 불린다 (스크립트에 고정).

주의할 점:
- assimp PLY 리더가 r136 메시 #172에서 segfault → 그 메시는 OBJ로 써 둔다 (`ply/<i>.obj`가 있으면 pyscene이 OBJ를 씀).
- 서버의 camera_to_world z축은 뒤쪽을 향한다: target = pos - c2w[:,2].
- `mi.traverse`는 공유 BSDF를 처음 나온 shape 아래에만 나열한다 → export_scene.py는 BSDF마다 따로 traverse한다.

## 되는 것

- BUNDANG11_08 r136 장면 변환 (메시 446개, instancer 26개, 텍스처 97개, 면 11.39M).
- RGBN 한 패스 렌더.
- 절차 노드를 셰이더에서 계산: 카운터 albedo (0.046, 0.044, 0.040), Mitsuba는 (0.045, 0.043, 0.0395).

## 안 되는 것 / 미확인

- 밝기가 Mitsuba보다 약 2배인 문제 미해결, 재검증 전. 후보 원인은 export_scene.py / opticalnav.pyscene에서 고쳤지만
  다시 돌려 보지 않았다:
  - (a) 내보낸 env map이 서버의 빈(all-ones) 자리표시 이미지였음 → 이제 environment.data × scale을 env.exr로 씀.
  - (b) 램프 그룹 emitter(light_rgb_lamp, 서버 uniform 0)가 켜져 있었음 → 이제 건너뜀.
  - (c) bandscale emission을 스칼라 uniform으로 읽었음 → 이제 nested × rgb.
- NIR active flash 미추가.
- 유리와 그림자 광선: 비교 렌더에서는 유리창을 뺐다 (Mitsuba 규칙은 path_nocaustics.cpp의 glass_shadow).
  현재 OpticalNavPT의 shadow any-hit는 dielectric 재질에서 IgnoreHit(통과, Fresnel 손실 없음)하므로 이 동작은 다시 확인할 것.
- Mueller 편광 BSDF 시작 안 함.
- 이미지 텍스처 노드, attr 노드는 상수 (0.5 / 0).
- Falcor 패스의 최대 경로 깊이 미검증 (falcor_render.py는 maxBounces 9를 넘김).

## 속도

RTX 3090, r136 135° 뷰, 640×480, 256 spp, RGBN, 편광 없음:

| 렌더러 | 시간 |
|---|---|
| Falcor, 노드 프로그램 없음 | 약 1.9 s |
| Falcor, 노드 프로그램 있음 | 약 7.4 s |
| Mitsuba (max_depth 10, procedural on) | 약 7.7 s |

아직 공정한 비교가 아니다: 노드 없는 Falcor는 `OPTICALNAV_PROCEDURAL=0` Mitsuba와 비교해야 하고, rr_depth, max_depth,
far_albedo, 유리 처리를 맞춰야 한다. 밝기가 맞기 전에는 화질 비교도 무효다.
