# VisionSIM 학습 노트

조사일: 2026-12-15. 읽은 것과 표기는 다음과 같습니다.

- **문서(latest)**: https://visionsim.readthedocs.io/en/latest/ 의 내비게이션이 가리키는 57쪽을 모두 확인했습니다(모두 HTTP 200). 본문은 같은 쪽의 원본(`docs/source/**/*.rst`)으로 읽었습니다. 배포된 HTML과 원본이 같은 내용인지는 몇 쪽(thermal, dvs, CLI 레퍼런스)을 대조해 확인했습니다.
- **`sections/simulation.html`과 `sections/emulation.html`**: 일반 fetch에서 목차만 보이는 이유는 원본 자체가 목차(toctree)뿐인 쪽이기 때문입니다. 가져오기에 실패한 것이 아닙니다. 하위 쪽(blender/*, sensors/*)은 모두 읽었습니다.
- **코드**: https://github.com/WISION-Lab/visionsim 의 커밋 `3f027ba`(2026-12-10)를 읽었습니다. 기본값은 이 커밋의 코드에서 옮겼습니다. 코드 링크는 `GH/…` = `https://github.com/WISION-Lab/visionsim/blob/3f027ba/…`로 줄여 씁니다.
- **API 레퍼런스(apidocs/*)**: 코드의 docstring을 자동으로 뽑은 쪽입니다. HTML 대신 해당 소스 파일을 읽었습니다.
- **프로젝트 페이지** https://wision-lab.github.io/visionsim/ 와 **논문** https://arxiv.org/html/2611.08368v1 (CoRL 2026)은 문서가 비워 둔 곳을 채울 때만 썼습니다.
- **출처 꼬리표**: 각 주장 뒤에 붙입니다.
  - **[문서]**: readthedocs와 그 원본.
  - **[코드]**: 커밋 `3f027ba`.
  - **[논문만]**: 논문에는 있으나 공개 문서와 코드에서 찾지 못한 것. 이런 주장은 공개 코드로 재현된다고 가정하면 안 됩니다.
  - **읽지 못함**: 접근하지 못했거나 찾지 못한 것.
- 문서, 코드, 논문이 서로 다른 곳은 합치지 않고 차이를 그대로 적었습니다.

---

## 1. 한 줄 요약

VisionSIM은 Blender(주로 Cycles)를 RPC 서버로 띄워 잡음 없는 정답 프레임과 픽셀 단위 주석을 렌더합니다. 그 결과를 필요하면 RIFE로 고속 프레임까지 보간한 뒤, 센서별 물리 측정 모델(RGB, 단일광자, 이벤트, iToF, IMU, 열화상)에 통과시켜 원시 측정을 만드는 Python 프레임워크입니다. 라이선스는 GPL-3.0-or-later입니다.
출처: https://visionsim.readthedocs.io/en/latest/ , https://visionsim.readthedocs.io/en/latest/license.html , https://arxiv.org/html/2611.08368v1 (§3)

---

## 2. 구조

### 2.1 Blender RPC 렌더 서버

- **서버 구조**: Blender 런타임 안에 최소한의 의존성(rpyc)을 주입해 Blender 자체를 서버로 돌립니다. `bpy`의 기능을 RPC로 노출하고, 장면 설정, 카메라 이동, 렌더 요청을 받습니다 [문서].
- **포트와 탐색**: 띄운 서버마다 TCP 포트를 하나 예약하고, 클라이언트는 그 포트로 직접 붙습니다. 준비 여부도 그 포트에서 확인합니다. 따로 띄운 서버는 UDP 브로드캐스트를 듣는 rpyc registry로 찾습니다(`BlenderServer.discover`, `BlenderClient.auto_connect`). UDP 18811 포트는 이 탐색에만 필요합니다 [문서, changelog].
- **장애 처리**: 서버는 로그와 예외를 스스로 처리합니다. 예기치 않게 죽어도 데이터셋이 깨지지 않게 하고 프로세스 자원을 회수한다고 적혀 있습니다 [문서].
- **클래스**:
  - `BlenderService`(서버 쪽 API, `exposed_*` 메서드 44개).
  - `BlenderClient`(하나).
  - `BlenderClients`(여러 개, 같은 호출을 모든 서버에 뿌림).
  - `BlenderClients.pool`(multiprocessing Pool 비슷한 객체. map/imap/starmap에 클라이언트가 첫 인자로 주입됨) [문서, 코드].
- **확장**: `BlenderService`를 상속해 `bpy`를 직접 쓰는 메서드를 추가합니다. `spawn(service="pkg.mod:Class")`나 `"/abs/path/service.py:Class"`로 띄웁니다. 파일 형식이 권장입니다. 점 경로는 Blender 안에서 패키지 `__init__`을 실행하기 때문입니다 [문서].
- **Blender 요구 버전**:
  - Blender ≥ 3.6(그 아래는 RuntimeError).
  - Python 3.10+.
  - `visionsim post-install`로 Blender 자체 Python에 의존성을 설치. Blender 버전마다 다시 실행해야 합니다.
  - 렌더 장치 기본값은 `optix`. `cuda`, `cpu`, `metal`도 받습니다 [문서].

출처: https://visionsim.readthedocs.io/en/latest/sections/blender/architecture.html , https://visionsim.readthedocs.io/en/latest/sections/blender/rendering.html , https://visionsim.readthedocs.io/en/latest/tutorials/extending.html , https://visionsim.readthedocs.io/en/latest/installation.html , https://visionsim.readthedocs.io/en/latest/sections/blender/troubleshooting.html , https://visionsim.readthedocs.io/en/latest/changelog.html , GH/visionsim/simulate/blender.py

### 2.2 정답 렌더와 센서 에뮬레이션의 분리

- **두 층**: 핵심 설계는 두 층을 떼어 놓은 것입니다.
  - 세계 시뮬레이션 층: Blender 렌더, 주석, 열 해석, 보간.
  - 센서 에뮬레이션 층: 측정 모델.
- **장점**: 한 번 렌더한 시퀀스를 어떤 센서 모델에도 다시 넣을 수 있고, 센서 매개변수를 바꿔도 다시 렌더할 필요가 없습니다 [논문 §3].
- **중간 표현**: 두 층 사이는 파일(데이터셋 디렉터리 + `transforms.db`/`transforms.json`)로 연결됩니다. 그래서 층을 따로, 순서를 바꿔, 또는 실제 영상(예: XVFI 고속 영상)을 에뮬레이션 층에 바로 넣어 쓸 수 있습니다 [논문 §S.1, §5 "dataset migration"].
- **한계(논문이 직접 적음)**: 중간 표현(예: dToF용 깊이와 알베도)을 거치기 때문에 부피 효과와 고차 빛 수송을 센서 쪽에서 직접 다룰 수 없습니다. 광선 추적 기반이라 회절 같은 파동 효과도 어렵습니다 [논문 §8].

출처: https://arxiv.org/html/2611.08368v1 (§3, §5, §8, §S.1)

### 2.3 분산 실행

- **로컬 병렬**: `BlenderClients.spawn(jobs=N)`은 한 장면을 N개 Blender 프로세스로 나눠 렌더합니다. `BlenderClients.pool(N)`은 여러 장면을 동시에 렌더합니다. 진행 표시는 `PoolProgress`를 쓰며, `apply_async`로 작업을 넣은 뒤 반드시 `PoolProgress.wait()`를 불러야 합니다. 안 그러면 주 프로세스가 끝나며 자식을 죽입니다 [문서].
- **작업 수 제한**: 실제 작업 수는 보통 GPU VRAM이 제한합니다. `RenderConfig.autoscale=True`와 `max_job_vram`을 주면 VRAM에 맞춰 작업 수를 자동으로 정합니다 [문서, 코드].
- **클러스터**: 대규모 데이터셋에는 Docker 이미지 + HTCondor로 수천 개 CPU 코어와 수백 개 GPU를 썼다고 합니다 [논문 §S.2.2].

출처: https://visionsim.readthedocs.io/en/latest/sections/blender/rendering.html , GH/visionsim/simulate/config.py , https://arxiv.org/html/2611.08368v1 (§S.2.2)

### 2.4 키프레임 리매핑 (keyframe stretching)

- **문제**: Blender 키프레임은 상대 시간이 아니라 프레임 번호에 묶여 있습니다. 30 fps로 만든 애니메이션을 120 fps로 렌더하면 4배 빨리 지나갑니다 [문서].
- **해법**: `--config.keyframe-multiplier k`(기본 1.0). 모든 fcurve의 키프레임 x좌표와 좌우 핸들을 `x·k + shift`로 옮기고, `frame_start`/`frame_end`도 늘립니다. 끝 프레임은 배타적으로 바꿔 늘린 뒤 다시 포함으로 돌립니다. 모션 블러 셔터(`motion_blur_shutter`)는 k로 나눕니다. 회전 키는 오일러 필터처럼 짧은 쪽으로 돌도록 보정합니다(`_make_rotations_compatible`). Blender 프레임 한계(1,048,574)를 넘으면 오류이고, 두 번 늘리기는 지원하지 않습니다 [코드: `exposed_move_keyframes`].
- **물리 엔진과의 관계**: 논문은 이 기법 덕에 Blender의 물리(Bullet 강체, 천, 유체 등)를 키프레임으로 구운 뒤 임의 프레임률로 다시 샘플할 수 있다고 설명합니다 [논문 §S.2.3–S.2.4]. 5절도 보세요.

출처: https://visionsim.readthedocs.io/en/latest/sections/blender/keyframing.html , GH/visionsim/simulate/blender.py (`exposed_move_keyframes`), https://arxiv.org/html/2611.08368v1 (§S.2.3, §S.2.4)

### 2.5 보간과 프레임률 정하기

- **전략**: 장면마다 고유 프레임률(native frame rate)까지만 렌더하고, 나머지는 영상 보간으로 채웁니다(render-then-interpolate) [문서, 논문 §S.2.7].
- **프레임 보간**: RIFE(ECCV 2022)만 지원합니다. CLI `interpolate.dataset --n`은 2의 거듭제곱만 받습니다(기본 2). M개 프레임을 N배 보간하면 NM−N+1개가 됩니다(예: 201프레임 32배 = 6,401). 데이터는 이미지 파일이어야 하고, 단일 카메라 데이터셋만 포즈까지 보간합니다 [문서, 코드].
- **포즈 보간**: 문서와 코드가 다릅니다.
  - 문서: "위치는 선형, 회전은 구면 보간".
  - 코드(`interpolate_poses`): 위치는 3차 B-spline(`make_interp_spline`, k=3), 회전은 scipy `RotationSpline` [코드].
- **얼마나 촘촘히 렌더할지**: lego 장면을 400 fps로 보간한 예에서는 최소 50 fps로 렌더해야 아티팩트가 안 보였습니다. 다른 장면을 6,400 fps까지 보간한 실험에서는 약 200 fps에서 꺾이고, 그 장면의 고유 프레임률은 200–400 fps였습니다. 문서의 경고는 "보간은 1,000→10,000 fps를 잇는 것이지 10→100 fps가 아니다"입니다 [문서].
- **HDR 입력**: 논문은 톤 매핑되지 않은 HDR 영상에서는 RIFE나 FILM이 믿을 만하게 동작하지 않는다고 적습니다. 그런 경우 모든 프레임을 렌더하거나, 깊이·내부 매개변수·포즈로 픽셀을 재투영하라고 제안합니다(시차 때문에 띠 모양 구멍이 생김) [논문만 §S.2.7].
- **`blender.optimize-rate`**: 키프레임 배율 k를 자동으로 찾습니다.
  - 원리: 광류 크기가 1/k에 비례한다고 보고, 단순화한 뉴턴 탐색을 합니다.
  - 매 반복: 장면 해상도의 `resolution-percentage`%로, 광류만 켜고, 1 spp, 디노이즈와 미리보기 없이 렌더합니다. 광류 크기를 `100/percentage`배로 키우고, t-digest로 `percentile` 값을 구합니다. `|p − target| ≤ tolerance`이면 멈춥니다.
  - 갱신식(논문 S8): `K_{i+1} = K_i + α^i K_i·clip(V̂_q(K_i)/V_target − 1, [a,b])`.
  - 기본값: `--resolution-percentage 10`, `--percentile 95.0`, `--target 1.0`(전체 해상도 픽셀), `--tolerance 0.1`, `--init-k 5.0`, `--max-iterations 15`, `--max-scale-factor 15.0`, `--scale-decay 0.95`, `--stall-tolerance 0.05`, `--max-depth`/`--debug-path` 미설정 [문서, 코드].
  - 논문 예: classroom 장면에서 K0=5 → K1=30(과도) → K2=11.2로 목표 1 px에 맞았습니다 [논문 §S.2.7].

출처: https://visionsim.readthedocs.io/en/latest/sections/interpolation.html , https://visionsim.readthedocs.io/en/latest/quick-start.html , https://visionsim.readthedocs.io/en/latest/sections/blender/optimize-rate.html , GH/visionsim/cli/interpolate.py , GH/visionsim/interpolate/pose.py , GH/visionsim/cli/blender.py , https://arxiv.org/html/2611.08368v1 (§S.2.7)

---

## 3. 정답(ground truth) 모달리티

### 3.1 한눈에 보기

모든 보조 출력은 Blender 컴포지터에 노드를 추가해 File Output으로 씁니다. 대부분 OpenEXR이고, 기본 코덱은 `DWAA`입니다. `hdr.rst`는 DWAA를 손실 압축으로 분류합니다(무손실은 `ZIP`, `PIZ` 등). 출력마다 별도 디렉터리와 그 안의 `transforms.db`가 생깁니다. 파일은 `0000/000.png`처럼 폴더당 1,000개로 나뉩니다(`ITEMS_PER_SUBFOLDER=1000`). `previews/<종류>/`에 색칠한 PNG가 함께 나옵니다(기본 켜짐, `--config.no-previews`로 모두 끔) [문서, 코드].

| 출력 (`--config.include-*`) | Blender pass / 방법 | 내용과 단위 | 파일 (기본) |
|---|---|---|---|
| frames (기본 켜짐) | Render Layers "Image" → Composite | 블러·잡음 없는 RGB. 기본 PNG 8비트 sRGB. HDR은 `--config.frames.file-format OPEN_EXR --config.frames.bit-depth 32`(선형) 또는 `HDR`(Radiance, 32비트, RGB만) | PNG, RGB, 8비트 (`exr_codec` DWAA) |
| composites | 컴포지터 그룹 출력 | 사용자가 만든 컴포지팅 결과. 형식 기본값은 .blend를 따름 | .blend 설정 |
| depths | `use_pass_z` "Depth" | Blender 장면 단위(Properties > Scene > Units)의 Z-buffer. 원근 카메라는 시선 축 Z, 어안은 카메라 중심에서의 유클리드 거리. 하늘은 Cycles 센티널 값(코드는 1e10 이상을 무효로 봄) | EXR 1채널(Blender ≥4.3. 이전 RGB), 32비트 |
| normals | `use_pass_normal` + "Normal Debug" 노드 그룹 | 단위 벡터, **카메라 좌표계**(+X 오른쪽, +Y 위, +Z 카메라 쪽 = OpenGL/Blender) | EXR RGB, 32비트 |
| flows | `use_pass_vector` "Vector" | 정방향 광류를 RG, 역방향을 BA에 담음(픽셀) | EXR RGBA, 32비트 |
| segmentations | `use_pass_object_index` (IndexOB / Blender 5: "Object Index") | 물체 id. 배경 0, 물체마다 1부터(섞어서 배정, seed 1234). id→이름 표 `segmentations/indices.json` | EXR 1채널(≥4.3), 32비트 |
| materials | `use_pass_material_index` (IndexMA / "Material Index") | 재질 id, 같은 방식. `materials/indices.json` | EXR 1채널, 32비트 |
| diffuse-pass | Cycles: Diffuse Direct/Indirect/Color. EEVEE: Diffuse Light/Color | 선형 빛. `diffuse/direct`, `diffuse/indirect`, `diffuse/color` | EXR RGB 32비트. direct/indirect는 기본 디노이즈(Cycles만) |
| specular-pass | Cycles: Glossy Direct/Indirect/Color. EEVEE: Specular Light/Color | `specular/direct`, `specular/indirect`, `specular/color` | 같음 |
| points | `use_pass_position` "Position" | 월드 좌표 (X, Y, Z) 포인트 맵(VGGT식, DUSt3R식 카메라 기준 아님) | EXR RGB, 32비트 |
| thermal | Cycles 조도 bake → 열 해석 → AOV "temperature" + 두 번째 Cycles 렌더 | `temperature/` 켈빈, `thermal_radiance/` 회색체 복사휘도 | EXR, ZIP, 32비트 |
| (항상) 카메라 | `camera_info`, `camera_extrinsics` | 프레임별 내부·외부 매개변수 | `transforms.db` |

출처: https://visionsim.readthedocs.io/en/latest/sections/blender/groundtruths.html , https://visionsim.readthedocs.io/en/latest/tutorials/hdr.html , https://visionsim.readthedocs.io/en/latest/tutorials/light-passes.html , https://visionsim.readthedocs.io/en/latest/tutorials/fisheye.html , GH/visionsim/simulate/config.py , GH/visionsim/simulate/blender.py (`exposed_include_*`, `_include_ids`)

### 3.2 항목별 메모

- **frames(HDR)**:
  - RGB 프레임은 Blender 제약 때문에 **항상 렌더해야** 합니다. 필요 없으면 `max_samples=1`로 비용을 줄이라고 합니다.
  - HDR은 프레임과 컴포지트에만 해당합니다. EXR 기본 코덱 DWAA는 손실이고, 보관용은 `ZIP`/`PIZ`를 권합니다.
  - 예: attic 장면 410번 프레임은 채광창이 약 1.8, 처마 밑 구석이 약 1e-4입니다.
  - 미리보기 톤 매핑은 `transforms.tonemap-frames`(`hdr_quantile` 기본 0.01)로 합니다 [문서, 코드].
- **depth**:
  - 모션 블러나 피사계 심도와 함께 쓰지 말라고 합니다.
  - `--config.depths.preview`는 프레임마다 따로 정규화하므로 깜박입니다. 시퀀스 전체 범위로 칠하려면 `transforms.colorize-depths`(기본 cmap `turbo`, quantile 0.01)를 씁니다.
  - 원근 깊이를 거리로 바꾸는 `perspective_depth_to_range`와, 역투영 함수 `fisheye_depth_to_points`, `perspective_depth_to_points`가 `visionsim.camera`에 있습니다 [문서].
- **normals**: Blender의 Normal pass는 월드 좌표입니다. 컴포지터에 행렬 곱 노드가 없어서, 내적 노드 3개와 Combine XYZ로 카메라 회전행렬을 곱합니다. 행렬의 행은 driver로 매 프레임 갱신합니다. 미리보기는 [-1,1]을 [0,255] RGB로 바꿉니다 [문서, 코드].
- **flows(어떻게 계산하나)**:
  - Blender Cycles의 Vector(motion) pass를 그대로 저장합니다(정방향 RG, 역방향 BA).
  - Blender가 다음·이전 프레임의 장면 상태를 미리 알아야 하므로, 카메라 궤적을 **키프레임으로 먼저 정해** 두어야 합니다. 렌더 루프 안에서 카메라를 한 장씩 옮기면 광류가 나오지 않습니다.
  - 카메라와 그 부모에 애니메이션이 없으면 "camera will be static" 로그와 함께 광류가 0입니다.
  - 모션 블러가 켜져 있으면 `RuntimeError: Cannot compute optical flow if motion blur is enabled.`
  - 미리보기(`FlowDebug`)는 극좌표 (θ, r)를 HSV로 칠합니다(색상=θ, 채도=정규화한 r). `--config.flows.direction`(기본 `forward`)은 미리보기에만 쓰입니다 [문서, 코드].
- **segments / materials**:
  - Cycles 전용입니다(다른 엔진이면 경고 후 건너뜀).
  - 인스턴스나 배열 모디파이어로 만든 물체는 같은 id를 받습니다.
  - 미리보기 색은 `len(bpy.data.objects)`로 정규화합니다. 초기화 뒤에 물체를 더하면 색이 겹칠 수 있습니다.
  - 재질 미리보기는 노멀로 음영을 넣습니다(`shade=True`) [문서, 코드].
- **points**:
  - 월드 좌표이고 카메라 모델과 무관합니다.
  - EEVEE + Blender < 4.2에서는 지원하지 않습니다.
  - 미리보기는 각 좌표의 소수부 절댓값을 RGB로 씁니다.
  - 논문은 깊이 + 내부 매개변수 + 포즈로 사후 계산하는 식 `X_c=(u−c_x)Z/f_x`, `Y_c=(v−c_y)Z/f_y`도 줍니다 [문서, 코드, 논문 §S.2.6].
- **direct/indirect diffuse/specular**:
  - 조명 pass는 더하고, color pass는 곱하면 원래 영상이 됩니다: `(direct + indirect) × color`(diffuse와 glossy 각각) 후 합산.
  - EEVEE는 direct/indirect를 나누지 않아 `diffuse/light`, `specular/light`를 씁니다.
  - transmission, volume, emission, environment pass는 **아직 출력하지 않습니다**. 유리나 부피가 많은 장면은 Blender에서 손으로 합성해야 합니다.
  - 디스크를 프레임보다 몇 배 많이 씁니다 [문서].
- **albedo / specular tint**: 프로젝트 페이지의 "Albedo(base colour)"와 "Specular(tint)"는 각각 위의 `diffuse/color`와 `specular/color`(Cycles Glossy Color)입니다. 페이지 소스의 영상 파일 이름이 `layer-diffuse-color.mp4`, `layer-specular-color.mp4`입니다. 별도의 albedo AOV는 없습니다 [코드: site/index.html, 문서].
- **temperature(열 시뮬레이션 방법)**:
  - 순서:
    1. Cycles로 각 표면 샘플의 입사 조도와 가시광 알베도를 bake합니다(`bake-samples` 1024, `irradiance-texture-size` 512).
    2. 흡수 열을 `조도 × (1 − albedo) × irradiance-scale`로 근사합니다.
    3. 표면 샘플 점들(정점 또는 열 아틀라스 텍셀)에 robust point-cloud Laplacian(Sharp & Crane 2020, `robust_laplacian`)을 세우고 열전도를 적분합니다. 고정된 295 K 주변 기준과의 복사 교환을 포함합니다.
    4. 마지막 온도장을 각 카메라 포즈에서 AOV로 렌더합니다 [문서].
  - **대류 없음**: 문서는 "공기 대류를 모델링하지 않는다"고 적고, 코드도 `sim_convection=False`(CONVECTION_COEFF 0)입니다. 논문의 식(S4–S7)에는 대류항 h_c가 있습니다. 공개 코드에서는 꺼져 있다고 보면 됩니다 [문서, 코드, 논문].
  - **이산화(논문)**: 복사는 T_amb에 대해 선형화(4σεT_amb³)합니다. 그래서 시스템 행렬이 일정하고, 암시적 backward Euler로 한 스텝에 희소 선형 해 하나를 풉니다. 행렬은 한 번 인수분해하고 CG로 warm start합니다. 닫힌 물체는 Poisson-disk 내부 점(256광선 패리티 다수결)을 더해 부피 확산을 근사합니다 [논문 §S.2.5.2. 내부 점 부분은 문서에 없음].
  - **근사가 놓치는 것**: 가시광 색은 적외선 흡수율이 아닙니다. 근접 기반 결합이라 실제로 떨어져 있는 표면끼리도 열을 주고받습니다. 조도는 diffuse pass에서 읽으므로 반사(specular) 에너지를 흡수로 잘못 셀 수 있습니다(광택면 과대평가) [문서, 논문 §S.2.5.2 "Scope"].
  - **출력**:
    - `temperature/`: 켈빈 EXR. Blender ≥4.3이면 1채널, 그 전에는 같은 값 RGB.
    - `previews/temperature/`: inferno PNG. 1–99 백분위 범위를 씁니다.
    - `thermal_radiance/`: 두 번째 Cycles 렌더. 회색체 방출 `ε σ T⁴`(exitance 등가 크기. W/(m²·sr)로 읽으려면 Lambertian 1/π를 곱해야 함)와 주변 열복사의 반사를 담습니다. 분광적으로 평탄하고, 특정 IR 카메라 대역으로 보정된 값이 아닙니다. 유리는 불투명입니다.
    - 논문은 방출을 카메라 분광 응답으로 적분한 `U(T)`(Sakuma–Hattori)로 적습니다. 문서와 코드는 σT⁴입니다 [문서, 논문 §S.5.4.1].
  - **열 반사 형태**: 할당 파일의 `specular_fraction_ir`와 `roughness_ir`(MULTI_GGX). 반사 총량은 `1 − emissivity`입니다. 할당이 없으면 확산 반사입니다 [문서].
  - **매개변수 기본값**(`--config.thermal.*`) [문서, 코드 `ThermalConfig`]:

    | 매개변수 | 기본값 | 적용 |
    |---|---|---|
    | `mode` | `STATIC` (`TRANSIENT` 선택) | 둘 다 |
    | `simulation-start-frame`, `simulation-end-frame` | `None`(장면 범위) | TRANSIENT |
    | `substeps-per-frame` | 1 | TRANSIENT |
    | `laplacian-update-every-steps` | 1 | TRANSIENT |
    | `irradiance-bake-mode` | `EVERY_N_FRAMES` (`ONCE`, `EVERY_STEP`) | TRANSIENT |
    | `irradiance-bake-every-n-frames` | 1 | TRANSIENT |
    | `radiance` / `preview` | True / True | 둘 다 |
    | `cache-root` | None(`<scene>.blend.heatsim`) | 둘 다 |
    | `assignments` | None | 둘 다 |
    | `exr-codec` / `bit-depth` | `ZIP` / 32 | 둘 다 |
    | `initial-temperature-K` | 295.0 | 둘 다 |
    | `thermal-diffusivity-mm2-s` | 0.17 | 둘 다 |
    | `density-kg-m3` | 1330.0 | 둘 다 |
    | `specific-heat-J-kgK` | 880.0 | 둘 다 |
    | `emissivity` | 0.9 | 둘 다 |
    | `irradiance-scale` | 1.0 | 둘 다 |
    | `sim-time-s` | 1.0 | STATIC |
    | `timestep-s` | 0.05 | STATIC |
    | `bake-samples` | 1024 (적응 샘플링 끔) | 둘 다 |
    | `irradiance-texture-size` | 512 | 둘 다 |
    | `device` | `cuda` (없으면 cpu) | 둘 다 |
    | `recompute` | False | 둘 다 |
    | `render-domain` | `AUTO` (`VERTEX`, `TEXEL`) | 둘 다 |
    | `atlas-texel-density` | 1500.0 (텍셀/m²) | 둘 다 |
    | `atlas-tile-min` / `atlas-tile-max` | 16 / 512 | 둘 다 |
    | `atlas-texel-soft-max` | 500,000 | 둘 다 |
    | `radiance-scale` | 1.0 (영상 밝기만) | 둘 다 |

  - **재질 프리셋**(30종): aluminium, aluminium_polished, asphalt, brick, carpet, ceramic, concrete, copper, drywall, fabric, foliage, food, glass, iron, leather, li_ion, marble, metal_painted, paper, plaster, polystyrene, porcelain, pvc, rubber, skin, stainless_steel, steel, tile_glazed, water, wood. 예(확산율 mm²/s, 밀도, 비열, 방출률): wood 0.15/700/1630/0.90, plaster 0.31/1120/1090/0.91, glass 0.43/2500/880/0.84, metal_painted 15.4/7850/440/0.92, stainless_steel 3.8/7900/500/0.16, aluminium_polished 97.0/2700/900/0.05 [문서].
  - **할당 파일**: `<scene>.thermal.json`(`schema_version` 1). Blender 재질 이름을 프리셋에 대응시키고, `"Object::Material"`로 물체별로 덮어씁니다. `role: DIRICHLET_SOURCE`와 `dirichlet_K`(280–500 K)로 고정 온도 열원을 둡니다. 작성 도구는 `scripts/thermal_assign.py dump|template|check`입니다 [문서].

출처: https://visionsim.readthedocs.io/en/latest/sections/blender/groundtruths.html , https://visionsim.readthedocs.io/en/latest/sections/blender/thermal.html , https://visionsim.readthedocs.io/en/latest/tutorials/thermal-assignments.html , https://visionsim.readthedocs.io/en/latest/tutorials/light-passes.html , https://visionsim.readthedocs.io/en/latest/tutorials/hdr.html , https://visionsim.readthedocs.io/en/latest/sections/blender/troubleshooting.html , GH/visionsim/simulate/blender.py , GH/visionsim/simulate/config.py , GH/visionsim/simulate/heatsim/transient.py , GH/visionsim/simulate/heatsim/adapter.py , GH/site/index.html , https://wision-lab.github.io/visionsim/ , https://arxiv.org/html/2611.08368v1 (§S.2.5, §S.5.4.1)

### 3.3 카메라 메타데이터

- **원근(`PERSP`)**: `camera_model="OPENCV"`이고 `fl_x, fl_y, cx, cy`만 씁니다. 왜곡 계수는 쓰지 않으며, 없다는 것은 왜곡이 0이라는 뜻입니다 [문서].
- **파노라마 어안(`PANO`)**: `camera_model="OPENCV_FISHEYE"`, `k1..k4`.
  - `FISHEYE_LENS_POLYNOMIAL`은 Blender 다항식 `θ(r) = −(k0 + k1 r + … + k4 r⁴)`를 표본화해 최소제곱으로 맞춥니다.
  - `EQUIDISTANT`(왜곡 0, `f = w/fov`)와 `EQUISOLID`도 변환합니다.
  - 맞춤 오차는 `provenance.fit.max_error_px`에 기록됩니다 [문서].
- **렌즈 시프트와 초점 거리**: 렌즈 시프트는 `cx/cy`에 접어 넣습니다. 초점 거리가 애니메이션되면 프레임마다 `fl_x/fl_y`를 기록합니다. 카메라 종류나 파노라마 투영을 렌더 도중 바꾸면 거부합니다 [문서].
- **엔진 지원**: Cycles는 모두 지원합니다. EEVEE는 Blender 5.3 이상에서만 파노라마를 그립니다. Playblast는 파노라마를 그리지 않습니다 [문서].

출처: https://visionsim.readthedocs.io/en/latest/sections/blender/cameras.html , https://visionsim.readthedocs.io/en/latest/tutorials/fisheye.html , https://visionsim.readthedocs.io/en/latest/tutorials/varying-focal-lengths.html

### 3.4 논문에만 있는 파생 주석

- **disparity**: `d = f_x·B/Z` [논문만].
- **scene flow**: 포인트 맵 PM_t에서 정방향 광류로 픽셀을 옮기고 PM_{t+1}을 샘플해 차를 구합니다. 렌더 후 사후 처리로 계산한다고 적혀 있습니다 [논문만].
- 공개 코드와 문서에는 둘 다 없습니다. `disparity`, `scene flow`로 검색해도 stereo 튜토리얼 문장 하나만 나옵니다.

출처: https://arxiv.org/html/2611.08368v1 (§S.2.6), GH 저장소 검색

---

## 4. 센서 에뮬레이션

공통 입력 규칙:
- PNG/JPEG 입력은 sRGB로 보고 `/255` 후 `srgb_to_linearrgb`로 선형화합니다. `.exr`/`.hdr`은 그대로 씁니다.
- 출력 디렉터리가 이미 있으면 `--force`가 필요하고, 입력과 출력이 같으면 거부합니다.
- 예외: `emulate.rgb` CLI는 확장자를 보지 않고 **항상** `/255` 후 선형화합니다(4.1 참조) [코드].

출처: GH/visionsim/cli/emulate.py , https://visionsim.readthedocs.io/en/latest/sections/blender/troubleshooting.html

### 4.1 일반 RGB 카메라

- **측정 모델**: `I = Γ( min(∫_τ φ dt, FWC) + N )` (Grossberg & Nayar 2004). φ는 장면 복사휘도, τ는 노출, FWC는 포화, N은 샷 잡음 + 읽기 잡음, Γ는 응답 함수(감마 포함)입니다 [문서].
- **구현**(`emulate_rgb_from_sequence`):
  1. 노출에 해당하는 선형 프레임들을 더하고 `factor`를 곱합니다(모션 블러는 보간 프레임 평균으로 만듦).
  2. 포아송 샘플링을 합니다.
  3. `N(0, readout_std·burst/255)`를 더합니다.
  4. `/fwc` 후 [0,1]로 자릅니다.
  5. `bitdepth` 비트로 양자화합니다.
  6. `fwc/(burst·factor)`를 곱해 밝기를 되돌립니다.
  7. sRGB 감마를 적용하고 8비트로 양자화합니다 [코드].
- **기본값**:
  - 함수: `readout_std=20.0`, `fwc=500.0`, `bitdepth=12`, `factor=1.0` [코드].
  - CLI `emulate.rgb`: `--chunk-size 10`, `--factor 1.0`, `--readout-std 20.0`, `--fwc None`(= chunk_size × duplicate), `--duplicate 1.0`(chunk가 너무 작을 때 프레임을 복제), `--pattern None`. **CLI에서 bitdepth는 노출되지 않고 12로 고정**입니다 [코드].
  - FWC 단위는 전자가 아니라 chunk 크기에 대한 상대값입니다. FWC = chunk_size이면 정규화 밝기 1.0 프레임들로 우물이 꽉 찹니다 [문서].
- **입력**: 보간한 프레임 시퀀스(PNG/EXR이라고 문서에 적힘). 단일 카메라만 지원합니다.
- **출력**: `NNNN/NNN.png` 8비트와 `transforms.json`. 각 출력 프레임의 포즈는 chunk 안 포즈들을 spline 보간한 중간(0.5) 포즈입니다 [코드].
- **예**: 1,600 fps 보간 데이터에서 chunk 64 = 40 ms 노출 = 25 fps [문서].
- **ISP**: 논문은 ISP(디모자이크, 디노이즈, 톤 매핑, 압축)의 "기본 구현"과 ISO 게인이 있다고 적습니다 [논문만 §S.3]. 공개 코드에는 디모자이크/베이어/ISP가 없고, 로드맵에 "conventional camera ISP model" 추가 예정으로 남아 있습니다 [코드 검색, 문서 roadmap].

출처: https://visionsim.readthedocs.io/en/latest/sections/sensors/rgb.html , https://visionsim.readthedocs.io/en/latest/tutorials/rgb.html , GH/visionsim/emulate/rgb.py , GH/visionsim/cli/emulate.py , https://visionsim.readthedocs.io/en/latest/roadmap.html , https://arxiv.org/html/2611.08368v1 (§S.3)

### 4.2 고속 카메라

- 별도 CLI나 함수는 없습니다. 논문은 RGB와 같은 모델에서 τ(짧은 노출)와 N(큰 읽기 잡음, 예: SciMedia MiCAM03-N256 최대 130 e⁻)만 바꾸면 된다고 적습니다 [논문만 §S.3].
- 실제로는 `emulate.rgb`의 `--chunk-size`를 작게, `--readout-std`를 크게 주는 것에 해당합니다(해석).

출처: https://arxiv.org/html/2611.08368v1 (§S.3, 표 2)

### 4.3 스테레오와 다중 카메라 리그

- **방법**: 카메라를 자기 좌표계(X 오른쪽, Y 위, Z 뒤)에서 옮겨 렌더합니다.
  - CLI는 `--config.camera-offset x y z`. 내부적으로 원래 궤적을 다시 키잉한 뒤 오프셋을 적용하는 2단계를 거칩니다.
  - API는 `offset_camera`. 누적되므로 원래 위치를 먼저 다시 키잉해야 합니다 [문서].
- **예**: 사람 IPD 6.5 cm면 좌우 ±0.0325 m입니다. 3대 리그는 같은 명령을 오프셋만 바꿔 3번 실행합니다. 눈마다 별도 디렉터리를 쓰고, 렌더 자체는 각각 따로 합니다. 셔터 동기화는 같은 키프레임 시간으로 보장됩니다(해석) [문서].
- **결과 확인**: anaglyph는 ffmpeg `stereo3d=in=sbsl:out=arcd`로 만듭니다 [문서].
- **센서 잡음**: 스테레오 고유의 잡음 모델은 없습니다. 각 카메라에 RGB 에뮬레이션을 따로 적용합니다. disparity 정답은 논문 식뿐입니다(3.4).

출처: https://visionsim.readthedocs.io/en/latest/tutorials/stereo.html , https://arxiv.org/html/2611.08368v1 (§S.3 "Stereo and multi-view")

### 4.4 수동 단일광자 카메라 (passive SPC / SPAD)

- **측정 모델**:
  - 노출 τ 동안 광자 수 `k ~ Poisson(φτ)`.
  - 이진 출력 `P(B=1) = 1 − e^{−φτ}`, `P(B=0) = e^{−φτ}`.
  - 복원: `P̂ = (1/n) Σ B_i`, `φ̂ = −(1/τ) ln(1 − P̂)`(정적 장면 MLE).
  - 암계수(dark count)와 양자 효율은 φ에 흡수된다고 봅니다 [문서].
- **구현**: `emulate_spc(img, factor=1.0)`는 `rng.binomial(1, 1 − exp(−img·factor))`입니다. `spc_avg_to_rgb(mean, factor=1.0, epsilon=1e-6, quantile=None)`는 `−log(clip(1−mean, ε, 1))/factor`이고, `quantile`을 주면 그 분위를 최댓값으로 정규화합니다 [코드].
- **CLI `emulate.spad`**: `--factor 1.0`(노출 τ 역할. 동적 범위를 정함), `--seed 2147483647`, `--max-size 1000`(npy 하나당 프레임 수) [코드].
- **입력**: 선형 강도 프레임. 출력 프레임률은 입력과 같으므로 고속 SPC는 보간이 필요합니다 [문서].
- **출력**:
  - `0000.npy, 0001.npy …`: 모양 `(min(max_size, 남은 수), h, ceil(w/8), c)`의 uint8. 폭 방향으로 bitpack하여 8배 무손실 압축합니다.
  - `transforms.json`: `bitpack_dim: 2`, 프레임별 `offset`.
  - `Dataset`으로 읽으면 자동으로 풀립니다 [문서, 코드].
- **논문만**: 암계수율, 채움률(fill factor)을 매개변수로 내세우지만 공개 코드에는 `factor` 하나뿐입니다 [논문 표 2, 코드].

출처: https://visionsim.readthedocs.io/en/latest/sections/sensors/spcs/passive_spc.html , https://visionsim.readthedocs.io/en/latest/tutorials/passive-spc.html , GH/visionsim/emulate/spc.py , GH/visionsim/cli/emulate.py , https://arxiv.org/html/2611.08368v1 (§S.4, §S.5.1)

### 4.5 능동 단일광자 / SPAD dToF LiDAR

- **문서(공개)**: 현재 버전은 외부 라이브러리 **SPCSim**(github.com/kaustubh-sadekar/SPCSimLib)으로 능동 SPC를 흉내 냅니다. "향후 emulate 패키지에 통합" 예정입니다. 로드맵에도 "direct ToF SPC(LiDAR) 지원 추가"가 남아 있습니다 [문서].
  - 절차:
    1. VisionSIM으로 RGB-D를 렌더합니다.
    2. SPCSim `TransientGenerator`로 transient Φ(t)를 만듭니다.
    3. SPCSim 센서 클래스(EWH, EDH)로 레이저 펄스 수만큼 측정을 흉내 냅니다.
  - Φ_sig(펄스당 신호 광자), Φ_bkg(배경 + 암계수), A(반사율·검출 효율·거리 제곱 감쇠)를 씁니다 [문서].
  - 예제 값(`examples/sensors/edh_spc.py`, 기본값 아님): 128×128, 시간 bin 1024개, 레이저 주기 100 ns, FWHM 1 bin, 펄스 1000개, α_sig 1.0, α_bkg 4.0 [코드 예제].
  - SPCSim 자체의 기본값과 내부 모델은 **읽지 못함**(외부 저장소).
- **논문의 모델** [논문만 §4.1, §S.5.2]:
  - 픽셀별 scene response: `T[b] = η_opt Σ_{p∈M} 𝟙(bΔt ≤ t_p < (b+1)Δt) · α_p / z_p² · W(p)`. M은 픽셀별 FOV 마스크(비네팅, 블루밍)입니다.
  - 광자 도착률: `λ(t) = (T * g)(t) + λ_ambient`. g는 IRF(가우시안·사각 또는 측정값)입니다.
  - 비균질 포아송 샘플링을 합니다.
  - 비마비형(non-paralyzable) dead time으로 pileup과 range walk를 만듭니다. 출력은 EWH 또는 EDH 히스토그램입니다.
  - PyTorch 구현, pint 단위 검사, 미분 가능(IRF·dead time을 경사로 맞춤)이라고 합니다.
  - 크로스토크는 아직 없다고 논문이 직접 적습니다.
- **입력**: 알베도(문서 예제는 렌더한 RGB 프레임)와 깊이 프레임.

출처: https://visionsim.readthedocs.io/en/latest/sections/sensors/spcs/active_spc.html , GH/examples/sensors/edh_spc.py , https://visionsim.readthedocs.io/en/latest/roadmap.html , https://arxiv.org/html/2611.08368v1 (§4.1, §S.5.2, §S.6)

### 4.6 iToF (간접 비행시간)

- **측정 모델(문서, 구현과 같음)**:
  - 탭 k의 측정은 다음과 같습니다.
    - `m_k = (T_exp / T_period) · ( β·C_k(d) + P_ambient·κ_k·α )`.
    - `β = α / d²`(알베도 / 거리 제곱).
    - `C_k(d)`: 변조 코드와 k번째 참조 코드의 원형 상관을 `d mod d_max`에서 샘플한 값. 변조와 참조를 circulant 행렬로 곱하고 PCHIP로 보간합니다.
    - `κ_k`: 참조 코드의 한 주기 적분.
    - `d_max = c·T_period/2`.
  - 위상은 다른 탭과 같고 거리 감쇠는 실제 거리를 따르므로, 범위 밖 점은 위상만 접힙니다(folding).
  - 하늘처럼 깊이가 inf/nan인 픽셀은 ambient 항만 남깁니다 [문서, 코드 `simulate_measurements`].
  - 정현파 4탭의 닫힌 식: `φ = atan2(m₂ − m₄, m₁ − m₃)`, `d = cφ/(4πf)`. 일반 K탭은 {1, cos φ_k, sin φ_k}에 대한 최소제곱입니다. 모호성 없는 범위는 `c/2f`(120 MHz에서 약 1.25 m)이고, ramp 계열은 `c/4f`입니다 [문서].
- **코딩 방식**(캡처 수): `convSin`(3–5), `deltaSin`(3–5), `convSquare`(3–5), `singleRamp`(3), `doubleRamp`(3), `deltaHilbertDimOne`(3–6), `deltaHilbertDimTwo`(4–5), `deltaHilbertDimThree`(5), `multFreqSin`(4 또는 홀수 ≥5. `freq_vec`, `shifts_vec` 필요) [문서].
- **CLI `emulate.itof` 기본값** [코드]:
  - 방식: `--scheme convSin`, `--n-captures 3`, `--freq 120e6`, `--num-bins 1000`.
  - Hilbert: `--hilbert-order 1`, `--hilbert-delta 0.25`.
  - 방사 측정: `--exposure-time 1.0`(초), `--ambient-power 0.0`, `--light-power 1.0`.
  - 그 밖: `--preview False`, `--depth-dir`, `--depth-pattern`.
  - quickstart는 `--n-captures=4`를 넘깁니다.
- **입력**:
  - 알베도 프레임 + 깊이 프레임(m).
  - iToF는 단색이므로 컬러 알베도를 선형 luma로 바꿉니다.
  - 문서는 "albedo frames"라고 하지만 quickstart와 튜토리얼이 넘기는 것은 렌더한 RGB `frames/` 디렉터리입니다. 따라서 실제 입력은 음영이 들어간 sRGB 프레임을 선형화한 것입니다(관찰).
  - `dataset.merge`로 `depth_file_path`를 붙였으면 `--input-dir` 하나로 됩니다 [문서, 코드].
- **출력**: 프레임마다 `NNNN.npy` float32 `(n_captures, H, W)`. `params.json`(scheme, n_captures, freq_hz, num_bins, hilbert_*, `unambiguous_range_m`, exposure_time, ambient_power, light_power, freq_vec, shifts_vec). `transforms.json`. `--preview`면 `preview/tap_k/*.png`(twilight_shifted). 범위를 넘는 깊이가 있으면 경고합니다 [코드].
- **복호**: `visionsim.emulate.itof.decode(scheme, measurements(K, N), freq, freq_vec, shifts_vec)` → 깊이(m).
  - 모든 탭이 같은 픽셀(빛이 안 돌아옴, 검은 면)은 표시하지 않고 엉뚱한 깊이를 냅니다.
  - Hilbert 5캡처는 가끔 구간을 잘못 배정합니다 [문서].
- **잡음**:
  - 문서와 코드: **잡음이 없는 이상적 측정**입니다. 샷·읽기 잡음, 양자화, 모션 블러가 없고, 로드맵에 "iToF 잡음 추가"가 있습니다 [문서].
  - 논문(§4.2, §S.5.3): `B̃_i = Q(β F_i(Γ) + A + η_i)`로 위상 접힘, 포화, ambient, 탭 간·탭 내 모션(시간 오프셋 보간 프레임으로 탭을 만듦), 잡음과 양자화를 모두 보입니다. 그림 설정은 FWC 50k e⁻, 읽기 잡음 10 e⁻, 12비트 ADC, 100 ms 모션, 35 MHz, 20 MHz 3탭 delta-sinusoid입니다. **공개 코드에서는 찾지 못함** [논문만].

출처: https://visionsim.readthedocs.io/en/latest/sections/sensors/itof.html , https://visionsim.readthedocs.io/en/latest/tutorials/itof.html , GH/visionsim/emulate/itof/simulation.py , GH/visionsim/cli/emulate.py , https://visionsim.readthedocs.io/en/latest/roadmap.html , https://arxiv.org/html/2611.08368v1 (§4.2, §S.5.3)

### 4.7 이벤트 카메라 (DVS)

- **측정 모델**: `L = ln I`이고, `|L(t) − L(t_last)| ≥ C`이면 극성 p=±1 이벤트를 냅니다. ON/OFF 문턱은 따로이고, 픽셀별 가우시안 편차를 줍니다. v2e(Hu et al. 2021) 기반의 비이상성을 넣습니다: 문턱 편차, 불응기(refractory), 누설 이벤트, 샷 잡음, 광수용기 대역폭(1차 저역통과) [문서].
  - 선택 사항: SCIDVS(적응 고이득 광수용기)와 centre-surround 억제(`cs_lambda_pixels` + `cs_tau_p_ms`) [문서].
  - 로그 변환은 v2e의 `lin_log`입니다. 입력 [0,255]에서 20 이하는 선형, 그 위는 ln입니다. `hdr=True`이면 로그 입력으로 보고 건너뜁니다 [코드].
- **기본값이 CLI와 Python API에서 다릅니다** [코드]:

  | 매개변수 | CLI `emulate.events` | `EventEmulator()` | 프리셋 `clean` | 프리셋 `noisy` |
  |---|---|---|---|---|
  | `pos_thres` / `neg_thres` | 0.2 / 0.2 | 0.2 / 0.2 | 0.2 / 0.2 | 0.2 / 0.2 |
  | `sigma_thres` | 0.03 | 0.03 | 0.02 | 0.05 |
  | `cutoff_hz` | 200.0 | 30.0 | 0 | 30 |
  | `leak_rate_hz` | 1.0 | 0.1 | 0 | 0.1 |
  | `shot_noise_rate_hz` | 10.0 | 5.0 | 0 | 5.0 |
  | `refractory_period_s` | 0.0 | 0.0 | 0 | 0 |
  | `photoreceptor_noise` | False | False | – | – |
  | `leak_jitter_fraction` | 0.1 | 0.1 | 0 | 0.1 |
  | `noise_rate_cov_decades` | 0.1 | 0.1 | 0 | 0.1 |
  | `seed` | 2147483647 | None | – | – |
  | `cs_lambda_pixels`, `cs_tau_p_ms` | None | None | – | – |
  | `scidvs` | False | False | – | – |
  | `blur_sigma`(입력 가우시안 블러, px) | 0.0 | (CLI만) | – | – |
  | `hdr` | (CLI에 없음, 항상 선형 취급) | False | – | – |

- **입력**: 강도 프레임(PNG/EXR 또는 데이터셋)과 프레임률(`--fps`, 데이터셋에 fps가 있으면 생략 가능).
  - 컬러는 luma(0.2126, 0.7152, 0.0722)로 바꿉니다.
  - 권장 입력 프레임률은 500 fps 이상입니다 [문서].
  - CLI는 프레임을 선형으로 취급한다고 적혀 있지만, PNG를 sRGB에서 선형으로 되돌리는 단계는 events CLI에 없습니다 [문서, 코드].
- **출력**:
  - `events.txt`: 한 줄에 `t,x,y,p`. t는 마이크로초 정수, p는 ±1.
  - `params.json`.
  - `--preview-step N`이면 `preview/`(ON 파랑, OFF 빨강). `--only-preview`는 events.txt를 쓰지 않습니다.
  - 한 구간의 이벤트는 직전 프레임 이후 구간에, 픽셀별 최대 이벤트 수만큼 균등한 하위 시각으로 나눠 찍습니다 [문서].
- **Python**: `EventEmulator.generate_events(luma[H,W], t_sec)` → `[N,4]`(t, x, y, p) 또는 None. 첫 호출은 항상 None입니다. 시각은 단조 증가해야 합니다. 문턱 편차는 첫 프레임에서 뽑히므로 프리셋은 그 전에 적용해야 합니다 [문서].
- **논문만**: 문턱을 "이벤트마다 확률적으로" 뽑는다고 적습니다(문서는 픽셀별 편차). 실제 EVK4 대비 이벤트 수 차이는 양 1.5%, 음 5.8%입니다 [논문 §6, §S.3].

출처: https://visionsim.readthedocs.io/en/latest/sections/sensors/dvs.html , https://visionsim.readthedocs.io/en/latest/tutorials/dvs.html , GH/visionsim/cli/emulate.py , GH/visionsim/emulate/dvs/v2e/emulator.py , GH/visionsim/emulate/dvs/v2e/emulator_utils.py , https://arxiv.org/html/2611.08368v1 (§6, §S.3)

### 4.8 IMU

- **측정 모델**(Leutenegger 2015 형식):
  - `ω̃ = ω + b_g + η_g`.
  - `ã = R_WBᵀ(a_W − g_W) + b_a + η_a`.
  - 편향 b는 랜덤 워크입니다 [문서].
- **구현**(`emulate_imu`, Crassidis 2006 부록) [코드]:
  1. 포즈 시퀀스에 `pose_interp`(회전 `RotationSpline`, 위치 3차 B-spline)를 맞춥니다.
  2. 1차 미분으로 카메라 좌표 각속도, 2차 미분으로 월드 가속도를 얻습니다.
  3. 연속 시간 매개변수를 이산화합니다: `σ_d = σ/√dt`, `σ_bd = σ_b·√dt`.
  4. 갱신: `b_{k+1} = b_k + σ_bd·N`. 측정 `= 참값 + ½(b_k + b_{k+1}) + √(σ_d² + σ_bd²/12)·N`.
  5. IMU는 카메라와 같은 위치에 있다고 가정합니다.
- **기본값**(Leutenegger 표 I) [코드]:
  - `std_acc=8e-3` m/(s²√Hz), `std_gyro=1.2e-3` rad/(s√Hz).
  - `std_bias_acc=5.5e-5` m/(s³√Hz), `std_bias_gyro=2e-5` rad/(s²√Hz).
  - 초기 편향 0, `gravity=(0,0,−9.8)`.
  - `dt`: 함수 1/800 s, CLI `--dt 0.00125`.
  - CLI 추가 옵션: `--seed 2147483647`, `--convert-coords True`.
  - quickstart는 50 fps 렌더에 맞춰 `--dt=0.02`를 넘깁니다.
- **입력**: `transforms.json` 또는 `transforms.db`의 포즈만 씁니다(프레임 불필요).
  - `dt`는 포즈 간격과 같아야 합니다. 스플라인을 다시 샘플하지 않고 그 시각에서 미분하기 때문입니다.
  - CLI는 OpenGL 카메라 좌표 행렬을 `camcoord_opengl_to_blender`로 바꾼 뒤 에뮬레이션합니다(`--no-convert-coords`로 끔) [문서].
- **출력**: CSV `t, acc_x..z (m/s²), gyro_x..z (rad/s), bias_ax..az, bias_gx..gz`. 모두 카메라 좌표계입니다. `--output-file`을 생략하면 stdout입니다 [문서].
- **적분**: `imu_integration`(Forster 2015 식 23, 전진 오일러)으로 궤적을 다시 만들어 드리프트를 봅니다. 각가속도는 처리하지 않습니다(로드맵) [문서, 코드].

출처: https://visionsim.readthedocs.io/en/latest/sections/sensors/imu.html , https://visionsim.readthedocs.io/en/latest/tutorials/imu.html , GH/visionsim/emulate/imu.py , GH/visionsim/cli/emulate.py , https://visionsim.readthedocs.io/en/latest/roadmap.html

### 4.9 열화상 카메라 (LWIR)

- **공개 문서와 코드**: 세계 시뮬레이션 층의 `--config.include-thermal`이 곧 열화상 출력입니다(`temperature/`, `thermal_radiance/`, 3.2 참조). 센서 쪽 별도 에뮬레이터(잡음, 시간 응답)는 없습니다. 로드맵에는 아직 "Add thermal camera modeling"이 있습니다. 같은 로드맵의 "only steady state has shipped" 문장은 현재 문서의 `TRANSIENT` 모드와 맞지 않아 갱신되지 않은 것으로 보입니다 [문서].
- **논문의 센서 모델** [논문만 §S.5.4]:
  - 회색체 셰이더: `L_out = ε U(T) + (1−ε) L_in`. U(T)는 카메라 분광 응답으로 적분한 흑체 응답(Sakuma–Hattori)이고, 반사는 Lambertian입니다.
  - 마이크로볼로미터 열관성: `τ dT_m/dt + T_m = T_m^ss`의 영차 유지 이산화로 `y[n] = a·y[n−1] + (1−a)·x[n]`, `a = e^{−Δt/τ}`. 상용 τ는 5–15 ms입니다. 60 fps, τ=10 ms이면 a≈0.19입니다. τ ≪ Δt이면 S개 하위 스텝을 씁니다.
  - NETD 잡음, 고정 패턴, FPA 드리프트, 비네팅은 아직 없다고 논문이 적습니다.
  - 코드에서 `bolometer`를 검색해도 결과가 없으므로 **공개 코드에서는 찾지 못함**입니다.
- **검증(논문)**: 뜨거운 차를 붓는 머그를 FLIR Boson과 비교해 4초 동안 가열 범위의 7.6% 평균 절대 오차를 보였습니다 [논문 §6].

출처: https://visionsim.readthedocs.io/en/latest/sections/blender/thermal.html , https://visionsim.readthedocs.io/en/latest/roadmap.html , https://arxiv.org/html/2611.08368v1 (§4.3, §6, §S.5.4)

---

## 5. 동적 장면과 물리

- **물리 엔진**: VisionSIM 자체에는 물리 엔진이 없습니다. Blender 안의 물리(Bullet 강체, 천, 유체, soft body, geometry nodes 기반 절차적 시스템)를 **키프레임/캐시로 구운 뒤** 키프레임 리매핑으로 원하는 프레임률에 다시 샘플합니다. 논문은 이 방식으로 Flying Chairs 같은 데이터를 물리 하위 스텝을 손대지 않고 고프레임률로 만들 수 있다고 하고, Kubric은 Bullet Python API로 강체만 다룬다고 비교합니다 [논문만 §S.2.4].
- **애니메이션 처리**:
  - 렌더 기본값 `use_animations=True`이면 .blend의 애니메이션이 그대로 재생됩니다.
  - 카메라 궤적은 둘 중 하나로 정합니다.
    - .blend 안의 키프레임이나 path 제약. 이때 `--config.no-unbind-camera`로 제약을 유지합니다.
    - API로 `position_camera`, `rotate_camera`, `set_camera_keyframe`, `set_animation_range`를 호출합니다. 제약이 있으면 `unbind_camera`로 먼저 풉니다.
  - 광류와 장면 흐름 때문에 "한 장씩 옮기며 렌더"보다 "모두 키프레임으로 정한 뒤 `render_animation`"을 권합니다.
  - 초점 거리 애니메이션은 API로 설정할 수 없어 Blender에서 키프레임해야 합니다 [문서].
- **열 해석과 물리의 결합(TRANSIENT)**:
  - 애니메이션을 따라가며 온도를 이어 갑니다.
  - 강체 운동과 위상이 안정적인 변형을 지원합니다. 위상 변화, 참여 물체 집합 변화, UV·속성 변화는 오류입니다.
  - **Blender 물리는 먼저 캐시를 bake해야** 분산 작업자들이 같은 포즈를 봅니다. TRANSIENT 준비 과정은 물리 캐시를 bake하지 않습니다.
  - 물리 캐시, simulation nodes, driver, 사용자 frame 콜백이 있으면 자동 재사용을 끕니다.
  - 시뮬레이션은 분산 렌더 전에 시간 순서로 한 번 돌고, 프레임 상태를 `transient-*` 캐시에 저장합니다. `thermal.prune-cache`로 정리합니다 [문서].
- **예**:
  - 굴러가는 공(rollingball.blend): 1000 W 스포트라이트를 지나는 공. 640×512, 60 fps, 180프레임, 열 적분 120 Hz(substeps 2), 열 입력 ×300 [문서].
  - 세 재질 컵(세라믹·강철·알루미늄)에 뜨거운 차를 부은 뒤 4초간의 열화상(확산율 2, 18.8, 97 mm²/s) [논문 그림 3]. 열 예이고 파괴 물리는 아닙니다.
- **유리컵이 깨지는 예**: 문서 57쪽, 논문 HTML 전문, 프로젝트 페이지(wision-lab.github.io), Wision Lab 프로젝트 페이지(wisionlab.com/project/visionsim) 텍스트에서 **찾지 못함**. 문서 첫 화면의 showcase 영상(`showcase-loop.mp4`)과 프로젝트 페이지 영상의 내용은 **읽지 못함**(영상은 보지 못했음).

출처: https://arxiv.org/html/2611.08368v1 (§S.2.3, §S.2.4, 그림 3), https://visionsim.readthedocs.io/en/latest/sections/blender/keyframing.html , https://visionsim.readthedocs.io/en/latest/sections/blender/thermal.html , https://visionsim.readthedocs.io/en/latest/tutorials/varying-focal-lengths.html , https://wision-lab.github.io/visionsim/ , https://wisionlab.com/project/visionsim/

### 5.1 3D 장면은 어디서 오나

**데이터셋 100장면 (논문 §S.7 "Asset curation", 원문 인용)**

> "we release the 100 high-quality rigged scenes, some of which are shown in Fig. 5, which have been used to create the VisionSIM dataset. These scenes have mostly been crowdsourced from sites such as BlendSwap [60] or Blender's example scenes [4], although some have been made or heavily modified specifically for this use case. All scenes are fully rigged, physics-baked, and validated to render without modification using the Blender version pinned to the corresponding VisionSIM release. These assets are released under the Creative Commons license (CC BY 4.0) or similar permissive licenses."

- **출처 사이트**:
  - [60] BlendSwap(https://blendswap.com/).
  - [4] Blender demo gallery(https://www.blender.org/download/demo-files/).
  - 일부는 이 용도로 새로 만들거나 크게 고쳤다고 합니다. 어느 장면이 어디서 왔는지 장면별 목록은 **명시되지 않음**.
- **명시되지 않은 출처**: Blender Kit, Poly Haven, Sketchfab, BlenderVault, Infinigen, Replica/ScanNet 같은 다른 출처는 문서와 논문 어디에도 **명시되지 않음**.
- **라이선스**: "CC BY 4.0 or similar permissive licenses"라는 묶음 표현뿐입니다. 장면별 라이선스와 원작자 표기는 **명시되지 않음**. 논문 HTML 자체도 CC BY 4.0입니다(별개 사항).
- **절차적 생성 여부**: 생성 방식으로는 "crowdsourced"와 "made or heavily modified"만 적혀 있습니다. 절차적 생성(Infinigen 등)이라는 언급은 **없음**. "physics-baked"는 물리 시뮬레이션을 키프레임/캐시로 구워 넣었다는 뜻입니다(§S.2.4).
- **구성**: "offices, kitchens, bathrooms, etc."이고, 장면마다 "a predefined 24-second camera trajectory"가 있습니다 [논문 §7].
- **배포 위치**:
  - 문서의 예제 장면 링크(Google Drive 폴더 `1gRxhL3rbGDTfgKytre8WkbBu-QDJFy15`)에 `assets/` 폴더와 `visionsim100.tar.gz`(13.35 GB, 2026-10-29 수정)가 있습니다. 이 압축 파일이 100장면 묶음으로 보입니다. 이름으로 추정한 것이고, 열어 보지는 않았습니다.
  - 폴더에 readme나 라이선스 문구는 보이지 않았습니다.
- **VisionSIM-50(pre-release)**: 장면 출처와 라이선스가 **명시되지 않음** [https://github.com/WISION-Lab/datasets].

**문서·예제에 나오는 장면**

| 장면 | 쓰인 곳 | 출처 기술 |
|---|---|---|
| `ultramodern.blend`(거실) | quick start | "This blender file has been modified to include a camera animation" [문서 quick-start]. 원 출처와 라이선스는 명시되지 않음 |
| `attic.blend` | HDR 튜토리얼 | "a 600-frame camera flythrough at 50 fps". 출처 명시되지 않음 |
| `loft.blend` | 어안, playblast | 출처 명시되지 않음 |
| `contrazoom.blend` | 초점 거리 튜토리얼 | 렌즈 200→35 mm 돌리 줌을 키프레임한 장면. 출처 명시되지 않음 |
| `lego-nobkg.blend` | NeRF/3DGS 튜토리얼 | "The lego scene comes from the original NeRF paper"(Mildenhall et al.). 라이선스 명시되지 않음 |
| `rollingball.blend` | 열 TRANSIENT 예 | 별도 공유 폴더(`16HvbXAYI2vELb9RlBtSvKA9uqhWSAdJg`). 출처 명시되지 않음 |
| classroom | optimize-rate 예(논문 Suppl. Fig. 2) | "the classroom scene [4]" = Blender demo gallery |
| monkey / cube / metaballs | API 예제 코드 | 저장소에는 `tests/test_files/scenes/cube.blend`만 있음 |
| 깨지는 유리컵, 도시 비행(teaser) | showcase/teaser 영상 | 문서·논문·프로젝트 페이지 텍스트에서 **명시되지 않음**. 영상은 읽지 못함 |
| 열 실험용 세 컵(세라믹·강철·알루미늄), STOP 표지 장면 | 논문 그림 3, §S.6 | STOP 표지는 실험실 장면을 "We then reconstructed this scene in Blender" [논문 §S.6.2]. 컵 장면의 출처는 명시되지 않음 |

**카메라 궤적은 어떻게 만드나**

- **.blend 안에서 아티스트가 만듦**: quick start와 튜토리얼 장면은 모두 "pre-animated"입니다. path 제약이나 직접 키프레임으로 만들고, 방법은 Blender 튜토리얼 영상 링크로 넘깁니다 [문서 keyframing].
- **데이터셋**: 장면마다 "predefined 24-second camera trajectory"입니다 [논문 §7].
  - `scripts/mkdataset.py`의 `sample_scenes`는 애니메이션 범위(기본 `anim_start=1`, `anim_end=600`, keyframe 배율을 곱함)를 `np.linspace(..., sequences_per_scene, endpoint=False)`로 균등하게 나눕니다. 겹치지 않는 하위 궤적의 시작점을 고르고, 길이가 간격을 넘으면 종료합니다 [코드].
  - 궤적을 자동으로 생성(경로 계획, 무작위 궤적)한다는 기술은 **없음**.
  - 600프레임 @50 fps가 12초이고 VisionSIM-50의 "12 seconds"와 맞습니다. 24초 궤적과의 관계는 명시되지 않음.
- **API로 생성**: `position_camera`/`rotate_camera`/`set_camera_keyframe`. 예: 반지름 5 원 궤도 [문서].

**온도·재질 데이터는 어떻게 붙이나**

- **재질**: 시각 재질은 .blend의 Blender 재질(Principled 등) 그대로입니다. 재질 ID 패스는 `bpy.data.materials` 순서에 1부터 섞어서 번호를 매긴 것입니다(seed 1234) [코드].
- **열 속성**은 세 단계 우선순위로 붙습니다 [문서 thermal].
  1. 할당 sidecar JSON(`<scene>.thermal.json`, Blender 재질 이름 → 프리셋 30종, `Object::Material`로 덮어쓰기, `DIRICHLET_SOURCE` + `dirichlet_K`).
  2. 객체의 `heat_sim_material` 속성 그룹(초기 온도, 확산율, 밀도, 비열, 방출률, `thermal_role`, `dirichlet_temperature_K`).
  3. `ThermalConfig` 전역 기본값.
- **프리셋 값**: `visionsim/simulate/heatsim/materials.py`에 출처 링크와 함께 적혀 있습니다. 문서는 "generic materials rather than a measured piece of furniture"라고 합니다 [문서].
- **sidecar 작성**:
  - `scripts/thermal_assign.py dump`(재질 목록, 면적 비율, 텍스처 이름) → `template` → 사람이나 "coding agent"가 프리셋을 고름 → `check` [문서 thermal-assignments].
  - 저장소 `assets/thermal/`에 bathroom1, classroom, diningroom, kitchen1, officebuilding, ultramodern 6개 장면의 sidecar가 있습니다.
  - 각 항목에 `confidence`와 `reason`이 붙어 있습니다. 예: ultramodern의 "black" → pvc, confidence 0.35, "PVC is an assumed plastic surrogate; the actual material is unspecified."
  - 사람이 썼는지 에이전트가 썼는지는 명시되지 않음 [코드].
- **100장면 전부에 열 할당이 있는지**: **명시되지 않음**(공개된 것은 6개). 논문은 데이터셋에 temperature가 있다고 적습니다 [논문 §7].
- **온도의 열원**: 사용자가 열 경계 조건을 쓰지 않습니다. 장면 조명(Cycles bake)이 열 입력이 됩니다: "the temperature field is always consistent with the exact lighting the scene was authored with" [논문 §S.2.5.1].

출처: https://arxiv.org/html/2611.08368v1 (§7, §S.2.5.1, §S.6.2, §S.7, 참고문헌 [4], [60]), https://visionsim.readthedocs.io/en/latest/quick-start.html , https://visionsim.readthedocs.io/en/latest/tutorials/hdr.html , https://visionsim.readthedocs.io/en/latest/tutorials/nerf-splats.html , https://visionsim.readthedocs.io/en/latest/tutorials/fisheye.html , https://visionsim.readthedocs.io/en/latest/tutorials/varying-focal-lengths.html , https://visionsim.readthedocs.io/en/latest/sections/blender/keyframing.html , https://visionsim.readthedocs.io/en/latest/sections/blender/thermal.html , https://visionsim.readthedocs.io/en/latest/tutorials/thermal-assignments.html , https://drive.google.com/drive/folders/1gRxhL3rbGDTfgKytre8WkbBu-QDJFy15 , GH/scripts/mkdataset.py , GH/assets/thermal/ , https://github.com/WISION-Lab/datasets

---

## 6. CLI와 Python API 사용 흐름, 데이터셋 형식

### 6.1 설치

```bash
pip install visionsim          # Python 3.10+, Blender >= 3.6 와 ffmpeg 가 PATH 에 있어야 함
visionsim post-install         # Blender 자체 Python 에 의존성 설치 (Blender 버전마다)
visionsim post-install --executable=/opt/blender-4.2/blender --torch-index-url=https://download.pytorch.org/whl/cpu
visionsim completion           # bash/zsh/fish 자동완성 (vsim 별칭 포함)
```

출처: https://visionsim.readthedocs.io/en/latest/installation.html

### 6.2 Quick start 전체 흐름 (`examples/quickstart.sh`)

1. **정답 렌더**: `visionsim blender.render-animation ultramodern.blend quickstart/ultramodern-gt/ --frame-start=150 --frame-end=350 --config.keyframe-multiplier=1.0 --config.include-depths`
   - 장면은 50 fps, 600프레임, 높이 1.61 m로 거실을 지나는 카메라입니다.
   - 201프레임을 512×512 Cycles로 렌더합니다.
2. **미리보기**: `visionsim ffmpeg.animate --input-dir=…/frames --outfile=quickstart/preview.mp4 --step=2 --fps=25`
3. **보간 32배**: `visionsim interpolate.dataset --input-dir=…/frames --output-dir=quickstart/ultramodern-interp/ --n=32`. 결과는 6,401프레임(1,600 fps)이고, RTX 3080에서 "몇 분" 걸립니다.
4. **에뮬레이션**:
   - `emulate.rgb --chunk-size=64 --readout-std=0`(25 fps).
   - `emulate.spad`(1,600 fps).
   - `emulate.events --fps=1600 --preview-step=1`.
   - `emulate.itof --input-dir=…gt/frames --depth-dir=…gt/depths --scheme=convSin --n-captures=4 --freq=120e6 --preview`.
   - `emulate.imu --input-dir=…gt/frames --output-file=quickstart/imu.csv --dt=0.02`.
5. **열화상**: `blender.render-animation … --config.include-thermal --config.no-include-frames --config.thermal.assignments=assets/thermal/ultramodern.thermal.json --config.thermal.sim-time-s=600 --config.thermal.timestep-s=1 --config.thermal.irradiance-texture-size=1024 --config.max-samples=2048 --config.adaptive-threshold=0.0001 --config.no-use-denoising`
   - 이어서 `transforms.colorize-temperatures --cmap=inferno`, `ffmpeg.animate`로 영상을 만듭니다.
   - 문서는 가장 비싼 단계라고 적습니다.

출처: https://visionsim.readthedocs.io/en/latest/quick-start.html , GH/examples/quickstart.sh

### 6.3 CLI 명령 목록

- **blender**:
  - `render-animation BLEND OUT [--frame-start/--frame-end/--frame-step] [--output-file] [--dry-run]`
  - `render-frame BLEND OUT --frame N`(같은 출력 구조로 한 장)
  - `render-playblast BLEND OUT [--no-video]`
  - `optimize-rate BLEND …`
  - `heatsim-solve BLEND`
- **interpolate**: `dataset`(RIFE, `--n` 2의 거듭제곱, 기본 2), `video`.
- **emulate**: `rgb`, `spad`, `events`, `itof`, `imu`(기본값은 4절).
- **dataset**:
  - `convert`(`.db`↔`.json`, `--up-axis`)
  - `merge --input-files … --names file_path depth_file_path --output-file … --up-axis y`
  - `to-pointcloud --colors --depths|--points --output pointcloud.ply --p 0.15 --up-axis`
- **transforms**:
  - `colorize-depths`(cmap `turbo`)
  - `colorize-temperatures`(기본 cmap `ironbow`)
  - `colorize-flows`(`forward`)
  - `colorize-normals`
  - `colorize-segmentations`(seed 1234)
  - `tonemap-frames`(`hdr_quantile` 0.01)
- **ffmpeg**:
  - `animate`(fps 25, crf 22, libx264)
  - `combine`, `grid`, `count-frames`, `duration`, `dimensions`, `extract`
- **thermal**: `prune-cache [--keep N]`.
- **기타**: `post-install`, `completion`.

출처: https://visionsim.readthedocs.io/en/latest/apidocs/visionsim.cli.html , GH/visionsim/cli/*.py

### 6.4 `RenderConfig` (`--config.*`) 기본값

- **크기**:
  - `height`/`width`: None(.blend 설정).
  - `resolution_percentage`: 100.
- **렌더 품질**:
  - `device_type`: `optix`.
  - `max_samples`: 256.
  - `adaptive_threshold`: 0.05. 문서는 "속도를 위해 일부러 조금 높게" 잡은 값이라고 적습니다.
  - `use_denoising`: True.
- **출력 선택**:
  - `include_frames`: True. 그 밖의 `include_*`는 False.
  - `include_all`: 모든 출력(열 해석 포함)을 켜고 개별 플래그보다 우선합니다.
  - `previews`: True.
- **애니메이션과 카메라**:
  - `keyframe_multiplier`: 1.0.
  - `unbind_camera`: False.
  - `use_animations`: True.
  - `use_motion_blur`: None. 광류와 함께 쓸 수 없습니다.
  - `film_transparent`: None(.blend 값).
  - `camera_offset`: None.
- **실행**:
  - `timeout`: 0(예약한 포트를 바로 사용).
  - `autoexec`: True(내장 스크립트 실행 허용, 위험 경고 있음).
  - `log_dir`: `logs/`.
  - `allow_skips`: True(이미 있는 프레임은 건너뜀).
  - `addons`: None.
  - `jobs`: 1.
  - `autoscale`: False.
  - `max_job_vram`: None.
  - `executable`: None(PATH의 blender).
- **하위 설정 기본값**:
  - `frames`: PNG, RGB, DWAA, 8비트.
  - `depths`: OPEN_EXR, DWAA, 32비트, preview True.
  - `normals`, `flows`, `segmentations`, `materials`, `points`: DWAA, 32비트, preview True.
  - `segmentations`, `materials`: shuffle True, seed 1234.
  - `diffuse_pass`, `specular_pass`: OPEN_EXR, RGB, DWAA, 32비트, denoise True.
  - `composites`: 모두 None(.blend 값).
- **설정 파일**: `--config.load PATH`(YAML/JSON. 명령줄이 우선), `--config.dump PATH`. `VSIM_LOG_LEVEL=DEBUG`면 최종 설정을 출력합니다.

출처: GH/visionsim/simulate/config.py , https://visionsim.readthedocs.io/en/latest/sections/configuration-files.html , https://visionsim.readthedocs.io/en/latest/tutorials/large-dataset.html

### 6.5 Python API 예

```python
from visionsim.simulate.blender import BlenderClient, BlenderClients
with BlenderClient.spawn(timeout=30, log="logs") as client:          # 여러 개면 BlenderClients.spawn(jobs=2, ...)
    client.initialize(Path("assets/monkey.blend").resolve(), Path("renders/monkey").resolve())
    client.include_frames(file_format="OPEN_EXR", color_mode="RGB", bit_depth=32, exr_codec="ZIP")
    client.include_depths(); client.include_flows(direction="both")
    client.unbind_camera()
    for f, th in enumerate(np.linspace(0, 2*np.pi, 100, endpoint=False)):
        client.position_camera(location=[5*np.cos(th), 5*np.sin(th), 1], look_at=[0, 0, 0])
        client.set_camera_keyframe(f)
    client.set_animation_range(start=0, stop=100)
    client.render_animation()

with BlenderClients.pool(2, log="logs", timeout=30) as pool:          # 장면 여러 개를 동시에
    pool.map(render, ["a.blend", "b.blend"])                           # render(client, blend_file)

from visionsim.dataset import Dataset
for data, transform in Dataset.from_path("renders/frames/"): ...      # EXR, npy(bitpack) 모두 처리
```

출처: https://visionsim.readthedocs.io/en/latest/sections/blender/rendering.html , https://visionsim.readthedocs.io/en/latest/sections/blender/keyframing.html , https://visionsim.readthedocs.io/en/latest/tutorials/hdr.html , https://visionsim.readthedocs.io/en/latest/sections/datasets.html , GH/examples/blender/*.py

### 6.6 데이터셋 형식

- **구조**: 출력 종류마다 디렉터리(`frames/`, `depths/`, `flows/`, `normals/`, `segmentations/`, `spad/`, `previews/…`)가 있고, 각각에 메타데이터 파일이 있습니다 [문서].
- **`transforms.json`**: Nerfstudio 형식의 상위 집합입니다.
  - 전역: `fl_x, fl_y, cx, cy, w, h`, 선택 `c`(채널), `fps`, `camera_model`, 어안 `k1..k4`, `provenance`.
  - 프레임: `transform_matrix`(4×4), `file_path`, 선택 `bitpack_dim`, `offset`(npy 안 인덱스), `depth_file_path` 등.
  - 프레임별 내부 매개변수도 허용하지만, 전역과 프레임별을 동시에 둘 수는 없습니다. `camera_model`은 전역만 됩니다.
  - 실행 중에 `Metadata` 클래스로 검증합니다 [문서].
- **`transforms.db`**: 렌더가 쓰는 SQLite입니다(peewee, 테이블 `_Camera`, `_Frame`, `_Data`). 병렬 작업자가 함께 쓸 수 있게 만든 내부 형식이고, `dataset.convert`로 JSON으로 바꿉니다. 같은 출력 디렉터리를 다시 쓰면 기존 `transforms.db`를 교체하므로 이전 프레임의 메타데이터를 잃을 수 있습니다 [문서].
- **데이터 파일**: PNG, EXR, HDR, npy. npy는 memmap으로 큰 배열을 부분만 읽을 수 있고 SPC를 bitpack할 수 있습니다. 단점은 기존 도구와 호환되지 않고 파일이 커진다는 것입니다 [문서].
- **좌표 규약**: 포즈는 Blender/OpenGL/NeRF 카메라 규약(+X 오른쪽, +Y 위, 시선 −Z)이고, 월드는 Blender의 Z-up입니다. Nerfstudio 계열은 Y-up을 가정하므로 `--up-axis y`를 같은 값으로 모든 파생 명령에 줘야 합니다 [문서].
- **활용 예**: NeRF/3DGS는 `dataset.merge`로 `file_path`와 `depth_file_path`를 합칩니다. `dataset.to-pointcloud`로 `init.ply`를 만들고(800×800 lego에서 960만 픽셀 중 약 140만 점), Brush로 학습합니다 [문서].

출처: https://visionsim.readthedocs.io/en/latest/sections/datasets.html , https://visionsim.readthedocs.io/en/latest/tutorials/nerf-splats.html , https://visionsim.readthedocs.io/en/latest/sections/blender/thermal.html

### 6.7 대규모 데이터셋과 공개 상태

- **생성 스크립트**: `scripts/mkdataset.py create-datasets --scenes-dir --datasets-dir --sequences-per-scene --config.*`. 장면마다 겹치지 않는 하위 궤적을 균등하게 뽑고, `BlenderClients.pool`로 장면을 동시에 렌더합니다. 문서 예: 800×800, depth/normals/flows/segmentations, `keyframe-multiplier 2.0`, `jobs 5` → 100 fps [문서].
  - 논문 부록의 같은 예는 `--render-config.depths` 같은 옛 플래그와 `keyframe-multiplier=4.0`을 씁니다. 현재 문서의 `--config.include-depths` 형식을 따르세요 [논문 §S.7, 문서].
- **VisionSIM-50 (pre-release)** [https://github.com/WISION-Lab/datasets]:
  - 실내 50장면, 12초 애니메이션, 100 fps, 800×800.
  - 깊이, 노멀, 정·역 광류, 물체 분할, 내부·외부 매개변수.
  - 크기: frames 44.5G, depths 115.4G, normals 296.2G, flows 459.4G, segmentations 27.4G, previews 6.5G, metadata 51.2M.
  - `https://web.s3.wisc.edu/public-datasets/visionsim/visionsim50/` 아래에 있습니다.
  - "subject to change"입니다. 라이선스는 그 쪽에 적혀 있지 않습니다.
- **논문 데이터셋(100장면)**:
  - 렌더: 24초 궤적, 100 fps, 1000×1000 HDR 스테레오. 포즈, 내부 매개변수, 깊이, 노멀, 광류, 장면 흐름, 분할, 온도, 직접·간접 조명. 정답 뷰 480,000개.
  - 센서: SPC 16 kHz(160배 보간), 이벤트 4 kHz(40배), RGB 25 fps, dToF, iToF, 열, IMU 250 Hz, 스테레오.
  - 공개 방식: 용량 때문에 정답 성분과 재생성 스크립트·자산·체크섬을 공개합니다. 장면 자산은 CC BY 4.0 등입니다 [논문 §7, §S.7].
  - 프로젝트 페이지는 "100M raw data points from eight sensors, 100 indoor scenes, 480k synchronized ground-truth views"이고 **"Coming soon. The prerelease is available in the meantime."**라고 적습니다.

출처: https://visionsim.readthedocs.io/en/latest/tutorials/large-dataset.html , https://github.com/WISION-Lab/datasets , https://arxiv.org/html/2611.08368v1 (§7, §S.7), https://wision-lab.github.io/visionsim/

---

## 7. 성능·규모 수치, 한계와 알려진 문제

### 7.1 수치 (조건 그대로)

- **보간 대 렌더**(단일 렌더 작업, RTX 3080): 400 fps로 렌더하고 16배 보간해 6.4 kHz를 만드는 데 20분 미만이 걸렸습니다. 모든 프레임을 렌더하면 4시간이 넘습니다. 보간 시간은 렌더 시간에 비해 무시할 만합니다 [문서, 논문 §S.2.7].
- **optimize-rate**(논문 그림 장면): 두 번 반복으로 K=4.16(99.8 fps)을 찾았습니다. 6,400 fps까지 보간하는 전체 시간이 4시간 3분에서 4분 미만으로 줄었습니다(60배) [논문만 §S.2.7].
- **Playblast**(loft.blend): 1분 12초 대 Cycles 15분 31초, 약 13배 [문서].
- **SPC 저장**: bitpack으로 8배 무손실 압축하고 memmap으로 임의 접근합니다 [문서, 논문 §S.4].
- **열 TRANSIENT 예**: 640×512, 60 fps, 180프레임, 120 Hz 적분 [문서].
- **sim-to-real**(논문 §5–6):
  - 열화상: FLIR Boson 대비 MAE 7.6%.
  - iToF: Chronoptics 대비 위상 오차 0.13 rad(40 MHz에서 약 5.3 cm).
  - 이벤트: EVK4 대비 이벤트 수 차이 +1.5% / −5.8%.
  - Pi-Imaging SPAD 검출 통계: 0.221 대 실측 0.229.
  - dToF 디지털 트윈(ADS6311, dead time 약 11 ns, 754 ps bin): IRF·pileup·glare 모델로 RMSE 약 1.53 m 감소.
  - 시뮬레이터의 렌더 속도(fps) 표는 문서와 논문에서 **찾지 못함**.

출처: https://visionsim.readthedocs.io/en/latest/sections/interpolation.html , https://visionsim.readthedocs.io/en/latest/tutorials/playblast.html , https://visionsim.readthedocs.io/en/latest/sections/datasets.html , https://arxiv.org/html/2611.08368v1 (§5, §6, §S.2.7, §S.4, §S.6)

### 7.2 한계와 알려진 문제

- **렌더 쪽** [문서]:
  - RGB 프레임은 항상 렌더해야 합니다.
  - 보조 주석은 Cycles 기준이고 다른 엔진에서는 보장하지 않습니다. 분할과 재질은 Cycles 전용입니다.
  - 광류: 모션 블러와 함께 쓸 수 없고, 카메라 궤적을 미리 키프레임해야 합니다.
  - 깊이: 모션 블러나 피사계 심도와 함께 쓰지 말라고 합니다.
  - light pass에 transmission, volume, emission, environment가 없습니다.
  - 카메라 종류는 렌더 중 고정이고, EEVEE 파노라마는 Blender 5.3 이상만 됩니다.
  - Playblast는 디스플레이와 Blender 4.2 이상이 필요하고, 주석은 무시하며, 단일 작업입니다.
  - 렌더 메서드가 불러온 장면의 프레임 범위, 출력 경로, 형식을 덮어씁니다.
- **보간** [문서, 코드, 논문]:
  - RIFE만 되고, 2의 거듭제곱 배율만 됩니다.
  - 단일 카메라만 지원하고, PNG로 저장된 데이터를 전제합니다(출력을 `**/*.png`로 다시 찾음).
  - 렌더 프레임률이 너무 낮으면 고스트와 휨이 생깁니다.
  - HDR 비톤매핑 입력에서는 믿을 수 없다고 논문이 적습니다.
- **RGB 에뮬레이터** [문서, 코드]:
  - FWC가 물리 단위가 아니고, 실제 카메라와 대응시키는 모델이 없다고 문서가 직접 적습니다.
  - CLI는 EXR 입력도 `/255` + sRGB 선형화를 합니다.
  - bitdepth 12가 고정이고, 다중 카메라를 지원하지 않습니다.
  - 공개 코드에 ISP, 고정 패턴 잡음, 롤링 셔터가 없습니다.
- **iToF** [문서]:
  - 잡음이 없습니다.
  - 무변조 픽셀을 표시하지 않습니다.
  - Hilbert 5캡처 오배정이 있습니다.
  - 배경 조명이 균일하다고 가정합니다(로드맵: "non-uniform background illumination").
  - 입력이 실제로는 음영이 들어간 RGB 프레임입니다.
- **이벤트** [문서, 코드]: 그레이스케일만 받습니다. 첫 프레임은 이벤트가 없습니다. 이벤트 시각은 프레임 구간에 균등하게 나눠 찍습니다. CLI 기본값과 Python 기본값이 다릅니다.
- **IMU** [문서, 코드]: 각가속도를 무시합니다. `dt`가 포즈 간격과 맞아야 합니다. 좌표 변환을 잘못하면 적분이 바로 어긋납니다.
- **열** [문서, 논문]:
  - 대류가 없습니다.
  - 근접 결합이라 떨어진 표면끼리도 열이 오갑니다.
  - 가시광 알베도를 흡수율로 씁니다.
  - 유리가 불투명합니다.
  - 회색체이고 대역 보정이 없습니다.
  - 주변 기준이 295 K로 고정입니다.
  - 열 셰이더는 각도·파장별 방사율을 다루지 않습니다.
  - TRANSIENT는 위상 변화를 허용하지 않고, 물리 캐시를 미리 bake해야 합니다.
  - 캐시를 자동으로 지우지 않습니다.
- **외부 의존**: 능동 SPC/dToF는 외부 SPCSim에 의존합니다(공개 패키지에 통합되지 않음) [문서].
- **아키텍처(논문 §8)**:
  - 모든 평가가 개루프이고, 지각-제어 폐루프가 없습니다.
  - 데이터셋은 실내뿐입니다.
  - 중간 표현 때문에 부피 효과와 고차 빛 수송을 에뮬레이션하지 못합니다.
  - 회절 같은 파동 효과와 레이더를 다루지 못합니다.
  - 디지털 트윈은 장비 하나, 장면 몇 개로만 검증했습니다.
- **로드맵(미구현 목록)** [문서]:
  - dToF 지원.
  - RGB ISP.
  - 열 카메라 모델.
  - iToF/dToF 비균일 배경 조명.
  - iToF 잡음.
  - IMU 각가속도.
  - RIFE 외 보간과 2의 거듭제곱이 아닌 배율.
  - CLI 인자 통일, 에뮬레이션 API 표준화, 속도 개선.
  - 레이더와 구조광.
  - ROS, CARLA, Unreal, Genesis 연동.
- **문서와 논문의 차이**(요약): 논문은 ISP, iToF 잡음·포화·모션, 내장 dToF(PyTorch, 미분 가능), 마이크로볼로미터, SPC 암계수와 채움률, 장면 흐름, disparity를 "있다"고 적습니다. 공개 코드 `3f027ba`와 문서에는 이것들이 없거나 로드맵에 있습니다. 문서에는 대류가 없지만 논문 식에는 있습니다. 포즈 보간은 문서가 "선형 + slerp", 코드가 "스플라인"입니다.

출처: https://visionsim.readthedocs.io/en/latest/sections/blender/groundtruths.html , https://visionsim.readthedocs.io/en/latest/sections/blender/troubleshooting.html , https://visionsim.readthedocs.io/en/latest/tutorials/light-passes.html , https://visionsim.readthedocs.io/en/latest/tutorials/playblast.html , https://visionsim.readthedocs.io/en/latest/sections/sensors/itof.html , https://visionsim.readthedocs.io/en/latest/sections/blender/thermal.html , https://visionsim.readthedocs.io/en/latest/roadmap.html , GH/visionsim/cli/emulate.py , https://arxiv.org/html/2611.08368v1 (§8)

---

## 8. OpticalNav에 가져올 것

우리 쪽 근거 표기:
- `[R 행]` = `/jarvis/project/opticalnav_sim/README.md`의 행 번호.
- `[V 절]` = `docs/vln_integration.md`.
- `[S 절]` = `docs/simulator_comparison.md`.

분류:
- **(a) 이미 있음**.
- **(b) 쉽게 추가**: 우리 데이터만으로 순수 numpy/서버 옵션 수준에서 가능.
- **(c) 어렵거나 불필요**.

두 프로젝트 모두 GPL-3.0-or-later이므로, VisionSIM의 numpy 코드를 출처 표기와 함께 옮기는 것은 라이선스상 문제가 없습니다([R 1195], VisionSIM license 쪽).

**AOV 표기 주의.** 사용자 지시에는 우리 시뮬레이터에 aov(albedo/normal/instance/material)가 있다고 되어 있어 (a)로 둡니다. 다만 세 문서는 이를 확인해 주지 않습니다.
- README에는 albedo와 normal이 디노이저 안내용으로만 나옵니다 [R 634].
- `simulator_comparison.md` 1절은 분할을 "학습용 출력 없음", 노멀과 알베도를 "내부만"으로 적고 있습니다 [S 1절].
- 이 기능은 커밋 `d33aabe`와 `server.py`(view의 `"aov"`, `GET /v1/instances`)에만 있습니다. 그 커밋 메시지는 "Not yet run on the GPU"라고 적습니다.
- 아래에서 이런 항목은 **(a)\***로 표시합니다.

마찬가지로 `simulator_comparison.md` 2.1표의 "이벤트 카메라 없음"은 낡았습니다. README에 이벤트 카메라와 IMU가 있습니다 [R 1123–1124].

### 8.1 정답 모달리티

| VisionSIM 기능 | 분류 | 근거 (한 줄) |
|---|---|---|
| HDR 프레임(선형 EXR) | (a) | 서버가 선형 radiance/Stokes를 주고, `render_routes.py --format exr`가 half-float ZIP EXR 16채널을 씁니다 [R 497, R 1219] |
| 깊이 | (a) | 시선 축 거리(m), 레이 하나/픽셀, 512×384에서 약 1 ms [R 304, R 1188]. VisionSIM은 Blender 단위 Z |
| 노멀 | (a)\* + (b) | aov `normal`은 월드 노멀(코드 주석 "world normal")입니다. VisionSIM식 카메라 좌표 노멀은 `camera_to_world` 회전 하나로 바꿉니다 |
| 알베도(Diffuse Color) | (a)\* | aov `albedo` = 첫 표면의 diffuse albedo(디노이저 안내와 같은 계산) [R 634] |
| 인스턴스 분할 / 재질 ID | (a)\* | aov `instance`, `material` + `/v1/instances`. 정적 기하는 재질별로 병합되어 있어 물체 단위 분할은 움직이는 물체만 정확합니다(커밋 메시지) |
| 광류 정·역 | (b) | 정적 장면은 깊이 + 두 포즈로 재투영해 바로 계산합니다. 이벤트 카메라의 `events.warp`가 이미 같은 전방 splatting을 합니다 [R 1124]. 움직이는 몸체는 서버가 아는 instance 변환을 더해야 합니다 [R 1098] |
| 포인트 맵(월드) | (b) | 깊이 + 내부 매개변수 + `camera_to_world`로 역투영합니다(논문 §S.2.6 식 그대로) |
| 장면 흐름 / disparity | (b) | 위 광류와 포인트 맵에서 파생합니다(논문 방식). 리그의 기선은 보정 파일에 있습니다 [R 1095] |
| direct / indirect 분리 | (b) 부분 | `setMaxDepth(2)`가 "직접광까지"입니다 [R 308]. indirect = 전체 − direct(두 렌더의 차라 잡음이 더해짐) |
| diffuse / specular 분리, specular tint(Glossy Color) | (c) | `path_nocaustics` 적분기를 고쳐 로브별로 누적해야 합니다. VLN 입력에 필요한 근거도 아직 없습니다 |
| 온도 / 열 해석 | (c) | Cycles bake + 열 해석 + LWIR 셰이더가 통째로 필요합니다. 우리 대역은 RGB+NIR+편광이라 목표 밖입니다 |
| 프레임별 내부·외부 매개변수 | (a) | `state.camera_to_world`, `frame.intrinsics`, `frame.pose` [R 497, R 1077] |
| Nerfstudio `transforms.json` 내보내기 | (b) | 포즈와 내부 매개변수가 이미 있어 작성기만 필요합니다. 좌표 규약은 [R 503–508] |
| 어안(OpenCV fisheye) 메타데이터 | (c) 불필요 | 우리 렌즈는 OpenCV 12계수 원근 모델이고 리그 렌즈(Fujinon 6 mm)에 맞습니다 [R 1097] |

### 8.2 센서 에뮬레이션

| VisionSIM 기능 | 분류 | 근거 (한 줄) |
|---|---|---|
| RGB(샷·읽기 잡음, FWC, 양자화) | (a) | 우리는 전자 단위 EMVA 1288 + 실제 센서 수치 + 자동 노출 + ISP입니다 [R 1099–1114]. VisionSIM은 FWC가 상대 단위이고 공개 코드에 ISP가 없습니다 |
| 모션 블러 | (a) | 노출 동안의 포즈를 `shutter_path`나 `"motion"`으로 렌더합니다 [V 3.1, R 1112]. VisionSIM은 보간 프레임 평균 |
| 고속 카메라 | (a) | 같은 EMVA 모델에 짧은 노출을 주면 됩니다. 고속 센서 사양은 `SensorSpec` 하나로 추가합니다 [R 1096] |
| 스테레오 / 다중 리그 | (a) | 보정 파일 기반 다중 카메라 리그와 OAK-D 깊이 카메라(거리 제곱 잡음)가 있습니다 [R 1095, R 1122] |
| 수동 SPC(Bernoulli) | (b) | 선형 radiance에 `1−exp(−φ·factor)` 베르누이 샘플과 bitpack이면 됩니다. 20줄 정도의 numpy이고, 스케일은 `RESPONSIVITY`처럼 자유 상수 하나입니다 [R 1099] |
| dToF LiDAR(빔 추적, 검출 확률, 거리 잡음) | (a) | Ouster OS0/1/2 모델이 있습니다(유리, 거울 허상, 이중 반환) [R 1144] |
| SPAD 히스토그램(pileup, dead time, EWH/EDH, IRF) | (c) | 지금 리그에 SPAD LiDAR가 없습니다. VisionSIM도 공개판은 외부 SPCSim에 맡깁니다 |
| iToF | (b) | `simulate_measurements`(numpy, PCHIP 상관)를 우리 깊이 + aov albedo(또는 NIR 대역)에 옮기면 됩니다. 잡음은 우리 EMVA 모델로 더해 VisionSIM 공개판보다 나아집니다 |
| 이벤트 카메라 | (a) | EVK4/IMX636, 재투영 하위 프레임, 불응기, 누설, 샷 잡음, 지연이 있습니다 [R 1124] |
| 이벤트: 광수용기 대역폭(`cutoff_hz`), SCIDVS, centre-surround | (b) | 우리 README는 "저조도 광수용기 대역폭"을 미구현으로 적습니다 [R 1124]. v2e식 1차 저역통과는 픽셀 상태 하나만 더하면 됩니다 |
| IMU | (a) | BMI270, IEEE 952 잡음 밀도, 편향 랜덤 워크, 켜짐 편향 [R 1123] |
| IMU: 포즈 스플라인 미분으로 가속도·각속도 | (b) | 기록 재생 시 IMU가 "중력만, 회전 없음"이 되는 문제와 20 Hz 틱의 10 Hz 한계를 [R 1123]이 적습니다. VisionSIM의 `pose_interp` 2차 미분(Crassidis 이산화)을 기록 포즈에 적용하면 됩니다 |
| 열화상(마이크로볼로미터) | (c) | 온도장이 없으면 의미가 없습니다(8.1 온도 참조) |

### 8.3 파이프라인과 검증

| VisionSIM 기능 | 분류 | 근거 (한 줄) |
|---|---|---|
| 분산 렌더(서버 풀) | (b) | 우리 서버는 요청을 직렬로 처리합니다 [R 1189]. GPU나 호스트마다 서버를 띄우고 클라이언트 쪽에서 나누는 풀만 있으면 됩니다 |
| 키프레임 리매핑 | (c) 불필요 | 우리 시간은 Blender 키프레임이 아니라 로봇 월드 시계(20 Hz)입니다 [R 1133] |
| RIFE 프레임 보간 | (c) 불필요 | 논문도 HDR 비톤매핑 영상에서는 RIFE가 믿을 수 없다며 깊이 재투영을 권합니다(§S.2.7). 우리는 이미 그 방식으로 이벤트 하위 프레임을 만듭니다 [R 1124] |
| optimize-rate(광류 95% 분위 목표) | (a) 유사 | 이벤트 센서가 겉보기 움직임(px/1.5)으로 하위 프레임 수 K를 정합니다 [R 1124]. 기록 fps를 정할 때 같은 원리를 쓸 수 있습니다 |
| 설정 파일 load/dump | (a) 유사 | 로봇과 리그를 YAML로 정의하고 모르는 키는 오류로 냅니다 [R 1116] |
| Playblast(빠른 미리보기) | (a) | 솔리드·래스터 미리보기가 있습니다(512×384에서 5.7 ms) [R 181] |
| 실제 영상 → 센서 에뮬레이션(dataset migration) | (b) | `events.emulate`는 영상의 순수 함수입니다 [R 1124]. 실제 RGB 영상을 넣어 실제 EVK4 기록과 비교하는 VisionSIM식 검증(이벤트 수 ±%)이 바로 됩니다 |
| 센서별 sim-to-real 수치 검증 | (b) | 우리 쪽에 가장 큰 공백입니다(실측 비교 없음 [S 1절 "아직 안 한 검증"]). VisionSIM의 지표(이벤트 수 차이, iToF 위상 오차, 열 MAE, SPAD 검출률)를 그대로 본뜰 수 있습니다 |
| 조명 시나리오, 편광, NIR, 로봇 | (VisionSIM에 없음) | 우리에게만 있습니다 [V 3.1, R 1–14, R 1048–]. VisionSIM은 개루프 지각만 다룹니다(논문 §8) |

### 8.4 요약

먼저 가져올 만한 것은 세 가지입니다.
1. **IMU용 포즈 스플라인 미분**: 기록 재생 IMU 문제를 고칩니다.
2. **이벤트 광수용기 저역통과**: README가 미구현으로 적은 항목을 채웁니다.
3. **iToF와 수동 SPC 에뮬레이터 이식**: 깊이 + 알베도 + EMVA 잡음 위에 얹습니다.

검증 측면에서는 VisionSIM의 센서별 sim-to-real 비교 방식을 따라 하는 것이 가장 값집니다. 정답 쪽에서는 이미 있는 AOV를 GPU에서 확인하고 문서에 올리는 것, 그리고 깊이 재투영으로 광류와 포인트 맵을 만드는 것이 비용 대비 효과가 큽니다.

---

## 9. 읽지 못한 것

- 문서 첫 화면 showcase 영상과 프로젝트 페이지 영상의 내용(영상). 그래서 "유리컵이 깨지는 예"를 확인하지 못했습니다(5절).
- SPCSim 라이브러리 자체(기본값, 내부 모델).
- 논문 PDF의 그림 안 수치(HTML 본문과 캡션만 읽음). 논문 식 (1)은 HTML alttext에서 복원했습니다.
- 문서 쪽 node-graph JSON(컴포지터 노드 그림)은 그림 데이터라 읽지 않았습니다. 같은 내용을 코드(`simulate/nodes/*.py`, `exposed_include_*`)로 확인했습니다.
- `development.rst`와 `license.rst`는 개발·테스트 절차와 라이선스 문구라서 훑기만 했습니다(uv, `inv test`, 열 bake 테스트는 `--slow`).
