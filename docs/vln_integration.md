# VLN 에이전트 서버에서 OpticalNav 시뮬레이터 호출하기

에이전트 서버가 시뮬레이터에 요청하는 데 필요한 것만 적었습니다. 에피소드, 지시문, 성공 판정은 시뮬레이터가 아니라 에이전트 서버 쪽 일입니다. 시뮬레이터는 "이 장면에서 이 카메라로 찍은 이미지"만 돌려줍니다.

## 1. 접속

- 렌더 서버는 HTTP이고 기본 포트는 `18770`입니다. 한 GPU에 서버 하나이고, 요청은 **한 번에 하나씩** 처리됩니다. 에이전트가 여러 개여도 한 요청에 `views`를 묶어 보내거나 순서대로 보내야 합니다.
- 서버는 기본적으로 `127.0.0.1`에서만 받습니다. 다른 기계(같은 공유기 안의 에이전트 서버)에서 부르려면 `--host 0.0.0.0`으로 띄웁니다. 두 가지 방식이 있습니다.

  ```bash
  # 신뢰하는 망(집, 연구실)에서 토큰 없이: 그 망의 누구나 이 서버를 쓸 수 있음
  python -m opticalnav_sim.server ... --host 0.0.0.0 --port 18770 --allow-no-token
  # 토큰을 걸기: 호출하는 쪽이 Authorization: Bearer <비밀값> 헤더를 붙임
  OPTICALNAV_SIM_TOKEN=<비밀값> python -m opticalnav_sim.server ... --host 0.0.0.0 --port 18770
  ```

  토큰 없이 열면 렌더뿐 아니라 `/v1/blend`(경로를 준 `.blend` 변환), `/v1/gpu/free`, `/v1/physics/refresh`도 열립니다. 토큰은 암호화되지 않으니 믿을 수 없는 망에서는 SSH 터널(`ssh -L 18770:127.0.0.1:18770 <gpu-host>`)을 쓰세요.
- **서버가 WSL2의 NAT 모드에서 돌면 `--host 0.0.0.0`만으로는 다른 PC가 닿지 못합니다.** Windows 쪽에서 `.wslconfig`의 `[wsl2]`에 `networkingMode=mirrored`를 넣고 WSL을 재시작하거나, `netsh interface portproxy`로 18770 포트를 WSL 주소로 넘기고 방화벽을 열어야 합니다.
- **Tailscale을 쓰면 서버 설정을 건드리지 않아도 됩니다.** 서버는 `127.0.0.1` 그대로 두고, 서버가 있는 Windows PC에서 Tailscale이 18770 포트를 tailnet으로 내보내게 합니다. WSL의 localhost 전달 기능이 서버까지 이어 주고, tailnet 구간은 WireGuard로 암호화되어 토큰이 필요 없습니다.

  ```powershell
  tailscale serve --bg --tcp 18770 tcp://localhost:18770
  ```

  이 서버(PC `desktop-00cl6bd`)는 이미 이렇게 설정되어 있어, 같은 tailnet의 에이전트 PC는 아래 주소로 부릅니다(이 PC에서 응답 확인, 2026-12-08).

  ```
  http://100.97.123.73:18770          # 또는 http://desktop-00cl6bd.tail4a062a.ts.net:18770
  ```

  주소를 코드에 박지 말고 환경변수로 받으세요: `OPTICALNAV_SIM_URL=http://100.97.123.73:18770` (`RenderClient()`가 이 변수를 읽습니다). 서버 PC가 바뀌면 이 주소도 바뀝니다. 같은 tailnet의 다른 기기도 접근할 수 있으니 막으려면 Tailscale ACL로 제한하세요. 확인: `curl $OPTICALNAV_SIM_URL/v1/status`.
- 호출하는 쪽에 필요한 것은 Python과 numpy뿐입니다. [`opticalnav_sim/client.py`](../opticalnav_sim/client.py)(표준 라이브러리 + numpy)의 `RenderClient`를 복사하거나 `pip install -e .`로 쓰면 됩니다.

## 2. 엔드포인트

| 엔드포인트 | 용도 |
|---|---|
| `GET /v1/status` | 서버가 지금 하는 일(장면 로드, 커널 녹화, 렌더). 첫 요청이 오래 걸릴 때 확인 |
| `GET /v1/scans` | 쓸 수 있는 장면 id (`blend_GEN_…`, `blend_REF_…` 등) |
| `GET /v1/blends` | 변환 가능한 `.blend` 목록 (`id`, `path`, `ready`) |
| `POST /v1/blend` | `{"id": …}`: 변환을 한 번 하고 장면을 연다. `{"scan", "variants"}`를 돌려줌 |
| `GET /v1/scans/<scan>/meta` | 카메라 장비, 시작 위치(`spawn`), 좌표 변환(`blend.origin_offset`), 사용 가능한 `variants_available` |
| `GET /v1/scans/<scan>/connectivity` | 이동 그래프. **`.blend`에서 온 장면에는 없고 오류를 돌려줍니다** |
| `POST /v1/render` | 이미지를 렌더 (아래) |
| `POST /v1/denoise` | 이미 찍은 이미지를 서버의 OptiX 디노이저로 처리 |
| `/v1/robot/*` | 서버가 가진 로봇 하나: 스폰, 센서와 카메라 화면, 주행 (6절) |

오류는 `{"error": "…"}`와 HTTP 오류 코드로 옵니다.

## 3. 렌더 요청

`POST /v1/render`, 본문 `{"views": [...], "stokes_dtype": "float16", "format": "raw"}`. 보통은 `RenderClient.render(views)`를 쓰면 됩니다.

```python
from opticalnav_sim import RenderClient
import numpy as np

c = RenderClient("http://<서버>:18770", timeout=3 * 3600, token="<비밀값>")
view = dict(
    scan="blend_GEN_whA2_packing_46200002", variant="base",
    camera_to_world=np.eye(4).tolist(),      # 4x4, 아래 4절의 좌표계
    width=640, height=480, hfov_deg=75.0,
    spp=128, seed=1, mode="rgb", denoise=True,
)
out = c.render([view])[0]
img = out["radiance"]                        # float, H x W x 3, 선형 RGB
```

| 필드 | 뜻 |
|---|---|
| `scan`, `variant` | 장면 id와 광학 변형 (`base` 또는 `active_polar`, 카메라 플래시) |
| `camera_to_world` | 4x4, 열 벡터 규약, 카메라는 **−z 방향을 봄**(OpenGL식) |
| `width`, `height`, `hfov_deg` | 해상도와 가로 시야각 |
| `spp`, `seed` | 샘플 수와 시드. 128 spp면 한 장이 약 0.5초 |
| `mode` | `"rgb"`는 `radiance`(선형 RGB), `"polar"`는 `s0`~`s3`(스토크스)를 돌려줌 |
| `denoise` | OptiX 디노이저 |
| `far_albedo_m`, `rr_depth` | 빠른 설정: `"far_albedo_m": [0, 0.001], "rr_depth": 2`를 넣으면 128 spp 한 장이 약 0.2초(2.5배). 카메라가 직접 보는 면은 그대로이고, 그 뒤 반사만 물체의 평균 반사율로 계산합니다(평균 밝기 차이 1% 이내, 2026-12-13 측정). 서버가 `OPTICALNAV_FAR_ALBEDO=1`로 떠 있어야 합니다 |
| `far_albedo` | `false`면 근사 없이 정확하게 렌더합니다. 안 넣으면 카메라에서 1~10 m보다 먼 픽셀의 뒤 반사에만 근사가 적용됩니다 |
| `preview`, `s3` | `"preview": false, "s3": false`면 `rgb`(uint8 미리보기)를 만들지 않아 한 장당 약 25 ms를 아낍니다. `radiance`를 직접 톤매핑하는 경우에 씁니다 |

여러 `views`를 한 요청에 담으면 결과가 같은 순서로 옵니다. 응답은 NPZ가 아니라 `application/x-opticalnav-arrays`(8바이트 헤더 길이 + JSON 헤더 + 원시 바이트)일 수 있으니 `RenderClient`를 쓰는 편이 안전합니다.

### 3.1 조명 시나리오와 모션 블러 (2026-12-14)

렌더 요청 view에 `"scenario"`를 넣으면 장면의 조명을 역할별로 바꿉니다. 역할은 장면 파일의 조명 메모(라벨, 물체 이름, 재질)로 나눕니다: `main`(천장 주조명), `task`(펜던트, 스탠드, 작업등), `decor`(장식, 간접, 줄조명), `sign`(유도등), `display`(화면, 간판), `daylight`(창 채광 대용 면광원), `fill`(장면을 고르게 밝히려 넣은 보조광).

| `scenario` | 내용 |
|---|---|
| `normal` | 그대로 |
| `day_lights_off` | 낮, 실내등 꺼짐(화면, 유도등은 켜짐) |
| `night` | 하늘과 태양 꺼짐, 실내등 켜짐 |
| `evening_ambient` | 주조명 꺼짐, 펜던트 60%, 장식 100%, 하늘 3% |
| `decor_only` | 밤, 장식조명과 화면만 |
| `dim` | 밤, 주조명 25%, 작업등 50%, 장식 100%, 보조광 25% |
| `after_hours` | 퇴근 후: 주조명 일부만 30%, 장식 30%, 하늘과 태양 꺼짐 |
| `dim_evening` | 아주 어두운 저녁: 해 없음, 하늘 1%, 펜던트 0.03%, 장식 0.15%, 주조명 꺼짐. JAI RGB는 최대 노출과 게인에서도 가구가 묻히고 플래시 NIR은 보임. 실제로 은은하게 켠 카페보다 훨씬 어두움 |
| `outage_night` | 밤 정전: 유도등과 비상등(주조명 중 강한 것의 15%, 12% 밝기)만 |
| `outage_day` | 낮 정전: 하늘, 태양, 유도등만 |
| `{"name": "random", "seed": N}` | 시드로 위 시나리오 중 하나를 고르고(normal 30%, night 15%, day_lights_off·evening_ambient 12%, dim 10%, 나머지 7%), 조명별 밝기 흔들기(±25%), 전구 고장(5%), 낮 밝기 변화를 줍니다. 같은 시드는 같은 결과 |

- `{"name": "night", "seed": N, "jitter": 0.2, "failures": 0.1, "levels": {"decor": 0}, "daylight": 0.3}`처럼 세부를 바꿀 수 있습니다. 태양은 `daylight`를 따라가고, `"sun": 0`처럼 따로 정할 수도 있습니다. view의 `light_scale`(조명 id별 배율)이 시나리오보다 우선합니다.
- `POST /v1/lighting {"scan"}`은 장면의 역할별 조명 수와 시나리오 목록, `{"scan", "scenario"}`는 그 장면에서 실제로 바뀌는 값(`light_scale`, `daylight`, `emergency`)을 돌려줍니다. 클라이언트: `RenderClient.lighting(scan, scenario)`.
- 시나리오를 바꿔도 커널 재녹화가 없습니다(GYEONGGI14_02, 640x480 128 spp: 시나리오 전환 직후 한 장 0.24초, normal과 같음). 광원 샘플링 표만 다시 만듭니다(0.01초).
- **조명 실험에는 `"camera": true`와 `"denoise": true`를 함께 쓰세요.** 기본 `rgb`(미리보기)는 프레임마다 상위 0.5% 밝기를 흰색에 맞춥니다. 그래서 dim이나 outage_night도 normal과 평균 밝기가 거의 같고 잡음도 없어, 조명 차이가 지워집니다.
  - 켜는 법: view에 `"camera": true`를 넣으면 `rgb`를 로봇 카메라 모델로 만듭니다. 세부 설정은 모델 이름 `"LucidTRI032S"`이나 `{"model", "exposure_s", "gain_db", "noise", "seed", "isp_exposure", "isp_gain", "motion", "previous_exposure_s"}`로 줍니다.
  - 응답: `exposure` = [초, dB]가 붙습니다. 한 장에 약 50 ms가 더 걸립니다.
- **JAI Fusion(RGB + NIR 프리즘 카메라)**: `"camera": "jai_fs1600d"` 또는 `"jai_fs3200d"`에 `"mode": "rgb", "bands": "both"`를 함께 넣습니다. 서버가 센서 원본 크기에서 노출, 잡음, 게인, 10비트 변환, 베이어 보간, 감마, 블랙레벨을 적용한 뒤 요청한 크기로 줄입니다.
  - 응답: `rgb`(uint8, 카메라 출력), `nir_camera`(uint8, NIR 카메라 출력), `nir_linear`(float32 0~1, 감마 전, 블랙레벨 제거), `exposure`와 `nir_exposure`([초, dB]). `radiance`와 `nir`은 렌더한 빛 그대로입니다.
  - 실제 로봇의 850 nm 램프로 찍으려면 `"flash_band": "nir"`에 `"flash_offset": [-0.155, -0.265, 0.19], "flash_beam": true`를 더합니다(위치와 빛 모양 모두 실제 사진에 맞춘 값, 오차 약 5 cm). 없으면 카메라 축 위의 고른 플래시입니다. 카메라가 낮으면 램프가 로봇 몸체 안에 들어갈 수 있으니 높이를 확인하세요(실제 로봇의 카메라는 0.93 m).
  - NIR을 직접 톤매핑하는 모델(NIRNav의 `nir_tonemap`)에는 `nir` 대신 `nir_linear`를 넣으세요. `nir_camera`에는 감마가 이미 들어 있습니다.
  - 설정: `{"model": "jai_fs1600d", "gamma": 0.45, "black_level": 16/1023, "max_exposure_s": 0.03, "max_gain_db": 24, "noise": true}`. 게인과 감마 범위는 데이터시트 값, 블랙레벨과 노출 상한은 가정값입니다.
  - 실제 카메라만큼 노이즈를 내려면 `"camera"`에 `"light": 0.056`을 더합니다. 기본값 1은 실제 로봇의 카메라보다 빛을 약 18배 많이 받습니다(사무실 19곳의 사진과 그 쌍둥이 장면을 비교한 값, 장소에 따라 0.047~0.070. 렌즈 조리개를 바꾸면 달라집니다).
- **잡음 모델**은 EMVA 1288 표준의 선형 카메라 모델입니다. 순서는 디노이즈된 렌더 → 센서 → ISP입니다.
  - 렌더러의 샘플링 잡음은 실제 빛이 아니므로 먼저 디노이저로 지웁니다. 그 평균 위에 카메라 잡음을 그립니다.
  - 픽셀별 계산:
    1. 색 필터 아래 밝기에 렌즈 주변 감광(cos⁴)을 곱합니다.
    2. 전자 수 = 감도 × 밝기 × 노출 시간.
    3. 샷 잡음: Poisson(전자 수 + 암전류). 암전류는 0입니다(LUCID 자료에 없음).
    4. 포화: 10,565 e⁻에서 자릅니다.
    5. 읽기 잡음: 정규분포, 2.11 e⁻.
    6. 아날로그 게인(0~24 dB) 뒤에 12비트로 양자화합니다.
  - 수치는 LUCID가 공개한 TRI032S(IMX265)의 EMVA 1288 측정값입니다.
  - 넣지 않은 것: 고정 패턴 잡음(PRNU, DSNU), 행/열 잡음, 핫픽셀, 롤링 셔터, ADC 비선형성, 온도 영향.
  - 자세한 식은 README의 "The noise model"에 있습니다.
- **자동 노출과 ISP**:
  - 자동 노출은 먼저 노출 시간을 30 ms까지 늘리고, 그래도 부족하면 게인을 24 dB까지 올립니다.
  - ISP는 디모자이크(Malvar), 화이트밸런스, sRGB 감마를 거칩니다.
  - ISP 출력 배율은 고정입니다(포화가 흰색). 머신비전 카메라처럼 디지털로 다시 밝히지 않으므로, 자동 노출이 상한에 닿은 방은 실제로 어둡게 나옵니다.
  - 휴대폰처럼 다시 밝히려면 `"isp_exposure": "auto"`를 넣으세요. 상위 1% 밝기를 흰색에 맞춥니다.
- 잡음은 view의 `seed`를 따릅니다. 같은 seed면 같은 잡음입니다.
- GYEONGGI14_02, 640x480 기준 평균 밝기(0~255)와 노출:

  | 시나리오 | 평균 밝기 | 노출 |
  |---|---|---|
  | normal | 120 | 30 ms, 1.6 dB |
  | dim | 113 | 15.8 dB, 잡음 늘어남 |
  | outage_night | 33 | 24 dB, 상한 |
  | decor_only | 15 | 24 dB, 상한 |
- 알려진 한계: 장식등만 켠 아주 어두운 장면은 128 spp에서 반짝이 잡음이 남습니다.

**모션 블러 (로봇이 움직일 때)**

`"camera": {"motion": {"velocity": [x, y, z], "angular_velocity": [x, y, z]}}`를 넣으면 노출 시간 동안 움직인 만큼 블러가 생깁니다. 단위는 m/s, rad/s이고 장면 좌표계(y가 위)입니다.
- 각 카메라의 `motion`은 `GET /v1/robot/cameras`가 로봇의 현재 속도로 계산해 줍니다. 그 값을 그대로 넣으면 됩니다.
- 노출이 `camera_to_world` 시점에 끝나도록 그 앞의 포즈들로 렌더합니다.
- 노출 시간은 아래 순서로 정합니다. 노출 시간에 맞는 게인은 자동으로 정해집니다.
  1. 직접 준 `exposure_s`
  2. 직전 프레임 응답의 `exposure[0]`을 `previous_exposure_s`로 준 값. 실제 카메라도 직전 프레임으로 노출을 정합니다.
  3. 둘 다 없으면 30 ms. 실내에서는 대부분 이 값에 닿습니다.
- 응답에 `motion_blur` = [초, 포즈 수]가 붙습니다. 블러가 0.75 px 미만이면 포즈 수는 1이고 정지 프레임으로 렌더합니다.
- 예: 30°/s로 회전하며 0.5 m/s로 이동하고, 512 px 폭에 30 ms 노출이면 약 8.5 px 블러, 포즈 8개입니다.
- 정지한 뒤에 추론하는 이산 행동 에이전트에는 블러가 생기지 않습니다. 블러를 실험하려면 이동 중에 찍어야 합니다.

직접 경로를 줄 수도 있습니다. view에 `"shutter_path"`(노출 동안의 `camera_to_world` 2~16개, 시간 순)를 넣으면 샘플을 포즈마다 나눠 렌더합니다.
- `spp`는 포즈 수의 배수여야 합니다.
- 포즈 수가 바뀌면 커널을 한 번 녹화합니다. 캐시가 있으면 수 초 걸립니다.
- 로봇 카메라(`hw.sim.SimWorld`)는 노출 시간과 움직임으로 이 경로를 자동으로 만듭니다.

## 4. 좌표계 (가장 틀리기 쉬운 부분)

- **`camera_to_world`는 변환된 장면의 Mitsuba 좌표계**(y가 위)로 줍니다. Blender 좌표 `b`에서 `p = L·b + T`이고 `L = [[1,0,0],[0,0,1],[0,-1,0]]`, `T = (ox, oz, oy)`입니다(`o`는 `meta.blend.origin_offset`). 변환 함수 예: `to_mitsuba` ([views.py](/mnt/d/opticalnav_goldpass/views.py)).
- **변환기를 고치면 `origin_offset`이 바뀝니다**(이번 주에 장면 틀의 원점을 카메라 기준으로 다시 잡았습니다). 장면 좌표를 에이전트 서버에 저장해 두지 말고, 장면을 열 때마다 `meta`의 `origin_offset`이나 `spawn`을 읽어 쓰세요.
- `meta.spawn`의 위치와 연결성 그래프는 "상태 좌표계" `(x, −y_dataset, 높이)`, z가 위, heading은 `π − yaw`입니다. 이 좌표계에서 카메라 행렬을 만드는 함수는 [`opticalnav_sim/frames.py`](../opticalnav_sim/frames.py)(`camera_at_position` 등)에 있습니다.
- `MatterSim` 호환 API(`opticalnav_sim.MatterSim.Simulator`)는 R2R 코드를 그대로 돌리기 위한 것이고 연결성 그래프를 씁니다. `.blend`에서 온 장면에는 그래프가 없으니 이동은 에이전트 서버가 정하고 **카메라 행렬을 직접 보내는 방식**(`RenderClient.render`, 또는 `Simulator.renderCamera`)이 맞습니다. `.blend` 장면에서 `MatterSim`의 `teleport`가 동작하는지는 확인하지 않았습니다.

## 5. 시간과 주의

- **새 장면의 첫 요청은 몇 분 걸립니다**: 장면 로드와 커널 녹화(해상도·spp 조합마다 한 번)로 3~6분, 아직 변환 안 된 `.blend`는 변환에 수 분~30분 이상입니다. 한 번 열린 뒤에는 한 장이 0.5~3초입니다. `timeout`을 길게(수 시간) 주고 `GET /v1/status`로 진행을 확인하세요.
- **한 장면에서는 해상도와 spp를 고정**하세요. 새 조합을 처음 쓸 때마다 커널을 다시 녹화합니다(수 분).
- 서버는 장면을 하나만 올려 둡니다(`--max-resident 1`). 장면을 바꿀 때마다 로드를 다시 합니다. 에피소드를 장면별로 묶어서 돌리세요.
- 뷰어(GUI)는 서버가 올려 둔 장면만 그리고(`resident_only`), 다른 장면이 올라오면 렌더를 멈춥니다. 뷰어가 GPU 장면을 되찾으려 경쟁하지 않지만, 에이전트의 요청은 여전히 올려 둔 장면을 교체합니다. 그래서 에피소드는 장면별로 묶으세요.
- 에이전트가 여럿이면 요청이 줄을 서서 처리됩니다. 병렬로 부르면 빨라지는 것이 아니라 대기만 늘어납니다.
- 깊이(depth): view에 `"depth": true`를 넣으면 이미지와 함께 `depth`(시선 축 방향 거리, 미터, float32, H×W, 장면 밖은 0)가 옵니다. `"renderer": "depth"`로 깊이만 받을 수도 있습니다(픽셀당 광선 하나, 녹화 없음).
- 같은 서버의 뷰어(`:18780`)가 같은 장면을 쓰고 있으면 그쪽 화면도 함께 영향을 받습니다. 시험용 요청이 뷰어를 흔들 수 있습니다.

## 6. 로봇 (같은 18770 포트)

로봇은 **렌더 서버가 하나** 가지고 있습니다. 뷰어와 에이전트와 스크립트가 같은 로봇을 보고 조작하는 클라이언트입니다(뷰어 없이도 동작). 로봇의 센서(카메라, LiDAR)는 서버가 직접 렌더합니다.

| 요청 | 뜻 |
|---|---|
| `POST /v1/robot/spawn` | `{"scene", "x", "y", "yaw_deg"}` (상태 좌표계, 바닥 높이는 서버가 찾음)와 선택 `"z"`, `"config"`, `"rig"`. 기존 로봇은 치워집니다 |
| `GET /v1/robot/state` | 센서 목록(`sensors`: 이름, 켜짐, 편광 여부, `render_size`, 마지막 프레임 번호 `seq`)과 로봇(`robot`: 위치, yaw, `roll_deg`, `pitch_deg`, 속도, 충돌, 바퀴별 `slip`, 바닥 재질 `material`, 바퀴 오도메트리 `odometry` {x, y, yaw_deg}와 실제 위치와의 차이 `odometry_error_m`) |
| `GET /v1/robot/pose?since=<pose_seq>&wait=<s>` | 로봇이 바뀔 때까지 기다리는 long-poll |
| `POST /v1/robot/sensors` | `{"hdr": true, ...}` 센서를 켜고 끔. **켠 센서만 렌더됩니다** |
| `GET /v1/robot/frame/<센서>.jpg` | 그 센서의 마지막 화면 (JPEG, 톤·ISP 적용) |
| `GET /v1/robot/points/<LiDAR>.bin` | LiDAR의 마지막 스캔 |
| `POST /v1/robot/control` | `{"mode": "ackermann", "linear": 0.5, "steering_deg": 10}`, `{"mode": "twist", "vx", "vy", "wz"}`, `spin`, `lateral`. 약 0.5초 안에 다시 보내지 않으면 멈춥니다 |
| `POST /v1/robot/drive` | `{"forward_m": 0.25}`, `{"back_m": 0.15}`, `{"turn_deg": 15}`(왼쪽이 +). 한 동작을 실제 시간을 기다리지 않고 끝까지 계산한 뒤 `{"moved_m", "turned_deg", "collided", "problem", "sim_s", "seconds"}`를 돌려줍니다. 5초(시뮬레이션 시간) 동안 못 움직이면 `"problem": "blocked"` |
| `POST /v1/robot/sensor_settings` | `{"name", "pass_spp", "target_spp", "scale", ...}` 센서별 렌더 설정 |
| `POST /v1/robot/despawn` | 로봇을 치움 |

```python
import json, time, urllib.request
base = "http://100.97.123.73:18770"
def call(path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=3600).read())

call("/v1/robot/spawn", {"scene": "blend_GEN_brickS_resto_47312901", "x": 2.0, "y": 1.0, "yaw_deg": 0.0})
call("/v1/robot/sensors", {"hdr": True, "12bit": True})
while not all(s.get("seq") for s in call("/v1/robot/state")["sensors"] if s["enabled"]):
    time.sleep(2)                      # 처음에는 장면 로드와 센서 크기마다 커널 녹화로 수 분
call("/v1/robot/control", {"mode": "twist", "vx": 0.3, "wz": 0.0})   # 계속 보내야 움직입니다
time.sleep(2)
jpg = urllib.request.urlopen(base + "/v1/robot/frame/hdr.jpg").read()
print(call("/v1/robot/state")["robot"])
```

주의:
- 로봇은 하나입니다. 다른 클라이언트(뷰어)가 보는 로봇과 같은 것이고, 센서 이름은 `GET /v1/robot/state`의 `sensors[].name`입니다.
- 로봇의 센서 렌더도 서버의 렌더 줄에 들어가고, 다른 장면에서 스폰하면 서버가 올려 둔 장면이 바뀝니다. 뷰어는 그때 렌더를 멈추고 "이 씬으로 돌아가기"를 보여 줍니다.
- 센서 프레임은 JPEG입니다. 편광(Stokes)이나 float 원본이 필요하면 `/v1/render`에 카메라 포즈를 직접 보내세요.
- 주행 녹화(`record`)는 뷰어 쪽 기능이라 이 API에 없습니다.

### 6.1 로봇 센서 카메라 값과 `/v1/render` 요청 예시

센서가 보는 화면을 `/v1/render`로 직접 받으려면 두 가지를 알아야 합니다: 카메라 값(크기, 시야각, 렌즈)과 카메라 포즈(`camera_to_world`).

**카메라 값** (현재 `hdr_12bit_mast_ouster` 리그와 `multi_cam_calibration.yaml` 보정 기준)

| | `hdr` (LUCID TDR054S) | `12bit` (LUCID TRI032S) |
|---|---|---|
| 센서 그림(picture) | 720 × 464 | 512 × 384 |
| 핀홀 렌더 크기(`width`×`height`) | **844 × 530** | **844 × 530** (로봇의 카메라가 한 크기를 같이 씁니다. 단독으로는 594 × 442) |
| 핀홀 `hfov_deg` | 78.522 | 85.668 (같은 크기 기준. 단독으로는 66.248) |
| fx, fy | 516.30, 516.06 | 455.18, 454.78 |
| cx, cy | 348.19, 231.51 | 268.66, 200.48 |
| 로봇 원점(yaw 0)에서의 `camera_to_world` | 아래 | 아래 |

```
hdr   [[-0.0034, 0.0049, -1.0, 0.0998], [0.0049, 1.0, 0.0048, 1.1874], [1.0, -0.0049, -0.0034, -0.0145], [0, 0, 0, 1]]
12bit [[-0.0248, 0.0238, -0.9994, 0.0829], [0.0023, 0.9997, 0.0237, 1.176], [0.9997, -0.0017, -0.0248, -0.0998], [0, 0, 0, 1]]
```

- **핀홀 렌더 크기가 센서 그림보다 큽니다.** 센서는 렌즈 왜곡(OpenCV 12계수)을 담으려고 더 큰 핀홀 이미지를 렌더한 뒤 센서 그림으로 다시 샘플링합니다. 왜곡 없는 핀홀 이미지로 충분하면 위 크기와 `hfov_deg`로 그대로 렌더해 쓰면 됩니다(센서와 같은 조건이면 센서가 이미 기록한 freeze를 쓸 가능성이 큽니다).
- **포즈 합성**: 로봇이 `GET /v1/robot/state`의 `robot`(`x`, `y`, `z`, `yaw_deg`)에 서 있으면 `camera_to_world = W · P · W⁻¹ · (원점의 camera_to_world)`입니다. `P`는 시뮬레이터 좌표계(z 위, x 앞, yaw는 반시계)에서의 로봇 4×4 포즈, `W = [[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]]`입니다. 서로 다른 포즈 두 개를 오프라인으로 만들어 이 식과 최대 오차 0.0으로 일치함을 확인했습니다. 롤·피치(`roll_deg`, `pitch_deg`)는 무시합니다.
- **`GET /v1/robot/cameras`** 는 이 값들과 현재 포즈, 바로 보낼 수 있는 `view`(로봇 몸체 `bodies` 포함)를 센서마다 돌려줍니다. 서버를 재시작해야 생기는 경로라 아직 이 서버에는 없을 수 있습니다.

```python
import numpy as np
from opticalnav_sim.client import RenderClient     # 또는 아래 HTTP 예시

import json, urllib.request
base = "http://100.97.123.73:18770"
c = RenderClient(base)
r = json.loads(urllib.request.urlopen(base + "/v1/robot/state").read())["robot"]
x, y, z, yaw = r["x"], r["y"], r["z"], np.radians(r["yaw_deg"])
W = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
P = np.eye(4); P[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]; P[:3, 3] = [x, y, z]
c2w0 = np.array([[-0.0034, 0.0049, -1.0, 0.0998], [0.0049, 1.0, 0.0048, 1.1874],
                 [1.0, -0.0049, -0.0034, -0.0145], [0, 0, 0, 1]])   # hdr, 로봇 원점
view = dict(
    scan="blend_GEN_brickS_resto_47312901", variant="base", mode="rgb",
    camera_to_world=(W @ P @ np.linalg.inv(W) @ c2w0).tolist(),
    width=844, height=530, hfov_deg=78.522,
    spp=128, seed=1, denoise=True,
)
out = c.render([view])[0]
img = out["radiance"]            # float, 530 x 844 x 3, 선형 RGB (mode="polar"면 s0~s3)
```

요청 본문만 직접 만들 때(`RenderClient` 없이)는 이렇게 보냅니다.

```json
POST /v1/render
{"views": [{"scan": "blend_GEN_brickS_resto_47312901", "variant": "base", "mode": "rgb",
            "camera_to_world": [[...], [...], [...], [0, 0, 0, 1]],
            "width": 844, "height": 530, "hfov_deg": 78.522, "spp": 128, "seed": 1, "denoise": true}],
 "stokes_dtype": "float16"}
```

응답은 NPZ이고 배열 이름이 `<키>_<뷰 번호>`입니다(`radiance_0`; 편광 모드는 `s0_0`…`s3_0`). 몇 가지 주의:
- **크기와 spp를 로봇 센서와 같게 두면** 이미 기록된 freeze를 재사용해 빠릅니다(`mode`와 조명 설정도 같아야 합니다). 다른 조합은 처음 한 번 몇 분 컴파일합니다. `spp`는 16의 배수로 주세요.
- 로봇 몸체를 같이 그리려면 `view["bodies"]`를 `GET /v1/robot/view?scene=<scene>`의 `bodies`로 채웁니다. 몸체 없이 요청하면 서버가 "몸체가 든 씬"을 쓰되 몸체를 씬 아래 1000 m에 치워 둡니다.
- `scan`이 서버가 올려 둔 장면과 다르면 서버가 장면을 바꿉니다(뷰어는 멈추고 돌아가기 버튼을 보여 줍니다).
