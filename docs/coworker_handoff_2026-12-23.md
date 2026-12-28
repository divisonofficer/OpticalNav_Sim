# OpticalNav 시뮬레이터 전달 문서: 최신 장면, RGB + 플래시 NIR, 카메라 ISP (2026-12-23)

## 먼저 볼 것

1. **장면부터 바꾸세요.** 드라이브의 `opticalnav-v0.2`(10월 6일)와 `opticalnav-sim-v1`(10월 27일)은 옛 장면입니다. 지금 쓸 것은 `OpticalNav_share/2026-12-15`의 18개와 `OpticalNav_share/2026-12-28`의 새 묶음입니다(아래 1절).
2. **플래시 NIR은 네 가지를 함께 켜야 나옵니다.** `variant="active_polar"`, `bands="both"`, `flash_band="nir"`, `mode="rgb"`. `flash_band`를 빼면 플래시가 RGB에만 켜집니다.
3. **학습과 평가에는 카메라 ISP를 거친 영상을 쓰세요.** 요청에 `"camera": {"model": "jai_fs1600d"}`를 넣으면 서버가 노출, 잡음, 감마까지 처리합니다.

## 1. 장면 받기

**[OpticalNav_share/2026-12-15](https://drive.google.com/drive/folders/1iU8bynTj2HxJX7iMHe6HPrs8ZIoFGaG5)** (링크가 있으면 열림, 장면 18개, 33.6 GB)

| 파일 | 내용 |
|---|---|
| `scenes/<장면>.tar` | 장면 하나. 메쉬와 이미지가 `scene.pack` 한 파일에 묶여 있어 빨리 읽힙니다 |
| `envmaps.tar` | 하늘 지도 |
| `manifest.json` | 장면별 등급, sha256, Blender 원본과의 색과 밝기 차이 |

| 장면 | 등급 | GB |
|---|---|---|
| `blend_REF_CAFE_GYEONGGI14_02_r116` | Gold | 2.8 |
| `blend_REF_CAFE_GYEONGGI14_03_r053` | Gold | 2.5 |
| `blend_REF_CAFE_GYEONGGI14_08_r144` | Gold | 2.8 |
| `blend_REF_CAFE_GYEONGGI14_10_r129` | Gold | 2.5 |
| `blend_REF_CAFE_GYEONGGI14_12_r074` | Gold | 1.9 |
| `blend_REF_CAFE_SEOUL9_07_r224` | Gold | 3.0 |
| `blend_REF_CAFE_SEOUL9_09_r246` | Gold | 2.0 |
| `blend_REF_PH70_r140` | Gold | 1.1 |
| `blend_REF_CAFE_BUNDANG11_01_r054` | Pass | 2.1 |
| `blend_REF_CAFE_BUNDANG11_06_r031` | Pass | 0.9 |
| `blend_REF_CAFE_BUNDANG11_10_r075` | Pass | 1.5 |
| `blend_REF_CAFE_BUNDANG11_11_r148` | Pass | 0.3 |
| `blend_REF_CAFE_GYEONGGI14_06_r117` | Pass | 1.1 |
| `blend_REF_CAFE_GYEONGGI14_07_r056` | Pass | 2.6 |
| `blend_REF_CAFE_GYEONGGI14_13_r126` | Pass | 2.1 |
| `blend_REF_CAFE_SEOUL9_01_r138` | Pass | 0.5 |
| `blend_REF_CAFE_SEOULGEUN10_01_r118` | Pass | 2.4 |
| `blend_REF_CAFE_SEOULGEUN10_04_r076` | Pass | 1.5 |

```bash
tar -xf blend_REF_CAFE_GYEONGGI14_02_r116.tar -C <저장소>/packs/blend-cache/scenes/
```

**[OpticalNav_share/2026-12-28](https://drive.google.com/drive/folders/1bUn8J-PYVAXq8E5H4mE0JTt-3K2XdWa9)** (링크가 있으면 열림, 2026-12-28에 추가)

- Gold/Pass 장면 35개, 파일 36개(`BUNDANG11_03`은 `r058`, `r070` 두 판). 위 18개와 합치면 54개 중 53개입니다. `GYEONGGI14_14`는 변환이 메모리 부족으로 실패해 빠졌습니다.
- 조명을 고친 `blend_REF_CAFE_GYEONGGI14_03_r053`이 하나 더 있습니다. **이 장면은 2026-12-15 것 대신 이것을 쓰세요.** 옛 것은 밝기와 노이즈가 다릅니다.
- `scenes/<장면>.tar`, `envmaps.tar`, `manifest.json`(등급, 크기, sha256). 이 폴더의 `manifest.json`에는 Blender 원본과의 색 차이가 없습니다.
- 36개 파일은 Blender 원본과 화면을 비교하는 검사를 하지 않았습니다. 이상한 장면은 알려 주세요.

2026-12-15의 나머지 17개는 장면 내용(`base.xml`)이 우리 것과 같습니다.

## 2. 렌더러

**코드:** https://github.com/divisonofficer/OpticalNav_Sim

직접 띄우는 경우:

- Mitsuba 3.9.1에 저장소 `mitsuba/`의 패치와 플러그인을 넣어 빌드합니다. 순서는 README의 *Environment setup*에 있습니다. 드라이브 README에는 b11이라고 적혀 있지만 지금 우리 서버는 b16입니다. 최소한 `path_nocaustics.cpp`, `cyclestex.cpp`, `rgb2nir.cpp`, `bandscale.cpp`는 저장소의 최신 파일로 빌드하세요.
- 우리 서버와 같은 설정으로 띄웁니다.

```bash
export OPTICALNAV_SCENEPACK=1 OPTICALNAV_RUNTIME_SETTINGS=1 OPTICALNAV_FAR_ALBEDO=1 \
       OPTICALNAV_DENOISE_GUIDES=1 OPTICALNAV_GLASS_NEE=1 OPTICALNAV_NIR_MATERIALS=1
python3.10 -m opticalnav_sim.server --port 18770 --modes polar,rgb --freeze-spp 64 \
    --max-resident 1 --envmaps <풀어 놓은 envmaps 폴더>
```

- NIR 재질 표는 2026-12-26부터 기본 켜짐입니다(`OPTICALNAV_NIR_MATERIALS=0`: 예전처럼 RGB 색에서만 계산). 표의 색 항(`affine_c`)은 새 `mitsuba/rgb2nir.cpp`가 필요합니다. 옛 빌드에서는 색 항 없이 돌고 로그에 `[nir] this rgb2nir has no affine_c`가 나옵니다.
- 새 장면의 첫 요청은 몇 분 걸립니다. `timeout`을 길게 주고 `GET /v1/status`로 진행을 보세요.
- 서버는 장면을 하나만 올려 둡니다. 장면별로 묶어서 돌리고, 한 장면 안에서는 해상도와 spp를 고정하세요. 조합이 바뀔 때마다 준비 시간이 듭니다.

## 3. RGB + 플래시 NIR 요청하기 (ISP 포함)

아래 코드는 2026-12-23에 우리 서버에서 돌려 확인했습니다.

```python
import numpy as np
from opticalnav_sim import RenderClient
from opticalnav_sim.frames import camera_at_position

c = RenderClient("http://127.0.0.1:18770", timeout=3 * 3600)
SCAN = "blend_REF_CAFE_GYEONGGI14_03_r053"

# 위치는 장면을 열 때마다 meta의 spawn에서 읽습니다 (x, y, 높이[m], 방향[도])
meta = c.meta(SCAN)
spawn = meta["spawn"][0]
pose = camera_at_position(spawn["position"], np.radians(spawn["heading_deg"]), 0.0, meta["camera"]["mount"])

view = dict(
    scan=SCAN, camera_to_world=np.asarray(pose).tolist(),
    width=512, height=384, hfov_deg=44.0,
    # --- RGB와 플래시 NIR을 한 번에 ---
    variant="active_polar",      # 카메라 플래시가 있는 변형. "base"면 플래시 없음
    mode="rgb",                  # 편광이 필요 없을 때. 편광은 "polar"
    bands="both",                # RGB와 NIR을 같은 광선으로 한 번에
    flash_band="nir",            # 플래시를 NIR에만. 빼면 RGB에만 켜짐
    # --- 품질 ---
    spp=64, denoise=True, max_depth=10, rr_depth=2,
    far_albedo=False,            # 근사 없이. NIR이 어두워지지 않게
    preview=False, seed=1,
    # --- 카메라 센서와 ISP ---
    camera={"model": "jai_fs1600d"},
)
out = c.render([view])[0]

rgb = out["rgb"]                 # uint8  H x W x 3  ISP를 거친 컬러 영상
nir = out["nir_camera"]          # uint8  H x W      ISP를 거친 NIR 영상 (감마 포함)
nir_linear = out["nir_linear"]   # float32 0..1      ISP의 감마 전, 블랙레벨 제거
```

### 무엇을 써야 하나

| 출력 | 내용 | 쓰는 곳 |
|---|---|---|
| `rgb` | 노출, 잡음, 게인, 10비트 변환, 베이어 보간, 감마까지 끝난 RGB | 모델 입력, 화면 표시 |
| `nir_camera` | 같은 처리를 거친 NIR | 모델 입력, 화면 표시 |
| `nir_linear` | NIR의 감마 전 값 | **톤매핑을 직접 하는 모델**(NIRNav의 `nir_tonemap`). 여기에 `nir_camera`를 넣으면 감마가 두 번 걸립니다 |
| `radiance`, `nir` | 렌더한 빛 그대로(선형). ISP 없음 | 직접 카메라 모델을 만들 때, 정답 데이터 |
| `exposure`, `nir_exposure` | 각 채널의 [노출 시간(초), 게인(dB)] | 기록, 노출 고정 |

`"camera"`를 빼면 ISP를 거치지 않습니다. 이때 서버가 주는 `rgb`는 매 장면 밝기를 자동으로 맞춘 미리보기라 **어두운 장면도 밝게 보입니다. 조명 실험에 쓰지 마세요.**

### ISP 설정

`camera`에 함께 넣습니다. 안 넣으면 괄호 안의 값입니다.

| 설정 | 뜻 |
|---|---|
| `gamma` (0.45) | 카메라 감마. 데이터시트 범위 0.45~1.0 |
| `max_exposure_s` (0.03), `max_gain_db` (24) | 자동 노출의 상한 |
| `exposure`, `nir_exposure` | `[초, dB]`로 노출을 고정. 플래시를 켠 것과 끈 것을 비교할 때 쓰세요. 자동이면 어두운 쪽을 게인으로 끌어올려 차이가 줄어 보입니다 |
| `noise` (true) | 센서 잡음 |
| `black_level` (16/1023) | 가정값. 완전히 어두운 화면이 0이 아니라 약 39(255 기준)로 나옵니다 |

블랙레벨과 노출 상한 30 ms는 실물로 잰 값이 아니라 가정입니다.

### 제대로 나왔는지 확인하는 법

같은 자리에서 잰 값입니다(GYEONGGI14_03, 512x384, 64 spp).

| 조건 | `nir` 평균 | `nir_camera` 평균 | NIR 노출 |
|---|---|---|---|
| 평소 조명, 플래시 켬 | 0.253 | 123 | 24 ms, 0 dB |
| 평소 조명, 플래시 끔 | 0.008 | 114 | 30 ms, **24 dB(상한)** |
| 밤 정전, 플래시 켬 | 0.243 | 121 | 26 ms, 0 dB |
| 밤 정전, 플래시 끔 | 0.000 | 39 (검정) | 30 ms, **24 dB(상한)** |

![RGB와 NIR: 위에서부터 평소+플래시, 평소+플래시 끔, 정전+플래시, 정전+플래시 끔](media/handoff_flash_nir.jpg)

- **평균 밝기만 보면 속습니다.** 플래시가 꺼져도 자동 노출이 끌어올려 114가 나옵니다. 실내에서 `nir_exposure`의 게인이 24 dB 가까이 올라가 있으면 플래시가 꺼져 있지 않은지 먼저 확인하세요(`flash_band`를 빼고 돌리면 23.6 dB가 나왔습니다).
- 플래시가 꺼진 NIR이 어두운 것은 정상입니다. LED 조명은 NIR을 내지 않는 것으로 두었습니다. NIR은 플래시, 햇빛, 백열등에서만 옵니다.
- 걸린 시간은 한 장에 플래시 켬 0.3초, 끔 0.2초였습니다(RTX 5090, 준비가 끝난 뒤).

### 조명 바꾸기

view에 `"scenario"`를 넣습니다: `normal`, `night`, `evening_ambient`, `dim`, `after_hours`(퇴근 후), `dim_evening`(RGB로는 가구가 잘 안 보이는 아주 어두운 저녁), `outage_night`(밤 정전), `outage_day`. 준비 시간 없이 바로 바뀝니다. 자세한 것은 [vln_integration.md](vln_integration.md) 3.1절에 있습니다.

## 4. 옛 결과와 비교할 때

- **유리가 있는 장면은 12월 23일부터 더 밝습니다.** 조명과 햇빛이 유리를 지나는 계산을 고쳤기 때문입니다. 이전 RGB, NIR과 숫자를 바로 비교하지 말고 같은 버전으로 다시 렌더하세요. 요청에 `"glass_nee": false`를 넣으면 이 규칙만 끌 수 있습니다.
- 12월 21일 이전 결과는 디노이저와 조명 샘플링 설정도 다릅니다.
- 결과를 저장할 때 git 커밋 번호, 장면 이름과 `base.xml`의 sha256, 요청 view를 함께 남겨 주세요.

## 5. 알려진 한계

- NIR 반사율은 측정값이 아니라 RGB와 재질 종류로 추정한 값입니다.
- 16 spp에서는 디노이저를 켜도 금속과 유리 근처에 얼룩이 남습니다. 데이터용은 64 spp 이상을 권합니다.
- 장면은 Blender로 만든 카페들입니다. 외부로 다시 배포하기 전에 담당자에게 확인해 주세요.
