# OpticalNav Polar Simulator와 기존 시뮬레이터 비교: 기능 축, 품질 축, 측정 방법

조사일: 2026-12-15(우리 시뮬레이터 칸은 2026-12-17 갱신: 분할·노멀·알베도 AOV, 이벤트·ToF·IMU 센서, JAI Fusion NIR, 롤링 셔터, NIR 재질, 속도 측정). 다른 시뮬레이터는 공식 문서, GitHub README, 원 논문(1차 출처)만 보고 적었습니다. 칸마다 `[번호]`로 아래 「출처」를 답니다. 우리 시뮬레이터 칸은 이 저장소의 README.md, docs/vln_integration.md와 코드에서 확인한 것만 적었습니다(`[R]` = README.md, `[V]` = docs/vln_integration.md).

표기:
- **문서에서 찾지 못함**: 공식 문서와 논문을 찾아봤지만 해당 기능이 나오지 않음. "없다"는 뜻이 아니라 "확인 못 함"입니다.
- **(미확인)**: 검색 결과 요약에서만 봤거나, 출처끼리 맞지 않거나, 추론한 값입니다.
- 문서는 버전마다 바뀝니다. Isaac Sim은 6.2.0 문서, Gazebo는 Harmonic(gz-sim 8, SDFormat 1.12) 문서, MuJoCo는 stable 문서 기준입니다.

---

## 1. 우리 시뮬레이터 요약 (저장소에서 확인한 사실)

| 항목 | 내용 | 근거 |
|---|---|---|
| 렌더러 | Mitsuba 3 경로 추적(GPU, OptiX), 직접 만든 적분기 `path_nocaustics`, dr.freeze로 커널 재사용 | [R] Performance, Environment setup |
| 분광 대역 | RGB와 근적외선(NIR)을 한 번에 렌더(`cuda_rgbn_polarized`) | [R] Conventions "Near-infrared band" |
| NIR의 성격 | **분광 렌더가 아닙니다.** 기본(2026-12-26부터)은 재질 클래스 표이고, 끄면(서버 `OPTICALNAV_NIR_MATERIALS=0` 또는 view `"nir_materials": false`) RGB 기본색에서 만든 의사 NIR(`dot(max(c,1−c), luma)`)입니다. 표를 쓰면 확산(pplastic) 표면이 재질 클래스별로 공개 분광 자료(USGS, KLUM, RGL, HyTexiLa)에 맞춘 식 `NIR = a + b·L + c·(max(R,G,B) − L)`(L은 밝기)를 텍셀마다 씁니다(일부 클래스는 상수). 파장은 850 nm가 기본이고, view `"nir_nm": 940`(`setNirWavelength(940)`)이면 940 nm 표를 씁니다(OAK-D Pro용). 시뮬 장면 재질을 실제로 측정한 값은 아닙니다. 광원 종류별 NIR 배율은 고정값입니다(LED 0, 백열 0.45, 주광 0.75, 940 nm에서는 주광 0.30) | [R] "Near-infrared band"; `data/nir_classes.json`, `tools/build_nir_table.py` |
| 편광 | 전체 Stokes S0–S3(RGB 3채널, NIR 1채널). DoLP와 AoLP 파생. 편광 플래시(`active_polar`) 지원 | [R] 개요, API |
| 깊이 | 서버 view 옵션 `"depth": true`, 렌더러 `"depth"`로 제공. MatterSim API의 `setDepthEnabled`는 오류를 냅니다 | [R] "Depth", API |
| PBR 채널 | 알베도, 월드 노멀, 인스턴스, 재질 인덱스를 view 옵션 `"aov"`로 출력합니다(float32/int32, 픽셀당 광선 1개). 거칠기, 금속성, BSDF 종류는 솔리드 미리보기의 색 필터와 픽셀 조회(`/v1/pick`)로만 볼 수 있습니다 | `server.py`의 `aov`; [R] "Solid filters" |
| 의미·인스턴스 분할 | 인스턴스와 재질 분할은 뷰 옵션 `"aov"`로 있음(인스턴스·재질 인덱스, 이름은 `GET /v1/instances?scan=`). 의미(semantic) 클래스 라벨은 없음 | 코드(2026-12-15 갱신) |
| LiDAR | Ouster OS0/OS1/OS2 모델. 빔 추적, 유리 투과, 거울 허상, 이중 반사, 검출 확률, 거리 잡음, 반사도 코드를 모델링. 반사도는 RGBN 변형의 NIR 채널(`rgb2nir`가 주는 의사 NIR)에서 계산한 단일 정적(monostatic) 반사율. 햇빛 잡음, 블루밍, 크로스토크는 없음 | [R] "Ouster LiDAR with its noise"; `server.py` 3434행 |
| 조명 시나리오 | 역할별(main, task, decor, sign, display, daylight, fill) 조명 제어. 시나리오: normal, day_lights_off, night, evening_ambient, decor_only, dim, outage_night(비상등), outage_day, random(시드). 환경맵 선택, 세기, 회전 | [V] 3.1절; [R] "Indoor lights and sky" |
| 카메라 센서 모델 | 실제 카메라 사양(JAI Fusion RGB-NIR(IMX252/IMX273 두 센서), LUCID TRI032S/IMX265, TDR054S/IMX490, FLIR BFS-51S5PC/IMX250MYR), EMVA 1288 수치 또는 데이터시트에서 계산한 값, 자동 노출(시간, 다음 게인), 샷 잡음, 읽기 잡음, 양자화, 베이어 디모자이크 ISP, 비네팅, OpenCV 12계수 렌즈 왜곡, 편광 센서의 4각 모자이크. JAI·LUCID·FLIR은 프레임마다 다시 밝히지 않는 고정 출력이라, 어두운 방은 어둡게 나옵니다(2026-12-17) | [R] "Sensor model", "Auto exposure", "ISP", "Lens"; `hw/cameras.py` |
| 센서 모델에 없는 것 | 롤링 셔터는 옵트인(`CameraSpec.readout_s`). 행·열 잡음, 핫픽셀, ADC 비선형성, 온도 영향도 없음. 암전류, DSNU, PRNU는 `datasheet` 프로필(LUCID TRI032S EMVA 1288 값)에서만 들어가고 기본 프로필은 0 (2026-12-16 갱신) | 코드 |
| 모션 블러 | view의 `shutter_path`(노출 동안의 포즈 2–16개)로 렌더. 로봇 카메라는 노출 시간과 움직임으로 경로를 자동으로 만듦. README "Not there yet"의 "motion blur"는 이 기능 이전 기록이라 낡았습니다 | [V] 3.1절; `hw/sim.py` |
| 행동 공간 | (1) MatterSim 호환 이산 그래프(R2R 형식). **연결성 그래프가 있는 팩에서만** 동작하고, `.blend`에서 온 장면에는 그래프가 없습니다. (2) 자유 카메라 포즈(`teleport`, `renderCamera`, `/v1/render`). (3) 연속 로봇: 서버가 가진 로봇 하나를 20 Hz로 구동(ackermann, twist, spin, lateral) | [R] API; [V] 4·6절 |
| 로봇과 물리 | Ranger Mini(4륜 조향), TurtleBot 4(차동 구동). 타이어 마찰원 동역학, 바퀴별 슬립, 오차가 있는 바퀴 오도메트리, 거친 지면의 롤·피치(스프링 서스펜션), 장면 재질에서 추정한 마찰. 밀린 물체는 MuJoCo 3.9로 계산. 팔(PiPER, Panda)은 운동학뿐 | [R] "Wheel dynamics", "Rough ground", "Pushed objects", "Arms" |
| 장면 | `opticalnav-v0.2` 16장면, R2R 형식 에피소드 3,100개(Infinigen 아파트). `opticalnav-sim-v1` 40장면(Infinigen 카페, 사무실, 상점 등, 그래프 없음). `.blend` 직접 변환(REF 장면) | [R] Quick start, Scene packs |
| 속도 (조건 포함) | 모두 RTX 5090. (a) 512×384, 16 spp, `base`, 서버 단독, 요청 3개 동시: 22.9 fps(편광/RGB 모드 미기재). (b) 뷰어, 16 spp 패스, `active_polar` 플래시 켬, 회전 중: 512×384 12.1 fps, 256×192 27.9 fps. (c) 512×384 편광 RGB+NIR(`cuda_rgbn_polarized`): 16 spp 0.13–0.14 s, 128 spp 0.8 s, 1024 spp 5.8–6.4 s/장. (d) 640×480 RGB 예시: 128 spp 약 0.5 s(근사 설정 시 0.2 s). 새 장면·해상도의 첫 프레임은 커널 기록에 수십 초–수 분 | [R] "Where a frame's time goes", "Moving"(Speed), "Measured: 1024 spp polarized renders"; [V] 3·5절 |
| 이미 한 검증 | (a) 데이터셋 프레임 재현: S0 평균 0.18925 대 0.18922, 8×8 블록 상관 0.99998, S1/S2 상관 0.954/0.925. (b) Blender Cycles 대비: 광원 수정 후 밝기 비 0.86–1.13(PH33, CS02, PH27), 절차적 바닥 무늬 상관 0.976. 다만 다른 장면(창 유리 너머 햇빛)에서는 Cycles가 1.4–2.8배 밝음. (c) EMVA 모델 자기 일관성: 평탄장 분산 581 대 581 counts². (d) LiDAR: 해석적 방 대비 4 cm 이내 | [R] Fidelity, "Mitsuba against Cycles", "Comparing with Cycles", "Sensor model", "Sensors" |
| 아직 안 한 검증 | **실제 촬영과의 비교는 없습니다.** README도 "센서 모델을 리그 녹화에 맞추기"를 미완료로 적습니다. 실제 로봇 sim-to-real 실험도 없습니다 | [R] "Not there yet" |

### 1.1 사용한 잡음 모델 (2026-12-15 추가)

카메라 잡음은 **EMVA 1288 표준의 선형 카메라 모델**[71]을 씁니다. 코드는 `hw.sensor.expose`이고, 렌더 요청의 `"camera": true`로도 켤 수 있습니다. 모자이크의 픽셀마다 아래 순서로 계산합니다.

| 단계 | 식 | TRI032S(IMX265) 값 |
|---|---|---|
| 픽셀에 닿는 빛 | `L` = 색 필터(편광 센서는 편광자까지) 아래 렌더 값 × 렌즈 주변 감광 cos⁴ | RGGB |
| 평균 전자 수 | `μe = R·L·t`, `R = RESPONSIVITY·감도·(픽셀/3.45 µm)²·(4/N)²` | 3.45 µm, f/4. `RESPONSIVITY` = 1e6 e⁻/s(렌더 값 1당). 렌더 값에 물리 단위가 없어 이 값 하나는 자유 상수 |
| 샷 잡음 + 암전류 | `ne ~ Poisson(μe + I_dark·t)` | `I_dark`: 기본 프로필 0, `datasheet` 프로필 2.79 e-/s(IMX265 EMVA 1288) |
| 포화 | `min(ne, full well)` | 10,565 e⁻ |
| 읽기 잡음(시간 암잡음) | `+ N(0, σr²)` | 2.11 e⁻ |
| 게인·ADC | `DN = black + ne/full well·(2^b − 1 − black)·10^(G/20)`, 반올림, 자름 | 12비트, 0–24 dB |

- **자동 노출**: 노출 시간을 먼저 30 ms까지 늘리고, 그다음 게인을 24 dB까지 올립니다. 목표 밝기는 범위의 0.27(LUCID 기본값)입니다.
- **ISP**: Malvar 디모자이크, 화이트밸런스, sRGB 감마를 거칩니다. 출력 배율은 고정입니다. 머신비전 카메라처럼 디지털로 다시 밝히지 않습니다.
- **순서**: 렌더 → OptiX 디노이저 → 센서 잡음 → ISP.
  - 경로추적의 샘플링 잡음은 빛이 아니라 계산 오차입니다. spp에 따라 줄고 반짝이(firefly)도 있어 통계가 다릅니다. 그래서 먼저 지우고, 그 평균 위에 카메라 잡음을 그립니다.
  - 디노이저는 선형 HDR 입력을 전제로 하므로 감마나 톤보다 앞에 둡니다.
- **모션 블러**: 카메라 속도(`"motion"`, 로봇의 twist에서 계산)와 노출 시간으로 노출 중 포즈들을 만들고, 그 포즈들에 샘플을 나눠 렌더합니다.
- **넣지 않은 것**: 행·열 잡음, 핫픽셀, ADC 비선형성, 온도 영향. (PRNU, DSNU, 암전류는 `datasheet` 프로필에서만 켜지고 기본은 0.)
- **검증 상태**: 평탄장 분산이 모델과 같다는 자기 일관성만 확인했습니다(581 대 581 counts²). 실제 TRI032S로 찍은 EMVA 측정과의 비교(4.3절)는 아직 없습니다.
- **조명 시나리오별 결과**(GYEONGGI14_02, 640×480, 0–255 평균):

  | 시나리오 | 평균 | 노출 |
  |---|---|---|
  | normal | 120 | 30 ms, 1.6 dB |
  | dim | 113 | 15.8 dB |
  | outage_night | 33 | 24 dB, 상한 |
  | decor_only | 15 | 24 dB, 상한 |

---

## 2. 기능 비교표 (capability matrix)

열이 많아 두 표로 나눕니다. 각 칸의 번호는 「출처」 목록입니다.

### 2.1 VLN·체화 AI 시뮬레이터

| 기능 | 우리 | Matterport3D Sim (R2R/RxR) | Habitat-Sim/Lab (VLN-CE) | AI2-THOR / RoboTHOR | iGibson 2.0 | OmniGibson / BEHAVIOR-1K |
|---|---|---|---|---|---|---|
| 영상 출처 | 합성(경로 추적) | **실제 촬영 파노라마의 투영** [1][2] | 3D 스캔 메쉬 렌더 [4] | 합성(Unity) [16] | 합성(재구성 기반 인터랙티브 장면) [22] | 합성(Omniverse) [25] |
| 렌더러 | 경로 추적 | 사전 계산한 큐브맵 투영(조명 모델 없음) [2] | Magnum 래스터화 [4]. v0.3.0에 PBR, IBL, HBAO 추가 [12] | Unity 게임 엔진, 품질 프리셋 기본 Ultra [16][17]. 래스터화 여부는 명시 안 됨 | PBR 래스터화, 섀도맵, 라이트 프로브, 미리 구운 광선 추적 앰비언트 [22] (래스터화는 추론, 미확인) | 광선 추적 또는 경로 추적(Omniverse RTX) [25] |
| RGB | 있음 | 있음 [1] | 있음 [8] | 있음 [16] | 있음 [24] | 있음 [27] |
| 깊이 | 서버 view 옵션 `"depth"` | 있음(깊이 스카이박스 필요) [1] | 있음 [8] | 있음, 미터 단위 [17] | 있음 [24] | 있음 [27] |
| 의미·인스턴스 분할 | 인스턴스·재질(`aov`). 의미 클래스는 없음 | 없음("향후 지원 가능") [1] | 의미(semantic) 센서 [8] | 의미, 인스턴스 [16] | 의미, 인스턴스, 재질 [22] | seg_semantic, seg_instance [27] |
| 노멀 | 월드 노멀 AOV(`aov`) | 문서에서 찾지 못함 | 센서 종류에 없음 [8] | 있음 [16] | 있음 [24] | 있음 [27] |
| 알베도·재질 AOV | albedo AOV와 재질 인덱스 AOV(`aov`) | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 재질 분할 [22] | 문서에서 찾지 못함 |
| 광류 | 없음 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 코드에만 있음 (미확인) [16] | 광류, 장면 흐름 [24] | flow [27] |
| IR/NIR/열화상 | **NIR(의사 NIR, 재질 클래스 근사는 옵션)** | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함(온도는 물체 상태일 뿐 센서 아님 [23]) | 문서에서 찾지 못함(온도는 물체 상태 [27]) |
| LiDAR | Ouster 모델(잡음, 이중 반사, 유리·거울) | 없음 | 문서에서 찾지 못함(1.0 논문은 "플러그인으로 구현 가능") [4] | 문서에서 찾지 못함 | 1빔, 16빔, 드롭아웃 잡음 [24] | 2D 스캔 센서(잡음 모델 선택) [27] |
| 편광 | **S0–S3, DoLP, AoLP** | 없음 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 |
| 이벤트 카메라, ToF, IMU, 레이더 | 이벤트(Prophesee EVK4, IMX636), iToF(Helios2, ADTF3175: 다중경로·거울 합성은 옵션), IMU(BMI270, 스플라인 입력은 옵션). 레이더 없음 | 없음 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 |
| 조명 제어 | 역할별 조명, 시나리오 9종, 환경맵 | 없음(촬영 영상 고정) | 점·방향광 설정을 실행 중 변경 [11]. 시각대: 문서에서 찾지 못함 | RandomizeLighting(밝기, 색상, 채도) [18]. ProcTHOR: 하늘 3개 시각대 [20] | 디자이너가 둔 천장 조명, 실행 중 시각대 제어 찾지 못함 [22] | 광원 객체(Dome 텍스처 포함) [28]. 시각대·무작위화 API 찾지 못함 |
| 이미지 잡음 | 물리 센서 모델(샷, 읽기, 양자화, 게인) | 없음 | 가우시안, 포아송, 소금후추, 스페클, Redwood 깊이 잡음 [9] | 문서에서 찾지 못함 | 깊이·LiDAR 드롭아웃만 [24] | 문서에서 찾지 못함 |
| 노출·자동 노출 | 있음(시간 후 게인) | 없음 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 |
| 모션 블러 | 있음(`shutter_path`) | 없음 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 |
| 렌즈 왜곡 | OpenCV 12계수 | 없음 | 어안(double sphere), 등장방형 센서 [8] | FOV만 [17] | 문서에서 찾지 못함 | 문서에서 찾지 못함 |
| 롤링 셔터 | 있음(옵트인 `readout_s`, 깊이 재투영 방식: 렌즈 왜곡 전에 행 묶음을 자름) | 없음 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 |
| 장면 데이터 | 16 + 40장면, `.blend` 변환 | 90개 건물, 파노라마 10,800장 [2]. R2R 지시문 21,567개 [2], RxR 126K [3] | HM3D, HSSD, MP3D, Gibson, Replica, ReplicaCAD 등 [13] | iTHOR 120장면 [21], RoboTHOR 89개 아파트 [19], ProcTHOR-10K [20] | 15장면, 108개 방 [22] | 50장면, 물체 9,000개 이상 [27] |
| 행동 공간 | 이산 그래프 + 자유 포즈 + 연속 로봇 | 이산 그래프(인접 지점으로 순간이동) [1] | VLN-CE: 전진 0.25 m, 회전 15°, 정지 [7]. 연속 상태, 벽 미끄러짐 [4] | 이름 붙은 이산 행동(크기 조절 가능), 격자 0.25 m [21] | 기본 연속(관절 속도), 이산 선택 가능 [24] | 연속 제어기(차동 구동, IK 등) [28] |
| 구동 잡음·오도메트리 | 타이어 슬립, 오도메트리 오차, 지면 기울기 | 없음 | PyRobot 구동 잡음 [10] | RoboTHOR: 이동·회전 가우시안 잡음 [19] | 문서에서 찾지 못함 | 문서에서 찾지 못함 |
| 물리 | 자체 주행 동역학 + MuJoCo(밀린 물체) | 없음 [7] | Bullet 강체 [13] | Unity 물리 [16] | Bullet [23] | PhysX 5: 강체, 변형체, 천, 유체 [25] |
| 보고된 속도 | RTX 5090, 512×384, 16 spp: 12.1–22.9 fps(설정별, 1절). 편광 RGB+NIR 1024 spp: 장당 5.8–6.4 s [R] | 약 1000 fps, RGB-D, 640×480, Titan X [1] | 1.0: RGB 128 px, 1프로세스 4,093 fps, 512 px 848 fps(Xeon E5-2690 v4 + Titan Xp) [4]. 2.0: 128×128 RGB-D 2대, GPU 8장 25,734 SPS [5] | ObjectNav 학습 145.5–179.4 FPS(RTX 2080 2장, 해상도 미기재) [16]. ProcTHOR 224×224 RGB, 8 GPU 8,599 FPS [20] | 1.0: 128×128 RGB 409.8 fps(하드웨어 미기재) [22]. 2.0: 512×512 RGB-D, GTX 1080 Ti, 125 steps/s [23] | RTX 3080, 128×128 RGB: 24 steps/s(81개 물체), 11 steps/s(621개) [26] |
| 발표된 sim-to-real | 없음 | Sim-to-Real VLN: 시뮬 SR 55.9% → 실제(지도 있음) 46.8%, 지도 없음 22.5% [15] | Sim2Real Predictivity: SRCC(SPL) 0.603 → 매개변수 조정 후 0.875 [14] | RoboTHOR ObjectNav: 쉬움 SR 55.3%(시뮬) → 33.3%(실제), SPL 38.1 → 3.5 [19] | iGibson 1.0 LiDAR PointGoal: 33% → 24% [22] | CollectTrash: 시뮬 약 40% → 실제 0%(학습 정책) [25] |

"우리" 열의 근거는 1절 표의 해당 행([R], [V], 코드 위치)입니다.

### 2.2 로봇·센서 시뮬레이터

| 기능 | 우리 | Isaac Sim | Gazebo Harmonic | MuJoCo | Genesis | CARLA | AirSim |
|---|---|---|---|---|---|---|---|
| 렌더러 | 경로 추적(Mitsuba 3) | RTX Real-Time 2.0(기본, 경로 추적 + DLSS), Interactive(경로 추적, 누적) [29] | ogre2 래스터화, OptiX는 실험적 [40]. VCT 전역 조명 [41] | OpenGL(유지보수 모드), Filament PBR 권장 [45]. MuJoCo Warp 광선 추적 배치 렌더러 [48] | 래스터화, 배치 렌더러, Luisa 광선 추적(구형), Nyx 경로 추적 [51][53] | UE 5.5(0.10.0, Lumen) [58]. 래스터화 | Unreal Engine [63] |
| RGB / 깊이 | 있음 / 서버 옵션 | 있음 / distance_to_camera, distance_to_image_plane [30] | camera, depth camera, RGBD [38] | rgb, depth, distance [46] | RGB, 깊이(백엔드별) [53] | 있음 / 있음 [56] | Scene / DepthPlanar, DepthPerspective [60] |
| 분할 | 인스턴스·재질만(의미 클래스 없음) | semantic_segmentation [30], instance(레지스트리 요약에서만 봄, 미확인) | 의미, 패놉틱/인스턴스 [39] | segmentation [46] | segmentation [53] | 의미, 인스턴스 [56] | Segmentation [60] |
| 노멀 | 월드 노멀 AOV(`aov`) | 가져온 문서에서 찾지 못함(미확인) | 문서에서 찾지 못함 | normal [46] | normals [53] | 문서에서 찾지 못함 | SurfaceNormals [60] |
| IR/NIR/열화상 | NIR(의사, 재질 클래스 근사는 옵션) | 문서에서 찾지 못함 [31] | 열화상 카메라(물체 온도 또는 열 텍스처) [44] | 문서에서 찾지 못함 | TemperatureGrid 센서 [55](열화상 카메라는 찾지 못함) | 문서에서 찾지 못함 | Infrared 영상 [60] |
| LiDAR | Ouster 모델 | RTX LiDAR, 투명·반사면 모델링. 다중 에코의 echoId는 항상 0(알려진 문제) [32]. 비시각 재질로 반사 강도 [33] | GPU LiDAR [38] | 레인지파인더만 [46] | Lidar(레이캐스터) [55] | ray_cast LiDAR: 대기 감쇠, 드롭오프, 잡음. 의미 LiDAR [56] | LiDAR(채널, 점/초, FOV 설정) [62] |
| 레이더 | 없음 | RTX Radar(RF 재질 반사율) [32] | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 있음 [56] | 문서에서 찾지 못함 |
| 편광 | **있음** | 문서에서 찾지 못함 [31] | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 |
| 이벤트 카메라 | 있음(EVK4, 광수용체 저역통과는 옵션) | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | DVS [56] | 문서에서 찾지 못함 |
| 이미지 잡음 | 샷, 읽기, 양자화, 게인(EMVA 수치) | ISP 파이프라인: 베이어 CFA, 가우시안 + 샷 잡음, 디모자이크, 톤 매핑 [30] | 픽셀별 가산 가우시안만 [39] | 문서에서 찾지 못함 | Nyx의 camera_profile로만 [54] | 문서에서 찾지 못함(카메라). GNSS/IMU 잡음 있음 [56] | NoiseSettings: 예술적 셰이더 잡음, 센서 모델 아님 [61] |
| 노출·자동 노출 | 있음 | f값, ISO, 노출 시간 [34]. 히스토그램 자동 노출(요약에서만 봄, 미확인) [35] | 문서에서 찾지 못함 | 문서에서 찾지 못함 | camera_profile [54] | manual 또는 histogram(기본) [56] | AutoExposureSpeed/Bias/Min/Max [61] |
| 모션 블러 | 있음 | 토글 있음(요약에서만 봄, 미확인) [35] | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | motion_blur_intensity 등 [56] | MotionBlurAmount(기본 0) [61] |
| 렌즈 왜곡 | OpenCV 12계수 | OpenCV 핀홀, 어안 [30] | Brown(k1–k3, p1, p2), 렌즈 투영 6종 [39] | Brown-Conrady + OpenCV 유리 모델, 어안 Kannala-Brandt [46] | 핀홀만(Nyx) [54] | lens_k, lens_kcube, 색수차 [56] | K1, K2, K3, P1, P2 [60] |
| 롤링 셔터 | 있음(옵트인 `readout_s`, 깊이 재투영 방식: 렌즈 왜곡 전에 행 묶음을 자름) | 있음(왜곡만, 블러 없음) [34] | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 | 문서에서 찾지 못함 |
| 조명·날씨 | 역할별 조명, 시나리오, 환경맵 | Dome 등 광원, Replicator 무작위화 [30] | 점·스팟·방향광, 실행 중 변경 [42] | 광원 여러 개 + 헤드라이트 [50] | 점·스팟·방향광 + HDRI(면광원 없음) [54] | 태양 고도·방위, 구름, 비, 안개 [57]. 단 0.10.0(UE5)에서는 날씨 고정 [58] | 날씨 8종, simSetTimeOfDay [62] |
| 물리 | 주행 동역학 + MuJoCo | PhysX 또는 Newton [36] | DART 기본 [43] | 일반화 좌표, 최적화 기반 접촉 [50] | 강체, FEM, MPM, PBD, SPH [51] | Chaos(0.10.0) [58] | 고주파 물리 엔진 [63] |
| 보고된 속도 | 위 2.1 참조 | Isaac Lab: GPU 8장, 환경 16,384개, 90만 FPS 이상(학습 처리량, 렌더 아님) [36] | 문서에서 찾지 못함 | MJX: 휴머노이드 65만–270만 SPS(설정별) [47] | v0.4.7 README: RTX 4090 한 장, Franka 4,300만 FPS(렌더 없음, 조건 미기재) [52]. 제3자 재현 0.29M FPS(1차 출처 아님) [80] | 문서에서 찾지 못함 | 문서에서 찾지 못함 |
| 발표된 sim-to-real | 없음 | 보행·문 열기(시각 기반은 찾지 못함) [36] | 문서에서 찾지 못함 | Playground: 64×64 RGB 집기 정책, 실제 12회 중 12회 성공 [49] | 찾지 못함 [51] | 문서에서 찾지 못함 | 문서에서 찾지 못함 |
| 상태 | 개발 중 | 유지 중 | 유지 중 | 유지 중 | 유지 중 | 유지 중 | **보관(archived)**, 후속은 Project AirSim [64] |

"우리" 열의 근거는 1절 표의 해당 행입니다. "유지 중"은 2026-12 기준 문서가 갱신되고 있다는 뜻입니다.

### 2.3 표에서 읽히는 것

- **편광**은 조사한 12개 시뮬레이터 중 우리만 지원합니다(문서 기준). **NIR**도 우리뿐이고, 가까운 것은 AirSim의 Infrared 영상과 Gazebo의 열화상 카메라입니다. 둘 다 근적외선 반사 렌더는 아닙니다.
- **경로 추적**은 Isaac Sim(RTX), OmniGibson(Omniverse 기반), Genesis(Nyx)에도 있습니다. VLN 벤치마크로 쓰이는 시뮬레이터(MatterSim, Habitat, AI2-THOR) 중에는 없습니다.
- **물리 기반 카메라 센서 모델**(전자 수 단위의 잡음, 자동 노출, ISP)은 우리와 Isaac Sim이 가장 가깝습니다. Isaac은 베이어, 가우시안 + 샷 잡음, 디모자이크, 롤링 셔터를 갖췄습니다. 우리는 EMVA 수치를 쓰고, 롤링 셔터는 옵트인(깊이 재투영 근사)입니다.
- **조명 시나리오**(정전, 비상등, 장식등만)는 다른 VLN 시뮬레이터에 없습니다. AI2-THOR의 RandomizeLighting, ProcTHOR의 시각대 3종, CARLA·AirSim의 시각대·날씨 정도가 비슷합니다.
- **약점**:
  - 같은 해상도에서 래스터 시뮬레이터보다 약 40–70배 느립니다. Habitat 1.0은 RGB 512 px, 1프로세스에서 848 fps(Titan Xp) [4]이고, 우리는 512×384, 16 spp에서 12.1–22.9 fps(RTX 5090)입니다. GPU 세대가 달라 실제 격차는 이보다 큽니다. 해상도를 낮추면 격차가 더 벌어집니다(Habitat 128 px 4,093 fps). spp를 올리면 몇 배씩 더 느려집니다. 2026-12-16 측정(512×384, 512 spp, RGB+NIR, 비편광, 3장면): 서버 기본 0.87–2.4 s, 빠른 설정(근사) 0.29–0.61 s/장(`docs/render_speed_512.md`).
  - 장면 수가 HM3D, ProcTHOR-10K보다 훨씬 적습니다.
  - 의미 클래스 라벨이 없습니다(인스턴스·재질 분할은 있음).
  - 실제 촬영과 비교한 검증이 없습니다.
  - 서버 하나가 요청을 한 번에 하나씩 처리합니다.

### 2.4 VisionSIM (센서 에뮬레이터, 2026-12-15 추가)

Wision Lab(UW–Madison, CMU, Portland State)의 VisionSIM은 CoRL 2026 논문입니다 [81][82]. 코드는 GPL-3.0입니다 [83]. 실사 렌더와 센서 에뮬레이션을 분리하는 구조입니다. Blender로 정답 프레임을 렌더하고 [82][84], 모달리티마다 물리 측정 모델을 씌웁니다.

| 항목 | VisionSIM | 우리 |
|---|---|---|
| 렌더러 | Blender(Cycles 여부 명시 없음), RPC 서버 [84] | Mitsuba 3 경로 추적 |
| 정답 라벨 | 깊이, 노멀, 광류(정·역), 분할, 재질, 포인트 맵, 직접·간접 조명, 알베도, 자세, 온도 [82] | 깊이, 월드 노멀, 알베도, 인스턴스, 재질 (`aov`) |
| RGB 센서 | 샷·읽기 잡음, 포화, 양자화, ISP, 모션 블러, 노출·게인 [82] | 같은 항목 + 자동 노출, 렌즈 왜곡, 편광 모자이크 |
| 그 밖의 센서 | 고속 카메라, 스테레오, IMU, 수동 단일광자, SPAD dToF, iToF, 이벤트, 열화상(LWIR) [82] | NIR(JAI Fusion 프리즘 RGB-NIR 포함), 편광, Ouster LiDAR, iToF, 이벤트, IMU |
| 시간 효과 | 고유 프레임률로 렌더하고 RIFE로 보간해 고속 하위 프레임 생성 [82][84] | 노출 동안 포즈 2–16개 |
| 데이터 | 실내 100장면, 정답 뷰 48만, 센서 8종(문서에는 "곧 공개") [84] | 수십 장면 |
| 로봇·행동 | 개루프 지각 평가, 행동 공간 없음 [82] | 이산 그래프, 연속 로봇 |
| sim-to-real | 센서 단위 비교 [82]: 열화상은 FLIR Boson 대비 실제 가열 범위의 7.6% 평균 절대 오차, iToF는 Chronoptics 대비 위상 오차 0.13 rad(40 MHz에서 약 5.3 cm), 이벤트 수는 Prophesee EVK4 대비 양 1.5%·음 5.8%, SPAD 0.221 대 실측 0.229, dToF 디지털 트윈은 RMSE를 약 1.53 m 낮춤(논문 PDF에서 확인) | 없음 |

읽히는 것:
- 센서 종류는 VisionSIM이 더 넓습니다(단일광자, SPAD dToF, 열화상, 고속, 스테레오).
- 편광, NIR, LiDAR, 조명 시나리오, VLN·로봇 연동은 우리 쪽에만 있습니다.
- VisionSIM은 센서마다 실제 장비와 비교해 검증했습니다. 우리에게 없는 것이 바로 이 검증입니다.

---

## 3. 비교 기준 제안

### 3.1 기능 축 (기능표의 행)

논문이나 보고서의 비교표에 넣을 행입니다. 각 행은 "있음/없음"과 "어떤 수준인지"를 함께 적습니다.

| 축 | 세부 행 | 우리 위치 |
|---|---|---|
| F1 렌더링 방식 | 래스터 / 하이브리드 광선 추적 / 경로 추적. 전역 조명, 유리·거울, 커스틱 | 경로 추적, 유리·거울(교란 변형) |
| F2 분광 대역 | RGB / NIR / 열화상 / 다중 분광 | RGB + NIR 동시(의사 NIR, 재질 클래스 근사는 옵션) |
| F3 편광 | 없음 / DoLP·AoLP만 / 전체 Stokes. 편광 광원 | 전체 Stokes, 편광 플래시 |
| F4 기하 센서 | 깊이 / LiDAR(잡음, 다중 반사, 반사도) / 레이더 | 깊이, Ouster 모델 |
| F5 정답 라벨 | 의미·인스턴스 분할, 노멀, 알베도, 광류, 박스 | 인스턴스·재질 분할, 노멀, 알베도, 깊이 있음. 의미 클래스, 광류, 박스 없음 |
| F6 카메라 센서 모델 | 잡음 모델의 종류(가산 가우시안 / 물리적 전자 수), 노출·자동 노출, 양자화 비트, ISP, 렌즈 왜곡, 비네팅, 모션 블러, 롤링 셔터 | 모두 있음(롤링 셔터는 옵트인, 행 묶음 근사) |
| F7 조명 제어 | 개별 광원, 역할 그룹, 시나리오(야간, 정전), 환경맵, 시각대, 무작위화 | 역할·시나리오·환경맵 |
| F8 행동 공간 | 이산 그래프 / 이산 연속 공간(VLN-CE) / 연속 속도 제어 | 셋 다(그래프는 일부 팩만) |
| F9 로봇 동역학 | 구동 잡음, 슬립, 오도메트리 오차, 지면 기울기, 충돌 | 있음 |
| F10 장면 | 장면 수, 출처(스캔 / 디자이너 / 절차 생성), 재질 정보(PBR 여부) | 수십 장면, Infinigen·Blender |
| F11 VLN 호환 | R2R/RxR 형식, MatterSim API, VLN-CE 형식, 평가 지표 | MatterSim API, R2R 형식, NE/OSR/SR/SPL |
| F12 인프라 | 병렬 환경 수, 헤드리스, 원격 서버, 라이선스 | 서버 1개당 요청 1개, GPL-3.0 |

### 3.2 품질 축

기능이 "있다"는 것과 "맞다"는 것은 다릅니다. 품질 축은 숫자로 비교합니다.

| 축 | 질문 | 주 지표 | 비교 대상 |
|---|---|---|---|
| Q1 사진 사실성 | 실제 사진과 얼마나 같은가 | 짝 있음: PSNR, SSIM, LPIPS. 짝 없음: FID, KID | 같은 공간의 실제 촬영 |
| Q2 물리적 정확성 | 같은 장면을 기준 렌더러가 그린 것과 같은가 | 상대 MSE, 평균 휘도 비, (HDR-)FLIP | Cycles, 고 spp Mitsuba, 해석해 |
| Q3 센서 잡음 통계 | 시뮬 카메라가 실제 카메라와 같은 잡음을 내는가 | EMVA 1288 수치(K, σd, 포화, SNR 곡선, 암전류, DSNU, PRNU) | 실제 카메라 측정, 데이터시트 |
| Q4 편광 정확도 | DoLP와 AoLP가 맞는가 | DoLP 절대 오차, DoLP 가중 AoLP 오차, 편광각별 PSNR | 편광 카메라 촬영 |
| Q5 NIR 정확도 | 재질별 NIR 반사율과 광원 NIR 성분이 맞는가 | 재질별 반사율 비, 순위 상관 | NIR 카메라, 분광계 |
| Q6 LiDAR 정확도 | 거리, 반환 여부, 반사도가 맞는가 | 빔별 거리 오차, 반환 일치율, 반사도 분포 거리, 하위 작업 성능 | 실제 Ouster 스캔 |
| Q7 속도 | 같은 품질에서 얼마나 빠른가 | 조건을 명시한 FPS, 품질을 맞춘 처리량 | 다른 시뮬레이터, 우리 설정끼리 |
| Q8 작업 수준 sim-to-real | 시뮬 성적이 실제 성적을 예측하는가 | SR, SPL, nDTW, SDTW, CLS의 차이, SRCC | 실제 로봇 |
| Q9 강건성 평가 능력 | 조명, 잡음, 블러, 오도메트리 변화에서 에이전트 성능을 잴 수 있는가 | 깨끗한 조건 대비 SR/SPL 하락, mCE식 정규화 | RobustNav식 영상 손상 |

---

## 4. 측정 방법

### 4.0 공통 준비: 실제 공간의 디지털 트윈

Q1, Q4, Q5, Q6, Q8은 **같은 공간의 실제 데이터와 시뮬 장면**이 있어야 합니다. 지금 저장소에는 이것이 없습니다. 준비할 것은 다음과 같습니다.

1. 실험실이나 복도 한 곳을 고릅니다. 메쉬와 재질을 만들어(스캔 + 수작업 재질, 또는 Blender 모델링) `.blend` → 팩으로 변환합니다.
2. 같은 로봇 리그(TRI032S, TDR054S, FLIR 편광 카메라, Ouster OS1)로 실제 공간을 촬영합니다. 포즈는 리그 보정 + AprilTag 또는 SfM(COLMAP 등)으로 정합합니다.
3. 조명 상태를 기록합니다(켜진 조명, 창 채광, 시각). 시나리오별(정상, 일부 소등, 야간)로 촬영합니다.
4. 실제 카메라의 raw(BayerRG12/24)를 저장합니다. 우리 ISP 코드(`hw.isp`)가 실제 raw도 그대로 처리하므로 시뮬과 실제를 같은 ISP로 비교할 수 있습니다 [R].

Kadian 등의 연구도 실제 실험실(CODA)과 그 스캔 복제본으로 이렇게 했습니다 [14]. Anderson 등도 같은 공간을 썼습니다 [15].

### 4.1 Q1 사진 사실성

**짝 있는 비교(같은 포즈).**
- 지표:
  - PSNR.
  - SSIM [65]: 국소 휘도, 대비, 구조 비교.
  - LPIPS [66]: 딥 특징 거리, 사람 판단에 보정됨.
- 비교는 두 층에서 합니다.
  - (a) 선형 raw 단계: 노출 정규화 후.
  - (b) ISP 출력 8비트 단계.
- 포즈 정합 오차에 PSNR은 민감합니다. LPIPS와 8×8 블록 상관(우리 Fidelity 검사에서 쓰는 지표 [R])을 함께 보고합니다.
- 정합 잔차(픽셀)를 같이 적습니다.

**짝 없는 비교(분포).**
- 지표:
  - FID [67]: Inception 특징의 가우시안 사이 Fréchet 거리.
  - KID [68]: MMD, 편향 없는 추정량이라 작은 표본에 적합.
- 실제 촬영 수백~수천 장과 시뮬 영상을 비교합니다.
- 다른 시뮬레이터도 **같은 종류의 실내 장면**으로 같은 실제 집합과 비교해야 공정합니다. 예를 들어 Habitat의 HM3D 렌더, AI2-THOR 렌더를 같은 실제 사진 집합과 비교합니다. 내용이 다르면 FID는 사실성보다 내용 차이를 잽니다.

**주의.**
- MatterSim은 실제 파노라마라서 이 축에서 상한입니다 [1].
- 대신 조명을 바꿀 수 없습니다. 이 차이를 표에 함께 적습니다.

### 4.2 Q2 물리적 정확성 (기준 렌더러 대비)

- **방법**: 같은 `.blend`, 같은 포즈를 Cycles와 우리 서버로 렌더합니다(`tools/cycles_compare.py`, Cycles 백엔드 [R]). 각 엔진의 고 spp(4096) 평균을 기준으로 둡니다.
- **지표**:
  - 선형 휘도 평균 비(지금 0.86–1.13, 장면에 따라 Cycles가 1.4–2.8배 밝음 [R]).
  - 채널별 비.
  - 상대 MSE.
  - FLIP [69] 또는 HDR 영상용 HDR-FLIP [70].
- **해석해 장면**: 단순 장면은 정답을 알 수 있습니다.
  - 흰 로 시험(white furnace test: 균일 환경광 속 반사율 1 물체가 배경과 같아야 함, 렌더링 분야의 일반 관행).
  - Cornell box.
  - 평면 위 Fresnel 반사(편광 포함).
- **기록 대상**: 장면별 차이의 원인(창 유리를 지나는 햇빛을 `path_nocaustics`가 버림 등 [R])을 함께 기록합니다. 품질 축은 숫자와 함께 "어디서 왜 다른가"를 적어야 쓸모가 있습니다.
- **다른 시뮬레이터에 적용**: Isaac Sim, OmniGibson처럼 경로 추적 모드가 있는 것은 같은 방식으로 잴 수 있습니다. 래스터 시뮬레이터는 기준 렌더러가 없으므로 Q1로만 비교합니다.

### 4.3 Q3 센서 잡음 통계 (EMVA 1288)

- **표준**: EMVA 1288 Release 4.0 [71].
  - Linear 문서가 정의하는 양: 양자 효율 η, 시스템 이득 K(DN/e⁻), 시간 암잡음 σd, SNR, 포화 용량, 절대 감도 문턱, 동적 범위, 암전류, DSNU, PRNU.
  - 광자 전달법: σy² = K²σd² + σq² + K(µy − µy.dark). 기울기에서 K를, 절편에서 σd²를 얻습니다.
  - Release 4는 편광 센서도 다룹니다.
- **절차**: 실제 카메라와 시뮬 카메라에 같은 절차를 적용합니다.
  1. 균일 광원(적분구 또는 확산판)으로 평탄장을 만들고, 노출 시간을 여러 단계로 바꿔 각 단계에서 프레임 쌍을 찍습니다.
  2. 같은 노출의 암흑 프레임을 찍습니다.
  3. 두 프레임 차의 분산으로 시간 잡음을, 여러 프레임 평균의 공간 분산으로 DSNU/PRNU를 구합니다.
  4. K, σd, 포화, SNR 곡선, 암전류(노출 시간 대비 암신호 기울기)를 얻습니다.
- **비교**: 실제 측정값, 제조사 데이터시트, 시뮬 측정값 세 줄을 나란히 둡니다.
  - 지금 우리는 데이터시트 수치를 넣고 자기 일관성(581 대 581 counts²)만 확인했습니다 [R].
  - **PRNU, DSNU, 암전류는 `datasheet` 프로필에서만 켜지고 기본은 0입니다.** 이 축에서는 프로필을 밝히고 재야 합니다.
- **자동 노출 동특성**: 밝은 방에서 어두운 방으로 갈 때 노출이 안정되기까지의 프레임 수와 궤적을 실제 카메라(LUCID 자동 노출)와 비교합니다.
- **다른 시뮬레이터**: Isaac Sim의 가우시안 + 샷 잡음 [30], Habitat의 가우시안·포아송 잡음 [9]도 같은 절차로 K와 σd에 해당하는 값을 뽑아 비교할 수 있습니다. 가산 가우시안만 있는 모델은 SNR 곡선의 기울기가 맞지 않습니다.

### 4.4 Q4 편광 정확도

- **실측 장비**: 편광 카메라(FLIR BFS-U3-51S5PC, IMX250MYR, 우리 모델에 있는 기종 [R]).
- **장면**:
  - (a) 재질 표본판(유광·무광 플라스틱, 금속, 유리, 페인트 벽)을 알려진 각도로 놓은 판.
  - (b) 트윈 공간 전체.
- **지표**:
  - S1/S0, S2/S0의 블록 상관(우리 Fidelity 검사와 같은 형식 [R]).
  - DoLP 절대 오차.
  - AoLP 오차: 180° 주기를 고려한 각도 차. DoLP가 낮으면 AoLP가 무의미하므로 DoLP > 0.05 같은 마스크나 DoLP 가중 평균을 씁니다.
  - 편광자 각도별(0°, 45°, 90°, 135°) 영상의 PSNR. Kondo 등은 편광 BRDF를 측정해 렌더한 장면과 실제 영상을 9개 편광각에서 비교해 **평균 PSNR 29 dB**를 보고했습니다 [78]. 이 숫자가 비교 기준점이 됩니다.
- **시뮬 쪽**: 렌더 Stokes가 아니라 **센서 모자이크를 거친 출력**(`isp.polarization`)을 비교합니다. 4각 픽셀이 서로 다른 곳을 보는 IFoV 오차가 가장자리에서 DoLP 0.21까지 생기기 때문입니다 [R].
- **선행 연구의 공백**:
  - Mitsuba 3 편광 렌더를 편광 카메라와 수치로 비교한 논문은 찾지 못했습니다(검색 범위 한정, 미확인).
  - Baek 등(SIGGRAPH Asia 2018)은 편광 SVBRDF를 측정했습니다. 실측 검증 방식은 확인하지 못했습니다 [79].
- **다른 시뮬레이터**: 편광이 없어 비교 대상이 없습니다. 이 축은 "우리만 측정 가능"으로 표시합니다.

### 4.5 Q5 NIR 정확도

- **먼저 밝힐 것**: 지금 NIR은 RGB에서 만든 경험식(의사 NIR)이거나, 옵션인 재질 클래스 근사(공개 분광 자료에 맞춘 식)입니다. 광원 NIR 배율은 고정값입니다 [R]. 둘 다 장면의 재질을 잰 값이 아니므로, 그 오차 크기를 아는 것이 목적입니다.
- **실측**:
  - (a) 재질 표본을 850 nm(또는 940 nm) 대역 필터를 단 단색 카메라와 RGB 카메라로 같은 조명에서 찍습니다.
  - (b) 가능하면 분광계로 400–1000 nm 반사율을 잽니다.
  - (c) 실내 광원(LED, 백열, 창 채광)의 NIR 성분을 분광계나 필터 카메라로 잽니다.
- **지표**:
  - 재질별 NIR/가시광 반사율 비.
  - 시뮬과 실제 사이의 순위 상관(Spearman).
  - 재질별 절대 오차.
  - 광원별 NIR 비의 오차.
- **응용 지표**: 같은 재질 표본을 LiDAR 반사도(OS1의 REFLECTIVITY)로도 재면 Q6과 연결됩니다. 우리 LiDAR 반사도가 RGBN 변형의 NIR 채널(`rgb2nir`의 의사 NIR)에서 나오기 때문입니다(`server.py` 3434행).

### 4.6 Q6 LiDAR 정확도

- **실측**: 같은 포즈에서 실제 Ouster OS1 스캔을 얻습니다(로봇을 세우고 여러 지점).
- **기하 지표**:
  - 빔별(채널, 방위각) 거리 오차의 중앙값과 분위수.
  - 반환/미반환 일치율(시뮬과 실제가 둘 다 반환한 비율, 한쪽만 반환한 비율).
  - 이중 반환 비율. 우리는 0.3–3%이고, 실제 OS0 데이터는 0.3%입니다 [R].
  - 거울 허상 비율.
  - 점구름 간 Chamfer 거리(일반 관행).
- **반사도 지표**: 재질별 REFLECTIVITY 코드의 분포 차이(히스토그램 거리)와 평균 오차를 봅니다.
- **하위 작업 지표**: LiDARsim은 기하 오차 대신 "시뮬로 학습, 실제로 평가"로 사실성을 쟀습니다.
  - SemanticKITTI 차량 분할 mIoU: CARLA 0.36, LiDARsim 0.79, 실제 0.81.
  - 레이드롭(반환 누락)을 학습한 모델이 무작위 드롭보다 낫다는 것도 보였습니다 [77].
  - 우리는 장애물 검출이나 지도 작성 같은 실내 작업으로 같은 방식을 쓸 수 있습니다.
- **다른 시뮬레이터**: CARLA(감쇠, 드롭오프, 잡음 [56]), Isaac RTX LiDAR(재질별 강도 [33]), iGibson(드롭아웃 [24])도 같은 절차로 잴 수 있습니다.

### 4.7 Q7 속도

- **보고 형식**: FPS만 쓰지 않고 다음을 모두 적습니다.
  - GPU, CPU.
  - 해상도, spp.
  - 출력 채널(RGB / RGB+NIR / 편광).
  - 디노이저 사용 여부.
  - 병렬 환경 수.
  - 정상 상태인지 첫 프레임인지(우리는 커널 기록에 수십 초–수 분 [R]).
  - 다른 시뮬레이터의 숫자도 이 형식으로 옮깁니다. 2.1, 2.2절의 속도 칸은 원문 조건 그대로입니다. 예: Habitat 2.0의 25,734 SPS는 128×128 RGB-D 카메라 2대, GPU 8장 [5].
- **품질을 맞춘 처리량**: 경로 추적과 래스터화는 FPS만으로 비교할 수 없습니다. 경로 추적은 spp에 따라 잡음이 줄고, 래스터화는 수렴할 정답이 없습니다.
  1. 수렴 기준 영상(4096 spp 등)을 만듭니다.
  2. 오차 ε(상대 MSE 또는 FLIP)에 도달하는 시간과 그 FPS를 잽니다.
  3. 우리는 spp별 오차 자료가 이미 있습니다. 예: 16/64 spp 디노이즈 오차 0.066/0.034 [R]. 이것으로 "ε = 0.05에서 몇 fps"를 표로 만들 수 있습니다.
  4. Isaac Sim Interactive(경로 추적 누적)처럼 같은 종류의 렌더러와는 이 기준으로 비교합니다.
  5. 래스터 시뮬레이터와는 Q1(실제와의 거리)이 같은 수준일 때의 FPS로 비교하거나, 둘을 따로 적습니다.
- **에이전트 처리량**: VLN 학습 비용은 "에피소드당 렌더 장수 × 장당 시간"입니다. R2R 그래프는 경로당 약 5단계, VLN-CE는 약 56단계입니다 [7]. 우리 0.25 m 격자는 약 230단계입니다 [R]. 행동 공간에 따라 같은 FPS라도 학습 시간이 크게 달라지므로, 이 숫자도 함께 적습니다.

### 4.8 Q8 작업 수준 sim-to-real

- **지표**:
  - SR, SPL [72]: SPL = (1/N) Σ Sᵢ·ℓᵢ / max(pᵢ, ℓᵢ).
  - NE(항법 오차).
  - nDTW, SDTW [73]: 참조 경로와의 DTW로 경로 충실도를 잼.
  - CLS [74]: 경로 포함률 × 길이 점수.
- **절차** (Kadian 등 [14]):
  1. 트윈 공간에서 지시문 집합(예: 30–50개)을 만듭니다.
  2. 여러 에이전트(Kadian 등은 9개)를 시뮬과 실제 로봇에서 같은 지시문으로 평가합니다.
  3. 에이전트별 (시뮬 성적, 실제 성적) 쌍의 피어슨 상관을 **SRCC**로 냅니다. 순위 상관도 허용됩니다.
  4. 시뮬 매개변수를 바꿔 가며 SRCC가 어떻게 바뀌는지 봅니다. Kadian 등은 벽 미끄러짐과 구동 잡음 배율만 바꿔 SRCC(SPL)를 0.603에서 0.875로, SRCC(성공)를 0.18에서 0.844로 올렸습니다 [14].
- **우리가 바꿀 매개변수**: 조명 시나리오, 카메라 센서 모델(켜기/끄기), 모션 블러, 타이어 마찰·슬립, 오도메트리 오차, 편광·NIR 입력 사용 여부. 이것이 우리 시뮬레이터의 기여를 보이는 실험이 됩니다. "센서 모델을 켜면 SRCC가 오른다"를 보이면 물리 기반 센서 모델의 가치가 숫자로 나옵니다.
- **비교 기준점**:
  - Anderson 등: VLN 시뮬 SR 55.9%, 실제(지도 있음) 46.8%, 지도 없음 22.5% [15].
  - RoboTHOR: ObjectNav 쉬움 SR 55.3% → 33.3%, SPL 38.1 → 3.5 [19].
  - 이 차이(gap)와 우리 차이를 같은 형식으로 나란히 적습니다.

### 4.9 Q9 VLN 강건성 축 (우리만 물리적으로 만들 수 있는 조건)

**선행 연구.**
- RobustNav [75]은 영상에 후처리로 손상을 입혔습니다.
  - 시각 손상: 디포커스 블러, 모션 블러, 스패터, 스페클 잡음(이 넷은 5단계), 저조도, 좁은 FOV, 카메라 균열.
  - 동역학 손상: 일정 운동 편향, 확률적 운동 편향, 운동 표류, 모터 고장.
  - 결과: 에이전트가 이런 손상에서 크게 성능이 떨어집니다. 증강과 자기지도 적응은 일부만 도움이 됩니다.
- ImageNet-C [76]는 15가지 손상 × 5단계로 mCE(기준 모델 오류로 나눈 손상 오류 평균)를 정의했습니다.

**우리 축.** 같은 손상을 영상 후처리가 아니라 **물리적으로** 만듭니다.

| 조건 | 우리 시뮬레이터에서 만드는 법 | 후처리 손상과의 차이 |
|---|---|---|
| 조명 변화 | `scenario`: normal → evening_ambient → dim → decor_only → outage_night [V] | 그림자, 광원 위치, 색온도가 함께 바뀜 |
| 저조도 잡음 | `"camera": true`로 자동 노출이 게인을 올려 잡음이 커짐. 상한(24 dB)에서 실제로 어두워짐 [V] | 잡음의 크기가 밝기에 따라 물리적으로 정해짐 |
| 모션 블러 | `"camera": {"motion"}`(로봇 속도, `/v1/robot/cameras`가 줌)와 노출 시간에서 자동 생성, 또는 `shutter_path` [V] | 깊이에 따라 블러 크기가 다름(시차) |
| 오도메트리 오차 | 바닥 재질 마찰, 슬립, 바퀴 오도메트리 [V] 6절 | 재질과 주행에 따라 오차가 생김 |
| 카메라 기울기 | 거친 지면에서 롤·피치 [R] | 실제 차체 운동 |
| 정전·비상등 | `outage_night`(유도등, 비상등만) [V] | 다른 시뮬레이터에 없는 조건 |

**측정.**
- 각 조건 단계별로 SR, SPL, nDTW 하락을 깨끗한 조건 대비로 냅니다.
- ImageNet-C처럼 기준 에이전트로 정규화한 평균(mCE식)으로 요약합니다.
- **타당성 점검**: 물리적 손상과 후처리 손상 중 어느 쪽이 실제 저조도·흔들림 조건의 성능 하락을 더 잘 예측하는지를 Q8의 SRCC로 비교합니다. 이것이 "물리 기반 강건성 평가가 필요한 이유"를 보이는 실험입니다.

---

## 5. 확인하지 못한 것과 주의

- **우리 깊이 출력**: 2026-12-15에 README와 [V]를 고쳐, 이제 문서도 깊이 출력이 있다고 적습니다.
- **Isaac Sim**: 노멀 annotator는 가져온 문서에서 찾지 못했습니다. 인스턴스 분할, 자동 노출, 모션 블러는 검색 요약에서만 봤습니다(미확인).
- **iGibson의 래스터화 여부**: 추론입니다. OmniGibson의 기본 RTX 모드는 문서에서 찾지 못했습니다.
- **ProcTHOR 속도표**: GPU 1장 큰 집 칸의 6,280 FPS는 같은 행의 다른 값과 맞지 않아 논문 오기로 보입니다(미확인). 그래서 표에는 넣지 않았습니다.
- **Habitat**:
  - 3.0 속도(로봇+휴머노이드 1,191 FPS, 환경 16개, GPU 1장)는 하드웨어와 해상도가 논문에 없습니다.
  - HDR 환경맵 기반 IBL은 API 문서 요약에서만 봤습니다(미확인).
- **Genesis**: 4,300만 FPS는 v0.4.7 README의 주장이고, 현재 README에는 없습니다. 재현 비판은 제3자 블로그(1차 출처 아님)입니다.
- **CARLA**:
  - LiDAR 강도 식(I/I₀ = e^(−a·d)로 보임)은 문서의 그림이라 확인하지 못했습니다.
  - 0.10.0(UE5)에서는 날씨가 고정입니다. 날씨 제어는 UE4 계열 기준입니다.
- **AirSim의 보관 날짜**: 확인하지 못했습니다.
- **nDTW 논문의 학회**: arXiv에는 NeurIPS 2019로 적혀 있고, 워크숍(ViGIL)인지는 확인하지 못했습니다.
- **Kondo 등**: CVPR이 아니라 ECCV 2020입니다.
- **RobustNav**: "마찰" 손상은 없습니다.
- **편광 렌더의 실측 검증**: Mitsuba 3 편광 렌더를 편광 카메라와 수치로 비교한 논문은 찾지 못했습니다.
- **우리 실측 검증**: 우리 시뮬레이터의 모든 sim-to-real 항목(Q1, Q3 실측, Q4–Q6, Q8)은 **아직 측정하지 않았습니다**.

---

## 출처

우리 시뮬레이터
- [R] `/jarvis/project/opticalnav_sim/README.md` (절 이름으로 인용)
- [V] `/jarvis/project/opticalnav_sim/docs/vln_integration.md`
- 코드: `opticalnav_sim/hw/cameras.py`(43행 암전류, 94행 IMX265), `opticalnav_sim/hw/sim.py`(`shutter_path`), `opticalnav_sim/server.py`(5320–5769행 depth)

VLN·체화 AI
1. Matterport3D Simulator README. https://github.com/peteanderson80/Matterport3DSimulator
2. Anderson et al., "Vision-and-Language Navigation: Interpreting visually-grounded navigation instructions in real environments," CVPR 2018. https://arxiv.org/abs/1711.07280
3. Ku et al., "Room-Across-Room: Multilingual Vision-and-Language Navigation with Dense Spatiotemporal Grounding," EMNLP 2020. https://arxiv.org/abs/2010.07954
4. Savva et al., "Habitat: A Platform for Embodied AI Research," ICCV 2019. https://arxiv.org/abs/1904.01201
5. Szot et al., "Habitat 2.0: Training Home Assistants to Rearrange their Habitat," NeurIPS 2021. https://arxiv.org/abs/2106.14405
6. Puig et al., "Habitat 3.0: A Co-Habitat for Humans, Avatars and Robots," ICLR 2024. https://arxiv.org/abs/2310.13724
7. Krantz et al., "Beyond the Nav-Graph: Vision-and-Language Navigation in Continuous Environments," ECCV 2020. https://arxiv.org/abs/2004.02857 , https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123730103.pdf
8. Habitat-Sim sensor API. https://aihabitat.org/docs/habitat-sim/habitat_sim.sensor.html
9. Habitat-Sim noise models. https://aihabitat.org/docs/habitat-sim/habitat_sim.sensors.noise_models.html
10. Habitat-Sim agent (PyRobot 구동 잡음). https://aihabitat.org/docs/habitat-sim/habitat_sim.agent.html
11. Habitat-Sim lighting setups. https://aihabitat.org/docs/habitat-sim/lighting-setups.html
12. Habitat-Sim v0.3.0 release. https://github.com/facebookresearch/habitat-sim/releases/tag/v0.3.0
13. Habitat-Sim README, DATASETS.md. https://github.com/facebookresearch/habitat-sim , https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md
14. Kadian et al., "Sim2Real Predictivity: Does Evaluation in Simulation Predict Real-World Performance?" IEEE RA-L 2020. https://arxiv.org/abs/1912.06321
15. Anderson et al., "Sim-to-Real Transfer for Vision-and-Language Navigation," CoRL 2020. https://arxiv.org/abs/2011.03807
16. Kolve et al., "AI2-THOR: An Interactive 3D Environment for Visual AI," arXiv 2017 (v4 2022). https://arxiv.org/abs/1712.05474 ; 코드 https://github.com/allenai/ai2thor
17. AI2-THOR initialization / environment state 문서. https://ai2thor.allenai.org/ithor/documentation/initialization/ , https://ai2thor.allenai.org/ithor/documentation/environment-state/
18. AI2-THOR domain randomization. https://ai2thor.allenai.org/ithor/documentation/objects/domain-randomization/
19. Deitke et al., "RoboTHOR: An Open Simulation-to-Real Embodied AI Platform," CVPR 2020. https://arxiv.org/abs/2004.06799 ; 문서 https://ai2thor.allenai.org/robothor/documentation/
20. Deitke et al., "ProcTHOR: Large-Scale Embodied AI Using Procedural Generation," NeurIPS 2022. https://arxiv.org/abs/2206.06994 ; https://papers.neurips.cc/paper_files/paper/2022/file/27c546ab1e4f1d7d638e6a8dfbad9a07-Paper-Conference.pdf
21. iTHOR scenes / navigation 문서. https://ai2thor.allenai.org/ithor/documentation/scenes/ , https://ai2thor.allenai.org/ithor/documentation/navigation/
22. Shen et al., "iGibson 1.0: a Simulation Environment for Interactive Tasks in Large Realistic Scenes," IROS 2021. https://arxiv.org/abs/2012.02924
23. Li et al., "iGibson 2.0: Object-Centric Simulation for Robot Learning of Everyday Household Tasks," CoRL 2021. https://arxiv.org/abs/2108.03272
24. iGibson 문서(renderer, environments). https://stanfordvl.github.io/iGibson/renderer.html , https://stanfordvl.github.io/iGibson/environments.html
25. Li et al., "BEHAVIOR-1K: A Benchmark for Embodied AI with 1,000 Everyday Activities and Realistic Simulation," CoRL 2022 (PMLR v205). https://proceedings.mlr.press/v205/li23a.html
26. Li et al., "BEHAVIOR-1K: A Human-Centered, Embodied AI Benchmark with 1,000 Everyday Activities and Realistic Simulation," arXiv 2024. https://arxiv.org/abs/2403.09227
27. OmniGibson 문서(sensors, scenes, object states). https://behavior.stanford.edu/omnigibson/sensors.html , https://behavior.stanford.edu/omnigibson/scenes.html , https://behavior.stanford.edu/omnigibson/object_states.html , https://behavior.stanford.edu/reference/sensors/scan_sensor.html
28. OmniGibson controllers, light_object.py. https://behavior.stanford.edu/omnigibson/controllers.html , https://raw.githubusercontent.com/StanfordVL/BEHAVIOR-1K/main/OmniGibson/omnigibson/objects/light_object.py

로봇·센서 시뮬레이터
29. Isaac Sim rendering modes (6.2.0). https://docs.isaacsim.omniverse.nvidia.com/6.2.0/reference_material/rendering_modes.html
30. Isaac Sim camera sensor (6.2.0). https://docs.isaacsim.omniverse.nvidia.com/6.2.0/sensors/isaacsim_sensors_camera.html ; Replicator 튜토리얼 https://docs.isaacsim.omniverse.nvidia.com/6.2.0/replicator_tutorials/tutorial_replicator_getting_started.html
31. Isaac Sim sensors index. https://docs.isaacsim.omniverse.nvidia.com/6.2.0/sensors/index.html
32. Isaac Sim RTX sensors (LiDAR, Radar). https://docs.isaacsim.omniverse.nvidia.com/6.2.0/sensors/isaacsim_sensors_rtx.html
33. Isaac Sim RTX non-visual materials. https://docs.isaacsim.omniverse.nvidia.com/6.2.0/sensors/isaacsim_sensors_rtx_materials.html
34. Omniverse cameras (노출, 롤링 셔터). https://docs.omniverse.nvidia.com/materials-and-rendering/latest/cameras.html
35. Omniverse RTX post-processing (검색 요약만 봄). https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx_post-processing.html
36. Mittal et al., "Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning," arXiv 2025. https://arxiv.org/abs/2511.04831 ; Isaac Sim 문서 첫 페이지 https://docs.isaacsim.omniverse.nvidia.com/latest/index.html
37. Isaac Sim environment assets (6.1.0). https://docs.isaacsim.omniverse.nvidia.com/6.1.0/assets/usd_assets_environments.html
38. Gazebo sensors 라이브러리. https://gazebosim.org/libs/sensors
39. SDFormat 1.12 camera.sdf, sensor.sdf. https://raw.githubusercontent.com/gazebosim/sdformat/sdf16/sdf/1.12/camera.sdf , https://raw.githubusercontent.com/gazebosim/sdformat/sdf16/sdf/1.12/sensor.sdf
40. Gazebo rendering 라이브러리. https://gazebosim.org/libs/rendering
41. Gazebo global illumination. https://gazebosim.org/api/sim/8/global_illumination.html
42. Gazebo light config. https://gazebosim.org/api/sim/8/light_config.html
43. Gazebo physics. https://gazebosim.org/api/sim/8/physics.html
44. Gazebo thermal camera. https://gazebosim.org/api/sensors/9/thermalcameraigngazebo.html
45. MuJoCo rendering. https://mujoco.readthedocs.io/en/stable/programming/rendering.html
46. MuJoCo XML reference. https://raw.githubusercontent.com/google-deepmind/mujoco/main/doc/XMLreference.rst
47. MuJoCo MJX. https://mujoco.readthedocs.io/en/stable/mjx.html
48. MuJoCo Warp. https://github.com/google-deepmind/mujoco_warp
49. Zakka et al., "MuJoCo Playground," arXiv 2025. https://arxiv.org/abs/2502.08844
50. MuJoCo overview, visualization. https://mujoco.readthedocs.io/en/stable/overview.html , https://mujoco.readthedocs.io/en/stable/programming/visualization.html
51. Genesis GitHub. https://github.com/Genesis-Embodied-AI/Genesis
52. Genesis v0.4.7 README. https://raw.githubusercontent.com/Genesis-Embodied-AI/genesis-world/v0.4.7/README.md
53. Genesis rendering 문서. https://genesis-world.readthedocs.io/en/latest/user_guide/rendering/index.html
54. Genesis Nyx supported features. https://genesis-embodied-ai.github.io/genesis-nyx/latest/user_guide/supported_features.html
55. Genesis sensing 문서. https://genesis-world.readthedocs.io/en/latest/user_guide/sensing/index.html
56. CARLA sensors reference. https://carla.readthedocs.io/en/latest/ref_sensors/
57. CARLA Python API (WeatherParameters). https://carla.readthedocs.io/en/latest/python_api/
58. CARLA 0.10.0 release. https://carla.org/2024/12/19/release-0.10.0
59. Dosovitskiy et al., "CARLA: An Open Urban Driving Simulator," CoRL 2017. https://arxiv.org/abs/1711.03938
60. AirSim image APIs. https://microsoft.github.io/AirSim/image_apis/
61. AirSim settings. https://microsoft.github.io/AirSim/settings/
62. AirSim APIs. https://microsoft.github.io/AirSim/apis/
63. Shah et al., "AirSim: High-Fidelity Visual and Physical Simulation for Autonomous Vehicles," FSR 2017. https://arxiv.org/abs/1705.05065
64. Microsoft Research, Aerial Informatics and Robotics Platform(보관 공지). https://www.microsoft.com/en-us/research/project/aerial-informatics-robotics-platform/

지표·방법
65. Wang et al., "Image quality assessment: From error visibility to structural similarity," IEEE TIP 13(4), 2004. https://ece.uwaterloo.ca/~z70wang/research/ssim/
66. Zhang et al., "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric" (LPIPS), CVPR 2018. https://arxiv.org/abs/1801.03924
67. Heusel et al., "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium" (FID), NeurIPS 2017. https://arxiv.org/abs/1706.08500
68. Bińkowski et al., "Demystifying MMD GANs" (KID), ICLR 2018. https://arxiv.org/abs/1801.01401
69. Andersson et al., "FLIP: A Difference Evaluator for Alternating Images," Proc. ACM CGIT 2020. https://github.com/NVlabs/flip
70. Andersson et al., "Visualizing Errors in Rendered High Dynamic Range Images" (HDR-FLIP), Eurographics Short Papers 2021. https://research.nvidia.com/publication/2021-05_HDR-FLIP
71. EMVA Standard 1288 Release 4.0 (Linear), 2021. https://www.emva.org/wp-content/uploads/EMVA1288Linear_4.0Release.pdf
72. Anderson et al., "On Evaluation of Embodied Navigation Agents" (SPL), arXiv 2018. https://arxiv.org/abs/1807.06757
73. Ilharco et al., "General Evaluation for Instruction Conditioned Navigation using Dynamic Time Warping" (nDTW, SDTW), 2019. https://arxiv.org/abs/1907.05446
74. Jain et al., "Stay on the Path: Instruction Fidelity in Vision-and-Language Navigation" (CLS), ACL 2019. https://arxiv.org/abs/1905.12255
75. Chattopadhyay et al., "RobustNav: Towards Benchmarking Robustness in Embodied Navigation," ICCV 2021. https://arxiv.org/abs/2106.04531 ; https://github.com/allenai/robustnav
76. Hendrycks & Dietterich, "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations" (ImageNet-C), ICLR 2019. https://arxiv.org/abs/1903.12261
77. Manivasagam et al., "LiDARsim: Realistic LiDAR Simulation by Leveraging the Real World," CVPR 2020. https://arxiv.org/abs/2006.09348
78. Kondo et al., "Accurate Polarimetric BRDF for Real Polarization Scene Rendering," ECCV 2020. https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123640222.pdf
79. Baek et al., "Simultaneous Acquisition of Polarimetric SVBRDF and Normals," ACM TOG (SIGGRAPH Asia) 2018. https://vclab.kaist.ac.kr/siggraphasia2018p2/
80. (1차 출처 아님) Genesis 속도 재현 블로그. https://stoneztao.substack.com/p/the-new-hyped-genesis-simulator-is

VisionSIM
81. VisionSIM 프로젝트 페이지(Wision Lab). https://wisionlab.com/project/visionsim/
82. Jungerman et al., "VisionSIM: Beyond Idealized Sensors — A Multi-Modal Simulator for Robot Perception," CoRL 2026, arXiv:2611.08368. https://arxiv.org/abs/2611.08368
83. VisionSIM GitHub. https://github.com/WISION-Lab/visionsim
84. VisionSIM 문서. https://visionsim.readthedocs.io/en/latest/
