# Falcor VRAM 절감 (MARK10, 2026-12-20)

## 측정 조건
- 장면: r136 (blend_LOADFIX_CAFE_BUNDANG11_08_r136), 135° 시점, 640x480.
- 측정값: Falcor `scene.stats`의 `*MemoryInBytes` 항목 (`OPTICALNAV_STATS=1`이면 falcor_render.py가 MiB로 출력).
- 이 값은 장면 버퍼만 셉니다. 프로세스 전체 VRAM(nvidia-smi)이 아닙니다. 다른 사용자 작업이 같은 GPU에 있어서 nvidia-smi 값은 믿을 수 없었습니다.

## 결과 (MiB)

| 항목 | 전 | 후 | 방법 |
|---|---|---|---|
| texture | 1,627 | 316 | BC7(색, 노멀) / BC4(NIR) 압축 |
| tlas | 693 | 346 | VBuffer 패스 제거 |
| animation | 180 | 90 | 정적 장면이면 이전 프레임 행렬 버퍼 공유 |
| vertex / index | 853 / 121 | 877 / 122 | 안 건드림 |
| geometry (434만 인스턴스) | 232 | 232 | 안 건드림 |
| blas / tlas scratch | 329 / 104 | 333 / 104 | 안 건드림 |
| emissive | 27 | 52 | 해석적 조명을 메쉬로 내보내서 늘어남 |
| 합계 | 약 4,177 | 약 2,483 (−41%) | |

## 항목별 내용

1. **텍스처 압축**: `tools/compress_tex.py <falcor 장면 폴더> <출력 폴더> [bc7|bc1]`
   - nvtt nvcompress(`-nocuda`)를 씁니다.
   - `_nir` 텍스처는 BC4, 노멀은 BC7, 나머지는 BC7입니다(bc1 모드면 BC1).
   - 압축 전후 그림 차이: rel 0.0003, 블러 후 8비트 최대 차이 2.
   - 속도 차이는 측정 오차 안입니다.
   - Mitsuba 적용: Mitsuba 3 bitmap 텍스처는 압축 포맷을 지원하지 않아 그대로는 못 씁니다. 대신 해상도 제한이나 half/u8 저장이 가능한 대안입니다.

2. **TLAS 하나로**: Falcor는 rayTypeCount마다 TLAS를 따로 만듭니다(VBufferRT 1개, 경로 추적기 2개). 그래서 VBuffer를 빼고 경로 추적기가 1차 광선을 직접 쏘게 했습니다(화소 안 지터 포함).
   - 옵션: `OPTICALNAV_NO_VBUFFER=1`
   - 그림 차이: 지터 전후 평균 +0.45%(안티에일리어싱 효과).
   - Falcor에서만 생기는 문제라 Mitsuba와는 관계없습니다.

3. **애니메이션 행렬 공유**: Falcor 본체 `Source/Falcor/Scene/Animation/AnimationController.cpp`를 고쳤습니다. 애니메이션과 스키닝이 없으면 prev world / prev invT 행렬 버퍼를 현재 버퍼와 공유합니다.
   - 옵션은 없습니다(조건이 맞으면 자동).
   - 그림 차이 rel 0.0.
   - Falcor에서만 생기는 문제입니다.

4. 시도했다가 뺀 것: **정점 weld**는 1% 절감(890→882 MB)에 그쳤고 assimp가 segfault해서 뺐습니다.

## 계획 (안 해 봄)
- 정적 장면에서 TLAS 스크래치 해제(104 MB). 로봇이 움직이면 재빌드할 때 다시 할당해야 합니다.
- 정점 법선과 UV를 16비트로 저장(약 300 MB 예상).
- 지오메트리 인스턴스 데이터 축소(나뭇잎 복제 인스턴스).

## 파일
- falcor.patch: Falcor 업스트림(f1876d2) 대비 diff 전체. AnimationController.cpp 포함, 9개 파일.
- OpticalNavPT/: 경로 추적 패스.
- tools/: export, 변환, 렌더, 압축 스크립트. small/는 작은 테스트 씬입니다.
