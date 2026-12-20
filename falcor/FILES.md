# 복사한 파일 목록

원본: 3090 로컬 디스크 `/root/opticalnav_falcor`. 셸이 멈춘 상태라 Read/Write 도구로만 복사했다.
검증 방법: 쓴 파일을 다시 읽어 줄 수와 마지막 줄을 원본과 비교. 바이트 단위 비교(cmp, sha1)는 셸이 없어 못 했다
(탭, 줄 끝 공백, CRLF 여부는 확인 못 함).

| 대상 경로 | 원본 경로 | 줄 수 | 검증 |
|---|---|---|---|
| OpticalNavPT/OpticalNavPT.cpp | /root/opticalnav_falcor/src/Source/RenderPasses/OpticalNavPT/OpticalNavPT.cpp | 378 | 검증 OK |
| OpticalNavPT/OpticalNavPT.h | /root/opticalnav_falcor/src/Source/RenderPasses/OpticalNavPT/OpticalNavPT.h | 109 | 검증 OK |
| OpticalNavPT/OpticalNavPT.rt.slang | /root/opticalnav_falcor/src/Source/RenderPasses/OpticalNavPT/OpticalNavPT.rt.slang | 665 | 검증 OK |
| OpticalNavPT/CyclesNodes.slang | /root/opticalnav_falcor/src/Source/RenderPasses/OpticalNavPT/CyclesNodes.slang | 356 | 검증 OK |
| OpticalNavPT/CMakeLists.txt | /root/opticalnav_falcor/src/Source/RenderPasses/OpticalNavPT/CMakeLists.txt | 12 | 검증 OK |
| tools/export_scene.py | /root/opticalnav_falcor/export_scene.py | 155 | 검증 OK |
| tools/to_falcor.py | /root/opticalnav_falcor/to_falcor.py | 407 | 검증 OK |
| tools/falcor_render.py | /root/opticalnav_falcor/falcor_render.py | 57 | 검증 OK |
| tools/opticalnav.pyscene | /root/opticalnav_falcor/opticalnav.pyscene | 115 | 검증 OK |
| falcor_changed/Source/RenderPasses/CMakeLists.txt | /root/opticalnav_falcor/src/Source/RenderPasses/CMakeLists.txt | 48 | 검증 OK |

OpticalNavPT/ 폴더의 파일 목록은 Glob을 쓸 수 없어 OpticalNavPT/CMakeLists.txt의 `target_sources`(위 4개 파일)로 정했다.
그 밖에 폴더에 다른 파일이 있는지는 확인 못 함.
최상위 `*.py`, `*.md` 중 다른 손으로 쓴 스크립트가 있는지도 목록을 못 떠서 확인 못 함
(`README.md`, `compare.py`는 없음을 확인).

## falcor_changed (Falcor 원본에서 고친 파일)

- `Source/RenderPasses/CMakeLists.txt`: 13번째 줄 `add_subdirectory(OpticalNavPT)` 추가 (MinimalPathTracer 다음).
- 그 밖의 Falcor 원본 수정: 확인 못 함 (셸이 멈춰 git diff를 못 돌림).
  참고: 로컬 master와 origin/master가 같은 커밋(f1876d2)이라, 수정분이 있다면 커밋되지 않은 작업 트리 변경이다.
