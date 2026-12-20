# 복사한 파일 목록

원본: 3090 로컬 디스크 `/root/opticalnav_falcor`. 셸이 멈춘 상태라 Read/Write 도구로만 복사했다.
처음에는 줄 수와 마지막 줄만 원본과 비교했고, 뒤에 바이트 단위로 확인했다(아래).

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

2026-12-20 17시에 3090 서버의 셸이 돌아온 뒤, 위 파일 10개를 원본과 `cmp`로 비교했고 모두 같았습니다(MARK10).

| 더한 파일 | 내용 |
|---|---|
| falcor.patch | FalcorComp `f1876d2` 대비 작업 트리의 차이 전부. 8개 파일: Linux.cpp와 ProgressBarLinux.cpp(헤드리스용 GTK 제거), BasicMaterial.h, RaytracingInline.slang, Modules/CMakeLists.txt, RenderPasses/CMakeLists.txt(`OpticalNavPT` 추가), dependencies.xml(USD 등 제거), external/CMakeLists.txt |
| tools/falcor/mi_view.py, yaw_scan.py, yaw_scan_wheel.py | Mitsuba와 비교하는 보조 스크립트 |

Falcor 트리에서 추적되지 않는 것은 `OpticalNavPT/`와 `dependencies.orig.xml`(원본 백업)뿐입니다. 빌드할 때는 FalcorComp `f1876d2`에 `falcor.patch`를 적용하고 `OpticalNavPT/`를 `Source/RenderPasses/`에 넣습니다.
