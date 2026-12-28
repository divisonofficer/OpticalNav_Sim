# OpticalNav Polar Simulator

A Matterport3DSimulator-compatible Python API for OpticalNav indoor scenes. Every observation is a physically based **polarization (Stokes) render** made on demand by Mitsuba 3. You can evaluate R2R-style agents in real time, on the graph or at free camera poses. The physics is the same as the OpticalNav dataset the agent was trained on.

```
  your agent ──► opticalnav_sim.MatterSim.Simulator ──HTTP──► render server (GPU, Mitsuba 3)
                 (same API as MatterSim)                       resident scene, Stokes integrator
                 graph logic runs locally                      scene packs: XML + meshes + textures
```

* **Interface.** `newEpisode`, `getState`, `makeAction`, `navigableLocations`, discretised viewing angles and init-only setters all behave as in [Matterport3DSimulator](https://github.com/peteanderson80/Matterport3DSimulator). R2R agent code runs after one import change.
* **Observations.** `state.rgb` is the polar camera's RGB preview (BGR, like MatterSim). `state.stokes` holds the linear Stokes images `s0`, `s1`, `s2`, `s3`, each HxWx3 RGB in the dataset's gravity-aligned basis.
* **Optical variants.** There are three: `base`, `perturbed` (mirrors and glass), and `active_polar` (perturbed plus a camera-aligned linearly polarized flash).
* **Data.** Connectivity is in Matterport3D format and annotations are in R2R format. The evaluation reports NE, OSR, SR and SPL, the same metrics as R2R `eval.py`.

## Demo

[![A recorded drive: the Ranger Mini with its camera rig in the REF_CS02 lab, the editor camera, its HDR and 12-bit cameras, the ground map and the wheels' numbers](docs/media/robot_drive.gif)](docs/media/robot_drive.mp4)

A drive of the Ranger Mini 2.0 with its camera rig through the `REF_CS02` lab, recorded in the viewer (November 2026): an S-curve in Ackermann mode, a spin in place, a sideways run with all four wheels at 90 degrees, another spin. Left: the editor camera, standing in a corner and turning to follow the robot, with the ground map (friction and obstacles from the scene's materials) and the robot's trail. Right: what the robot's two cameras deliver through their sensor models and ISP, each with its own auto exposure (the HDR camera's time and gain are in its caption). Bottom: per wheel, steering angle, speed, the friction of the floor under it and slip. The drive was logged live (noisy, 16 samples a frame) and then rendered again frame by frame by the viewer's recorder: 378 frames of 1920 x 1080 in 24 min on an RTX 5090 (3.9 s a frame: the editor's view at 800 x 600 and 1024 samples, each sensor at 512, unpolarized, all denoised). Click the preview for the 19 s recording. See [Hardware in the scene](#hardware-in-the-scene-robots-and-cameras-opticalnav_simhw).

[![The Ranger Mini drives into the service cart of REF_CS02 and pushes it, with the carton on it, to the wall: MuJoCo moves the cart, the render server draws it where it is](docs/media/robot_push.gif)](docs/media/robot_push.mp4)

The robot pushes what it drives into (November 2026). When the scene was first opened, the server decided which objects a robot could move (here 13 at the robot's height, among them the service cart; the carton on the cart goes with it) and kept them apart from the merged static meshes. With the robot spawned, MuJoCo simulates them as free bodies while the drive model moves the robot. The render server draws each one where MuJoCo has it, through an instance whose transform is all a push writes. The Ranger drives west at 0.5 m/s, meets the cart, pushes it 0.86 m to the wall and stops there: its push is capped at the grip of its tyres. Recorded in the viewer: the editor camera above the aisle, the robot's HDR camera on the right, 512 spp a frame, denoised. See *Pushed objects* under [Hardware in the scene](#hardware-in-the-scene-robots-and-cameras-opticalnav_simhw).

[![Browser viewer (November 2026) in REF_CS02: walking and turning, a sub viewer switched through S1/S0 and depth, the camera light, then the robot with its two cameras as sub viewers](docs/media/viewer_ref.gif)](docs/media/viewer_ref.mp4)

The browser viewer (November 2026 layout) in the `REF_CS02` lab on an RTX 5090, as a sequence of screenshots (14 s; not a continuous screen recording). The editor camera walks in and turns, each move a 16 spp pass, then the passes accumulate to 1024 spp. A sub viewer switches from AoLP to S1/S0 and to depth; the camera light (L) comes on. Then the Ranger Mini is spawned from the robot tab and its HDR and 12-bit cameras are opened as sub viewers beside the editor's DoLP; the editor camera turns to follow the robot as it drives. Click the preview for the MP4.

[![An R2R episode rendered live: RGB, DoLP, AoLP and the path on the graph](docs/media/episode_polar.gif)](docs/media/episode_polar.mp4)

An R2R episode on an Infinigen apartment (the REF scenes come from `.blend` files and have start poses but no connectivity graph, so this demo stays on the earlier data), driven through the MatterSim API, every frame rendered live at 64 spp. The panels are the RGB preview, DoLP (black to red over 0–0.2), AoLP (hue around the colour circle for 0–180°, brightness DoLP / 0.2), and the planned and travelled path. [Two agents rendered in one call](docs/media/two_agents.mp4) (7 s).

## Quick start

**Scene pack download:** `opticalnav-v0.2`, 13 verified scenes, 13.5 GB (70.6 GB unpacked), in [this Google Drive folder](https://drive.google.com/drive/folders/15R3yz1y2VCdmBkJn_TE0O6gz6H6OzQtI). Fetch all or some of it with `tools/fetch_pack.py` (see *Sharing packs*):

```bash
pip install gdown                       # and: apt install zstd
python tools/fetch_pack.py --from https://drive.google.com/drive/folders/15R3yz1y2VCdmBkJn_TE0O6gz6H6OzQtI --out packs/opticalnav-v0.2 --list
python tools/fetch_pack.py --from https://drive.google.com/drive/folders/15R3yz1y2VCdmBkJn_TE0O6gz6H6OzQtI --out packs/opticalnav-v0.2 --scene infinigen_apartment_natural_v1_20268504
```

**Simulator scenes:** `opticalnav-sim-v1`, 40 staged scenes, 11.5 GB (17.0 GB unpacked), in [this Google Drive folder](https://drive.google.com/drive/folders/1YnQO7sus4iPxiQVbwVwQMx7D0jyaLgRn). List what is in it with `tools/fetch_pack.py --list`.

* Apartments: `sim_apt_12644647`, `sim_apt_22572521_vanilla_r2`.
* Infinigen 2.0 floors (15): cafes G and H, hotel H3, lounge S29, apartment P2b, market M (1,772 objects; its meshes decimated and small-object textures cut, so it fits a 32 GB GPU), offices A2, B, C and O2, clinics D3, E3 and F3, warehouse J, shop I, and `pivotHouse` (a courtyard house; 43.8 M triangles decimated to about 3 M).
* Single-room scenes (22), each with a walk of at least 5 m: cafes (cafeP industrial, nordic, chain, floral), shops (shopL grocery, convenience, boutique, pharmacy, boutiqueF flagship), offices (officeK open and highrise), warehouses (whL storage, whA2 packing), clinics (clinicC2 physio, clinicW dental), bookstoreR underground, museumR rotunda, rooftopR dining, winepubR cellar, cafeteriaS school, restaurantS stillroom.
* All are base variant only, with spawn points but no navigation graph. The spawn points of all the Infinigen 2.0 scenes were chosen from renders (`tools/check_spawns.py` through the server, `tools/cpu_check.py` on the CPU).
* Walls, floors and ceilings are 2048 px; other textures are capped at 512 px, not the dataset's 128.
* Lights of the scenes imported with `fixture_id` tags (bookstore, H, G, J, museum and later) pair with their fixture by the tag; the earlier ones by name and position.
* Serve the packs together with a repeated `--pack`. The viewer's scene list shows what the server loaded. Fetch one scene with `--scene`.

```bash
python tools/fetch_pack.py --from https://drive.google.com/drive/folders/1YnQO7sus4iPxiQVbwVwQMx7D0jyaLgRn --out packs/opticalnav-sim-v1
```

Packs fetched before `tools/compact_assets.py` existed still load, but slowly. `fetch_pack.py` compacts the scenes it downloads, and the render server compacts any unconverted scene when it starts (`compact_assets.py --if-needed`).

**0. Build Mitsuba 3 on the GPU host** (once). The server needs the RGB polarized CUDA variants and `dr.freeze` (Mitsuba ≥ 3.6, Dr.Jit ≥ 1.0). *Environment setup* has the details, the plugins `active_polar` needs, and a check script.

```bash
git clone --recursive https://github.com/mitsuba-renderer/mitsuba3   # active_polar: use the robomituba fork instead
cd mitsuba3 && mkdir build && cd build
cmake -GNinja .. -DPython_EXECUTABLE=$(which python3.10) \
    -DMI_DEFAULT_VARIANTS=scalar_rgb,cuda_rgb,cuda_rgb_polarized,cuda_ad_rgb_polarized
ninja                                   # tens of minutes
source setpath.sh                       # WSL2: also export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
python3.10 -c "import mitsuba as mi, drjit as dr; mi.set_variant('cuda_rgb_polarized'); print(mi.__version__, 'freeze', hasattr(dr, 'freeze'))"
```

`MI_DEFAULT_VARIANTS` applies only when `build/mitsuba.conf` does not exist yet. In an existing build directory, edit the `"enabled"` list in `mitsuba.conf` and run `cmake` again. The build imports only in the Python it was configured with (`Python_EXECUTABLE`), so run the server with that Python.

**1. Start a render server** on a GPU host that has the scene packs (`tools/fetch_pack.py`, see *Sharing packs*) and a Mitsuba build (see *Environment setup*).

```bash
PYTHONPATH=<mitsuba-build>/python python3.10 -m opticalnav_sim.server \
    --pack packs/opticalnav-v0.2 --port 18770 --preload infinigen_apartment_natural_v1_20268504
```

Repeat `--pack` to serve several packs at once (for example `--pack packs/opticalnav-v0.2 --pack packs/opticalnav-sim-v1`). Scenes not yet compacted are compacted once at start (`--no-compact` skips that; see *Viewer tools and render options*).

**2. Install the client.** It needs only Python 3.8+ and numpy. Point it at the server.

```bash
pip install -e .            # in this directory
export OPTICALNAV_SIM_URL=http://<server-host>:18770
```

**3. Use it like MatterSim.**

```python
import math
from opticalnav_sim import MatterSim

sim = MatterSim.Simulator()
sim.setDatasetPath("http://<server-host>:18770")       # render server (MatterSim: image dataset)
sim.setNavGraphPath("packs/opticalnav-v0.2/connectivity")  # optional: fetched from the server otherwise
sim.setDiscretizedViewingAngles(True)
sim.setBatchSize(1)
sim.initialize()

sim.newEpisode(["infinigen_apartment_natural_v1_20268504"], ["support_pose_00085"], [math.radians(90)], [0.0])
state = sim.getState()[0]
state.rgb                     # uint8 HxWx3, BGR
state.stokes["s1"]            # float16 HxWx3 linear Stokes S1 (RGB)
state.navigableLocations      # [current, candidates sorted by angle from image centre]
sim.makeAction([1], [0], [0]) # move to candidate 1; [0], [1], [0] turns right 30 degrees
```

**4. Run an R2R-style evaluation.**

```bash
python examples/run_agent.py --pack packs/opticalnav-v0.2 --split val_unseen --agent shortest --limit 25
python -m opticalnav_sim.eval --pack packs/opticalnav-v0.2 --split val_unseen --results results.json
```

Replace `choose_action` in `examples/run_agent.py` with your policy. Use `--no-render` to test graph logic without a server.

**5. Drive it by hand in a browser.** The viewer needs numpy and Pillow (`pip install -e .[gui]`).

```bash
python -m opticalnav_sim.gui --pack packs/opticalnav-v0.2 --server http://127.0.0.1:18770 --pass-spp 16 --target-spp 1024
# open http://127.0.0.1:18780 (from another machine or a phone: ssh -L 18780:127.0.0.1:18780 <host>)
```

![The viewer in REF_CS02: control cards, the editor's pane, two sub viewers (DoLP and AoLP), the map, info tabs, status bar](docs/media/viewer_overview.jpg)

The page fits the window.

* **Control cards** (Scene, Render, Lighting, Mirrors, View · Exposure). Switches toggle settings (among them polarization on or off and the editor view's own render), and step sliders set the numeric ones (pass and target spp, path depth, RR start depth, render size, glass walls). The editor camera's flash, its size and band and the walking speed are in the 에디터 카메라 tab.
* **The editor's pane and sub viewers.** The editor's pane is always there; beside it (or under it: 배치) are sub viewers, opened with ＋ 서브 뷰어 and closed with their ✕, each showing another channel of the editor's view or a sensor of the robot. A pane of the editor's view has band tabs (RGB, R, G, B, NIR), view tabs (영상, DoLP, AoLP, S1/S0, S2/S0) and a 깊이 (depth) button that is the same in every band, plus buttons to save the JPEG, overlay a thirds grid or go full screen. A phone shows the editor's pane alone.
* **Map.** The graph, drawn over the scene's room plan when the pack has one.
* **Info tabs.** Camera rig, current state, pixel Stokes values, and scene info.
* **Status bar.** Pass timing split into GPU, server CPU, queue, transfer, viewer, JPEG and screen, plus the Mitsuba version, the variant and the scene's pack.
* **Help.** `?` (or 도움말) opens all keys in a modal.
* **Exposure.** Each band has an exposure slider (RGB 노출, NIR 노출, ±4 EV). 자동 노출 fits both bands' tone to the frame on screen; the near-infrared band has no dataset frames, so otherwise its tone comes from its first frame. Exposure is applied when a pane is sent, so it renders nothing.

* **Moving.** W/A/S/D move freely (forward, left, back, right by the step size), Q/E lower and raise the camera, and dragging with the right mouse button turns the head (a plain right-click turns to the clicked point). ←/→ turn 15°, R/F look up and down, ↑ or 1–9 move to a graph candidate, ↓ turns around, and G snaps back to the nearest graph viewpoint. Space pauses accumulation. M (or the 거울 switch) puts the mirrors and glass in or takes them out (`perturbed` or `base`). L (or the 플래시 switch) switches the camera's active polarized light on or off (`active_polar` or `perturbed`). Both switches stay on the loaded scene. On touch screens a 3×3 button pad replaces the keys, a horizontal swipe turns, and a double tap turns to that point. Clicking the map jumps to the nearest viewpoint. Free movement has no collision check.
* **Rendering** runs on its own, like a game loop. Inputs only change the simulator state and are acknowledged at once. A background loop keeps `--depth` (default 2) passes of the newest camera in flight on the render server. Each pass is `--pass-spp` samples with its own seed; while the camera stays put, passes add up to a running mean until `--target-spp`, and the next input starts over. The seed is an input of the server's freeze recording, so one pass spp costs one recording however many passes run. The first frame for a pass spp records once per pass, about 90–100 s each on Device 1 (see `Resident._prepare_inputs`).
* **One WebSocket** (`/ws`) carries everything: the server pushes the state on every change and the panes' JPEGs for every new frame, and the page sends inputs and probes. The pass threads make each new frame's JPEGs (every open page's channels) and depth grid as it arrives, so the socket only writes them out. Moves are sent at most every 16 ms; each is a new camera and so at most one frame (at 40 ms they capped 256x192 at 25 fps). The HTTP routes (`/api/state`, `/api/action`, …) remain for scripts.
* **Speed** on an RTX 5090, 16 spp passes, turning, `active_polar` with the flash at the scene's path depth: 27.9 fps at 256x192, 18.5 at 384x288, 12.1 at 512x384. At 512x384 the GPU is the limit (60–68 ms a frame with the flash); below that, the CPU half of a frame. S0 error against the dataset frame fell from 16.2% (1 pass) to 6.2% (8 passes) and 2.9% (64 passes), the same as one render of the same spp.

Render server options that matter here: `GET /v1/status` answers at once with what the server is doing (loading a scene, recording a freeze, rendering), the loaded scenes and their recorded settings. Views are pipelined: the server queues the next view's kernels before reading back the last one, and reads each back without waiting for the ones queued after it (`readback.py`, see *Where a frame's time goes*). `--kernel-history` adds per-kernel GPU times to `X-Render-Timing`, but reading them synchronises the GPU every view, so leave it off except for measurements (`tools/benchmark_modes.py`, `tools/frame_overhead.py`). `OPTICALNAV_SIM_FREEZE_INPUT=sensor` passes only the camera to the frozen render instead of the whole scene; it measured no faster.

**6. Replay exported OpticalNav episodes.** `tools/replay_episode.py` re-renders the episodes of an export (or a robomituba project, or this pack) step by step and writes them in the export bundle's layout.

```bash
python tools/replay_episode.py --pack packs/opticalnav-v0.2 --server http://127.0.0.1:18770 \
    --episodes <bundle dir | bundle.zip | bundle.zip.part000 | robomituba project | episode.json> \
    --scene infinigen_apartment_natural_v1_20268504 --split val_unseen --limit 2 \
    --variants base,perturbed --spp 64 --exposure scene --out runs/replay [--compare <bundle>]
```

* **Step to view.** Step i shows the dataset camera at `(path_nodes[i], path_headings[i])`, the key that `index.jsonl` joins on (`vp_id`, `heading_id`). Camera and base pose reproduce the dataset manifests exactly (checked on 40 views: camera error under 1e-15, base pose identical). Both `adaptive_navigation_support_v4` and the older `viewpoint_graph` episodes load.
* **Sources** (`opticalnav_sim.sources`). An unzipped bundle, `bundle.zip`, or the wizard's split upload (`bundle.zip.partNNN`, read in place as one file, so a 36 GB upload need not be joined or unzipped), a robomituba project, a pack, or one episode file.
* **Output** (`opticalnav_sim.bundle`). `index.jsonl` with the export's fields plus a `render` block (spp, seed, renderer), `images/<variant>/<frame>__polar_cam__<modality>.jpg`, `polarization_raw/<variant>/<frame>__polar_cam__stokes.npz` (float16 S0–S3, schema `minimal_rgb_stokes_f16_v2`), optional `hdr/…s0.exr`, `episodes/`, `graph/`, `dataset_meta.json`. Variants use the export's names (`perturbed_active_polar`). `--image-format none --hdr npz` writes HDR only.
* **Exposure** (`opticalnav_sim.tonemap`). LDR previews use robomituba's scene-global extended Reinhard. `--exposure scene` (the default) takes one exposure and white point from the scene's dataset reference frames, so a scene always renders at the same brightness. Other choices: `episode` (from the first frame), `fixed:<exposure>[,<white>]`, and `auto` (per frame, the legacy preview). On one 142-step episode the largest step-to-step brightness change was 17.6/255 with scene exposure and 76.6/255 with per-frame exposure.
* **Comparison.** `--compare` scores every frame against the dataset's own Stokes for that view (S0 error, S0 8×8 correlation, DoLP error) into `compare.jsonl`. robomituba prunes raw renders after export, so locally only the pack's reference frames remain; compare against an export bundle.
* **Speed.** On an RTX 5090 at 64 spp, two episodes (279 steps, 163 distinct frames) took 68 s, 0.41 s per frame including encoding.

**7. Generate new episodes.** `tools/generate_episodes.py` writes episodes in the dataset's v4 schema on a scene's navigation support graph; `replay_episode.py` then renders them like any other source.

```bash
python tools/generate_episodes.py --pack packs/opticalnav-v0.2 --scene infinigen_apartment_natural_v1_20268504 \
    --count 50 --split train --seed 0 --min-m 3 --max-m 30 --out runs/gen
python tools/replay_episode.py --pack packs/opticalnav-v0.2 --server http://127.0.0.1:18770 --episodes runs/gen \
    --scene infinigen_apartment_natural_v1_20268504 --variants base,perturbed --spp 64 --out runs/gen
```

* **Graph.** The support graph (`scenes/<scene>/navigation_support_graph.json`, copied into the pack by `build_pack.py`) is a state machine of support pose × 24 headings. Its transitions are `turn_left` / `turn_right` (15°) and `move_forward` (0.25 m along collision-checked lanes). Every generated step is one of those transitions (checked: 0 invalid in 20 episodes), and the episode, timestep and extras fields match the dataset's.
* **Routes.** A start state and a goal state are drawn under `--seed` with lane distance in `[--min-m, --max-m]`, then joined by the fewest-action route. `--goal-heading arrive` stops on arrival instead of turning to a drawn heading. robomituba chooses routes differently (blueprint routes, `global_room_length_balance_v1`; 76 of 80 dataset episodes checked were 1–60% longer than the fewest-action route). Its blueprint fields (`blueprint_id`, `pair_signature`, ...) are absent, and `metadata.episode_selection_policy` is `opticalnav_sim_fewest_actions_v1`.
* **Speed.** 20 episodes (43–260 steps) took 0.4 s; rendering one 216-frame episode at 64 spp took 87 s on an RTX 5090.

## Viewer tools and render options

Most of these are per-view settings: the API takes them in a view, `MatterSim` has a setter for each, and the viewer has a control. Changing one reloads nothing. Settings marked *records once* make a new dr.freeze recording the first time they are used (a few seconds); every other change only writes values into the resident scene.

**Polarization on or off** (the Render card's **편광** switch; a view's `mode`: `"polar"` or `"rgb"`). Off, the path tracer runs Mitsuba's plain `cuda_rgb` variant: no Stokes vectors, no Mueller matrices. Measured on CS02 at 512 x 384: a 16 spp pass takes 13 ms instead of 74 ms on the server, and the viewer reaches 1024 spp 0.46 s after a move instead of 2.9 s (first picture after 41 ms against 88 ms). That is the render server's own pace in both modes (64 passes of 16 spp: 0.42 s and 3.0 s): a pass thread only fetches a pass and adds it to the running sums, and one publisher thread makes the picture of the newest sums (the mean with fireflies held back, the denoiser, the polarization images, each pane's JPEG, the panes side by side), so passes never wait for a picture. Before that split the unpolarized mode took 1.3 s: the mean alone cost 71 ms a pass on the pass thread (now 8 to 15 ms, the same numbers to 1e-7: only the pixels whose brightest bucket is over four times their darkest get a median). The image is the polarized render's S0: over 512 spp the two agree to 1.6% in the mean (median of 8 x 8 blocks 0.983), with the same median noise per pass (0.41 of the mean) but more outliers (0.16% of a pass's pixels over ten times their mean against 0.02%), so a still image needs the firefly hold-back or the denoiser a little more. DoLP, AoLP, S1 and S2 are zero and their tabs are struck through. A robot's cameras follow the switch unless their sensor measures polarization (those always render polarized). Each mode is a resident scene of its own (loaded once, 10 s on CS02): the server needs both modes, `--modes polar,rgb`, and `--max-resident 2` keeps both loaded so the switch is instant afterwards. Both variants in one server process ran 60 alternating renders here without a fault (an older OptiX 7 build crashed on that: there, one server per mode); a pass right after a switch pays about 25 ms for the variant change.

**Solid preview** (the Render card's **솔리드** button; a view's `"renderer": "solid"`). The structure of the scene and nothing else, as in Blender's Solid viewport: each surface in its material's colour (its texture at the mip its pixel footprint picks), lit by a studio light that follows the camera (a key light over the shoulder, a fill from the other side, a sky-and-ground hemisphere). No shadows, light probes, mirrors, glass or polarization; the viewer shows it at a fixed tone. It draws the raster preview's scene (`raster.RasterScene.render_solid`) and builds nothing more: the raster preview's light structures and its probe bake (39 s on PH40) are left out, and there is nothing to compile. On CS02 at 512 x 384 a frame takes 5.7 ms on the server and 10 ms for the round trip (the raster preview: 14.9 and 21.8 ms; the path tracer at 16 spp: 13 ms), and the viewer kept up with 59 moves a second while turning. The robot's bodies, its pushed objects and instanced shapes are drawn (as in the raster preview), placed as the view has them.

[![Solid preview: walking through REF_CS02 in the structural view](docs/media/solid_preview.gif)](docs/media/solid_preview.mp4)

A walk through CS02 in the solid preview at 960 x 540: 174 moves (ahead, a turn to the left, ahead, a look round to the right), each frame saved as it came, 22 a second with the script fetching every frame. Click the preview for the MP4.

![The same view of REF_CS02: the path tracer (denoised), the raster preview and the solid preview](docs/media/renderers_path_raster_solid.jpg)

**Solid filters** (the Render card's **필터**, shown with the solid preview; a view's `"solid_filter"`, `MatterSim.setSolidFilter`). One property of the surfaces in colour, the rest grey, with a legend over the view (`opticalnav_sim/solid_filters.py` holds the names and colours):

[![The viewer in REF_CS02 with the solid preview: the filters one after another (none, movable twice, bsdf, roughness, metallic, facing, lights, objects, materials), the mouse on an object and the pixel-value tab telling what it is](docs/media/solid_filters.gif)](docs/media/solid_filters.mp4)

The viewer (November 2026) going through the filters, the mouse on one object each time: the service cart (pushed by the robot, 7.6 kg), a carton on the rack's bottom shelf (pushed, 1.2 kg, seen from the back of its normals), a post of the rig (brushed aluminium: a coat over a conductor, metallic weight 0.92, alpha 0.048), the window (seen from its back, two-sided), the cart again, the carton again. Screenshots of the editor view and the **픽셀 값** tab, 2.2 s each; the mouse pointer is drawn in. Click the preview for the MP4.

| filter | colours |
|---|---|
| `movable` | physics.json's decision: pushed by the robot (at its height), riding on such an object, movable out of reach, fixed |
| `bsdf` | what the path tracer gets: diffuse, coated plastic, conductor, conductor blended with a coat, mirror, glass (laid over what is behind it), emitter |
| `roughness` | the GGX alpha of the specular layer, textured or not (grey: no specular layer) |
| `metallic` | the conductor's share of the BSDF (grey: none) |
| `facing` | the side the camera sees, by the interpolated normal as Mitsuba's BSDFs read it: the back of a one-sided BSDF (red) renders black in the path tracer; the back of a two-sided one (orange) is harmless |
| `lights` | emitters, and the glass the sky comes in by |
| `objects`, `materials` | a colour per object (physics.json's grouping) or per BSDF |

On the **픽셀 값** tab, the pixel under the mouse in a solid frame tells what it is (`GET /v1/pick` on the render server): the object, physics.json's decision and reason, the part and the mesh it was merged into, the BSDF's leaves (kind, ior or eta and k, alpha, the blend weight), alpha and metallic weight at that pixel, and the side seen. The loaded meshes no longer say which object a triangle came from (the pack is merged, and Mitsuba's loader merges further), so the first object filter or pick of a scene reads the scene object by object (`physics_objects.read_parts`), keeps each triangle's centroid and matches the loaded triangles to them (CS02: 445,856 of 445,864 triangles matched to 4,960 parts and 322 objects in 2.5 s; the index is cached in `~/.cache/opticalnav_sim/solid_index`). A filter costs nothing measurable: 7.4 ms a frame on the server at 512 x 384 with or without one. In CS02 the `facing` filter shows many objects (carton labels, instrument cases, the window) seen from the back of their normals; their BSDFs are two-sided, so the path tracer draws them right.

![The solid preview of REF_CS02 under each filter: none, movable, bsdf, roughness, metallic, facing, lights, objects, materials](docs/media/solid_filters.jpg)

**Solid preview while a scene prepares.** Until the engine has a frame of the camera (a scene's first start: merging its meshes, finding its movable objects, loading, recording its frozen render: minutes; a robot loaded into it; a pass slower than a second), the viewer draws the camera in solid itself, from the scene's files (`opticalnav_sim/pack_solid.py`: the converted XML and its meshes, a colour per material, nvdiffrast in the viewer's own process), and shows it with a badge of what the server is doing ("솔리드 미리보기 · Mitsuba 준비 중 (freeze 기록 66%)"). One walks the scene meanwhile; the engine's first frame takes the screen back. Drawn in the viewer, not the render server: a freeze recording holds the server's Python lock for minutes. PH33: 1.5 s to read, 6 ms a frame.

![The solid preview in PH33 while the render server records its frozen render for the scene with the robot](docs/media/viewer_2026-11-28/06_solid_preview_while_freeze_records.jpg)

**Click to select** (Isaac-style; the **선택** tab). A left click on the editor view selects what is there, in any engine and while the scene still loads (the same scene files: each pixel's triangle): the object is outlined in orange on every frame after, and the tab says what it is (its object and physics.json's decision with the reason, the part, mesh and file, the material and its BSDF layers, the colour, the point clicked, the normal, the mesh's size). Clicking the robot outlines its box and lists its configuration, place, heading and sensors. Esc or the background clears it. Under an object, **고정 / 밂 / 움직임 / 규칙대로** set its decision by hand (kept in the scene's `physics_overrides.json` and logged, with the object's features and the rules' verdict, to the pack's `physics_labels.jsonl`); **적용** finds the movable objects and merges the scene again and reloads it (see [docs/physics_rules_review.md](docs/physics_rules_review.md)).

![A click on a sign in PH33: its outline and the selection tab](docs/media/viewer_2026-11-28/02_click_select_object_info.jpg)

![A click on the robot: its box and what it is](docs/media/viewer_2026-11-28/03_click_select_robot.jpg)

**Placing the robot** (the robot tab: choose a robot, or **옮기기** for the one standing). The robot's box (its footprint, its height with what it carries, an arrow for its heading) follows the mouse on the floor under it, green on a floor and red on a wall; the wheel turns it 15 degrees a notch, a click puts it there (nudged at most 0.75 m to where its footprint is clear), Esc cancels.

| on the floor | on a wall |
|---|---|
| ![The robot's box on the corridor floor](docs/media/viewer_2026-11-28/04_place_robot_floor_ok.jpg) | ![The robot's box over a wall, refused](docs/media/viewer_2026-11-28/05_place_robot_wall_refused.jpg) |

**Exposure per camera** (the View · Exposure card's **카메라**). Each camera its own: the editor camera's tone fixed per scene, or **자동 노출** on (it follows the frames, a third of the way in stops each frame: a turn into a dark corner brightens over a few frames, nothing flickers); a robot camera's sensor-model auto exposure with a compensation (**노출 보정**, the meter's target), or off: its exposure time and gain held, set by hand. **지금 맞춤** / **자동으로** fit once and go back to auto.

**LiDAR views.** An Ouster's sub viewer has buttons for what its picture shows: **3D 점** (the point cloud from behind and above), **깊이** (the range image), **강도** (reflectivity), **전체** (all three).

![The HDR camera at +1 EV under its own auto exposure, beside the Ouster's 3D points](docs/media/viewer_2026-11-28/10_exposure_per_camera_hdr_plus1ev_lidar_3d.jpg)

| 전체 | 깊이 | 강도 |
|---|---|---|
| ![](docs/media/viewer_2026-11-28/07_lidar_view_all.jpg) | ![](docs/media/viewer_2026-11-28/08_lidar_view_depth.jpg) | ![](docs/media/viewer_2026-11-28/09_lidar_view_intensity.jpg) |

![The viewer in PH33 with the robot placed: the editor view (Mitsuba), the robot's HDR and 12-bit cameras and the Ouster OS1-128 in 3D](docs/media/viewer_2026-11-28/01_overview_robot_lidar_cameras.jpg)

**Editor camera** (에디터 카메라 tab: the viewer's own camera; a robot's cameras are its configuration's). The flash switch, its size and band, the walking speed, and the mount editor (`setCameraOffset`, `setFlashOffset`). A three.js view of the observer (a disc and arrow on the floor), the camera and its frustum, and the flash rectangle. Wireframes mark the dataset positions. The axes follow Blender: X right, Y forward, Z up.

* Click to select the camera or the flash, then drag a gizmo arrow.
* `G` grabs the selection: it follows the mouse, `X`/`Y`/`Z` lock an axis, and typed digits move it that many metres. Click or Enter confirms; right click or Esc cancels.
* `Alt+G` puts the selection back. `1`/`3`/`7` show the rig from the front, the right and the top.

Offsets are `[right, up, forward]` in the observer's level frame, so a pitched camera moves the same way. Raising the camera tilts the view down, as the dataset rig does. The flash moves with the camera and keeps facing its view. The render follows the drag.

[![Rig editor: grabbing the flash along X, then up along Z; the DoLP pane changes with it](docs/media/rig_editor.gif)](docs/media/rig_editor.mp4)

(Recorded in October 2026 on an Infinigen apartment, when the tab was still called 카메라 리그; the editor works the same in the REF scenes. The two pictures below are the current tabs in `REF_CS02`.)

<img src="docs/media/tab_editor_camera.png" alt="Editor camera tab (REF_CS02)" width="300"> <img src="docs/media/tab_scene.png" alt="Scene info tab (REF_CS02)" width="300">

**Accumulation, display curve and sky.** Three things that make a still frame look more like a photograph:

* **Passes double.** While the camera stays put, the viewer used to add 16 spp passes one after another (a 16 spp pass at spp 512 changes the picture by a third of a percent). Now each pass is as large as the total so far: 16, 16, 32, 64, 128 spp, then 128 each, so the running total goes 16, 32, 64, 128, 256 ... 1024 and the noise halves in variance at every step early on, the way a still wants. A pass is weighted by its samples, the firefly buckets are filled lightest first, and `--max-pass-spp` (default 128) caps a pass so a camera move is never queued behind a long one (at 0.4 s per 16 spp that is about 3 s). The server replays its 16 spp recording for the larger passes, so nothing is recorded again.
* **Filmic curve.** `--tone-curve filmic` (the default; `reinhard` is the export pipeline's extended Reinhard) uses a filmic S-curve with the same fixed scene exposure: shadows deeper (a tone of 0.05 maps to 40 of 255 instead of 62), mid tones the same, highlights rolled off later (a luminance of 4 stays at 248 instead of clipping at 255). Windows stay windows.
* **A sky.** The simulator's own scenes (staged without a render) have only a constant sky, radiance 0.55 0.57 0.60: no sun, no horizon, no clouds. `--default-sky MAP` (an `--envmaps` file stem, e.g. `kloofendal_48d_partly_cloudy_puresky`) gives them an HDR sky instead whenever a view asks for the scene's own environment, scaled to the constant's mean radiance (so the interior lights, set against the constant, keep their balance), its sun spread over `--sun-deg`; `--default-sky-rotate` turns it. The dataset's scenes keep their sky, since their frames are compared with the stored ones. A scene's real sun and sky in Blender (the importer does not export them) would match better than any preset.
* **Fill and depth.** For the same scenes, `--fill-gain G` scales the radiance of the importer's room softboxes (`light_softbox_*`) and `--default-depth N` sets the path length when a view asks for the scene's own (6). The softboxes are not a faint fill: switched off, floorO2 loses 58% of its light (mean 0.119 to 0.050 under one exposure). At 0.4 to 0.5 the fixtures' pools of light and the shadows stand out while the room stays lit, and the scene's exposure follows from the first frame. A glass pane is two bounces now, a window and a room three more, so 10 keeps what 6 cut off. I run the server for the simulator's scenes with `--default-sky kloofendal_48d_partly_cloudy_puresky --fill-gain 0.5 --default-depth 10`; without these options nothing changes.
* **Texture resolution is the importer's.** Restaging floorO2 with a 2048 px cap instead of 512 gave 96 more textures above 512 px: the olive trees (45), table plants (20), door casings (17), planters and skirting boards, the assets that come with higher resolution textures. Every other object's texture is baked by the importer at 512 px, so the cap was not what limited them. Scaled to the object's size (`shrink_textures.py --px-per-m 1024`) the plants and casings cost 1.5 GB more on the GPU (3.7 to 5.2 GB) and show a little more leaf and grain at close range; at normal distances the difference is smaller than the render noise. More detail on furniture needs a higher bake resolution on the importer's side.

**Scene info tab.** Shows what the resident scene holds: shapes and meshes, triangles and vertices, distinct BSDFs and image textures, lights by group, and the lamp parts that glow. It also shows the emitter sampling weights, the mirror pool, the freeze recordings and the GPU memory, which under WSL is the whole device. It refreshes every 5 s from `GET /v1/scans/<scan>/stats`.

**Room plans.** When a scene has a `room_map.json` (robomituba `tools/infinigen/export_room_map.py`, schema `robomituba.room_map.v1`), the map draws its rooms under the graph: one colour per room type, the room's name, ■ for a door and ○ for an open passage. The viewer reads the file from the pack, else from the project the pack was built from.

**Lamps glow from the lamp.** robomituba's importer turns each Infinigen lamp light into a flat 0.6 × 0.08 × 0.6 m box at a desk or floor lamp's top, or into a 0.6 m square under a ceiling light. The server now moves each light's power (radiance × emitting area) onto the lamp's own glowing part when it loads the scene:

* desk and floor lamps: the shade;
* ceiling lights: every non-metal part, or only the part named as the diffuser (`led`, `panel`, ...);
* pendants and spots with a metal housing: a disk across the opening, facing down.

A light is paired with its lamp by name (the lamp's factory seed and spawn id, or the nearest light of a hand-built kit named by role), then by position, whatever the lamp is called. In the second pass, a light still alone takes the nearest asset whose footprint holds it (10 cm to spare) and that sits within 0.6 m of it vertically: a kit's track spot or ceiling fixture. A light with no fixture at all becomes a round downlight (r 0.1 m) at the square's power. Scene files without `opticalnav-obj` notes pair by shape ids. So no light stays a square: the G cafe went from 26 squares to none, the P cafe from 3, and an old v0.2 apartment from 11.

**The importer's own tag.** `apps/import_infinigen_scene.py` writes `metadata.fixture_id` on each light: the fixture mesh whose bounding box holds it, or `null` when there is none (kit_svc, sun, fill, windows). robomituba's scene file writer leaves a note's metadata out, so `build_pack.py` copies the tag from `authoring_map.json` into the `opticalnav-obj` note (`tag_fixtures`). `pair_lamp_lights` takes a tagged light's fixture first. Several lights tagged with one object (the importer merges a track rail or a row of hanging bars into one mesh) stay lights at their own places and the mesh does not glow; a panel row should be one mesh per panel to glow as panels. Scenes imported before the tags (older blends) still pair by name and position. The importer also writes the Blender light's own type (`AREA`, `POINT`, `SPOT`, `SUN`) but, today, not its parameters: no spot cone and direction, no sun direction or strength, no area-light size (every light comes as a 0.6 m box, a SUN as a flat panel at the window). `build_pack` copies a `metadata.light` of the authoring map (`type`, `energy`, `color`, `position`, `direction`, `spot_size_deg`, `spot_blend`, `radius_m`, `area_shape`, `area_size_m`, `spread_deg`, `sun_angle_deg`) into the notes once the importer writes it. The server uses `spot_size_deg` now: a spot whose fixture is a metal housing (a track spot's can, a recessed can) has its glowing disk set back inside it by `radius / tan(half angle)`, so the walls cut the emission to the cone, with the radiance raised by the flux the walls take (`cone_recess`, at most 3x), and the disk is tilted onto `metadata.light.direction` (the Blender cans are upright and the spot aims independently of them: floorG's 20 spots are 15 to 30 degrees off vertical, and the housing walls clip the beam as they do in Blender). Every emitter stays a Lambertian area light, so the light levels, groups and bands keep working. `sim_v2a_bookstoreR_underground_47311301` is the first re-imported with tags: 20 lights by tag, 18 on the shared track and hanging bars, none by position.

`tools/light_audit.py --pack <pack>` prints, for each scene, the lights paired by name, by position, and the orphans (lights with no fixture: `--strict` exits 1). `tools/build_pack.py` prints the same line for every scene it builds, so a new kit whose lights no rule matches shows up at import time, not as squares in the viewer.

**Softboxes stay out of view.** The room softboxes (`light_softbox_*`, group `fill`) light the room, but camera rays pass through them: `path_nocaustics`'s `hidden` id prefix (`server.FILL_PREFIX`), as a Blender light with camera visibility off. A softbox is only a light, not an object: a bounce ray goes through its back, and shadow rays ignore it, so the ceiling above it is lit like the rest (kept as an object it left a dark blob there). Its front still emits and shows in reflections. The raster preview leaves their triangles out too. A Mitsuba build whose plugin lacks `hidden` shows them as before. The plugin change is `patches/mitsuba-path_nocaustics-hidden.patch` (against Mitsuba 3.9.1's `src/integrators/path_nocaustics.cpp` with the `split` mode; apply it, rebuild `path_nocaustics`). It costs about 10% of a frame (H: 0.35 to 0.39 s).

The lit parts stay in the scene's lights (group `fixture`, same light class), so lighting modes darken them rather than removing them. `OPTICALNAV_BOX_LIGHTS=1` keeps the boxes. Lamps left dark ("꺼진 램프", `setLamps`) glow the same way, at the power of the scene's own lamp lights.

![Lamps: the importer's boxes before, glowing shades now](docs/media/lamps_before_after.jpg)

**Emitter sampling by power.** Next-event estimation picks an area emitter in proportion to its power, not uniformly (Mitsuba's default). Weights average 1, so the environment keeps its share. This is unbiased and cut grain by about 10% in a 33-light apartment. `OPTICALNAV_UNIFORM_EMITTERS=1` turns it off.

**Near-infrared reflectance range** (NIR 반사율, `setNirRange`, view `nir_range`). robomituba's pseudo-NIR albedo `dot(max(c, 1 − c), luma)` lies between 0.5 (mid grey) and 1 (black or white), so every surface reflects at least half the near-infrared. That keeps paths alive and makes NIR noisier than RGB. `rgb2nir` now maps the value linearly onto `[low, high]`, set through two shared uniforms at render time with no recording. 0.5–1.0, the default, is the dataset's formula. At 0.1–0.5 NIR grain fell 43% and outliers 26% (64 spp).

![NIR reflectance range 0.5–1.0 (dataset) and 0.1–0.5 in REF_CS02, same view and exposure](docs/media/nir_range.jpg)

`blend_REF_CS02`, 16 passes of 256 spp each with fireflies held back, denoised, both at the exposure fitted to the left one. The ceiling panels emit no near-infrared here, so the room is lit through the window alone; the mean falls to 0.44 of the dataset range's.

**Split active pass** (split switch, `setActiveSplit`, view `active_split`; *records once*). With the camera light on, the passive and flash passes render on one path. This is `path_nocaustics` `assist_mode=split`: the scene's lights as the passive pass sees them, plus the flash's own emitter sample at each bounce (never caustics). The image is the same as two paths: at 1024 spp the means agreed within 0.1% in RGB and NIR on `20263004` and `sim_apt_22572521_vanilla_r2`. GPU time per 16 spp frame fell from 143 to 101 ms and from 127 to 84 ms. It is on by default.

**Render size** (해상도, `setCameraResolution`, viewer `--resolution`, default 512x384; *records once*). 4:3 from 256x192 to 640x480, keeping the vertical field of view; the page scales the image up. GPU time follows the pixel count (16 spp, flash and split: 96 ms at 512x384, 55 at 384x288, 39 at 320x240, 26 at 256x192), but the CPU half of a frame does not (see below).

**Russian roulette start depth** (RR 시작 깊이, `setRussianRouletteDepth`, view `rr_depth`; *records once*). From this path depth on, a path continues with its throughput's probability (at most 0.95) and is reweighted, so means stay and dim paths end early. Mitsuba starts at 5; the viewer starts at 2 (`--rr-depth`, 0 for Mitsuba's). On `sim_apt_22572521_vanilla_r2`, 512x384, 16 spp:

| setting | GPU per frame | noise RGB / NIR | mean RGB / NIR |
|---|---|---|---|
| depth 6, RR 5 | 94.7 ms | 1.00 / 1.00 | 1.000 / 1.000 |
| depth 6, RR 3 | 76.3 ms | 1.01 / 1.04 | 1.000 / 1.000 |
| depth 6, RR 2 | 68.4 ms | 1.03 / 1.09 | 1.000 / 1.000 |
| depth 4, RR 5 | 82.2 ms | 0.82 / 0.65 | 0.967 / 0.908 |

Capping the depth at 4 looks less noisy because it drops light (NIR 9% darker); RR 2 keeps the light.

**Depth** (깊이 button, view `"depth": true`). The render server also returns each pixel's distance along the view axis (m, 0 where nothing is hit): one ray through the pixel centre against the scene as the frame rendered it, about 1 ms of GPU at 512x384. The pane shows it in turbo (red 0.3 m to blue 12 m, log scale), the pixel tab reads it, and the motion warp uses it.

**Diagnostics** (*records once*).

* **경로 깊이** (`setMaxDepth`) caps every path. 1 shows emitters only, 2 adds direct light, and each step above adds one indirect bounce. Use it to find the bounce where noise or outliers start: mirrors need 3 or more.
* **caustic off** (`setCaustics(False)`) makes the lights' passes drop caustics, as the flash pass always does. It removes the outliers of diffuse → mirror, glass or glossy → light paths, and with them that light, including sky light through glass windows.

**Base-only scenes.** A scene packed with only its `base` variant gets `perturbed` (its mirror pool at robomituba density 1, from `tools/build_perturbation_pool.py`) and `active_polar` (the dataset's flash: 0.12 × 0.08 m, 0.2 m behind the camera, polarized, two-pass) on the same resident scene. Their scene meta marks them as `variants_synthetic`. A scene with dataset mirrors but no flash gets only the flash.

**Several packs, compacted at start.** `--pack` can be repeated, for the render server and the viewer. A scene name that appears in two packs is served from the first. Scene meta carries `scene_dir`, so a viewer on the same machine finds every scene's tone frames and room plan. At start the server compacts each scene that still needs it (`tools/compact_assets.py --if-needed`, one child process per scene) before serving it. `compact_assets` locks a scene (`<scene>/.compact.lock`), so a scene another process is compacting is skipped. `--no-compact` serves scenes as they are, and `--compact-skip SCAN` leaves out one.

**What did not speed rendering up** (`infinigen_apartment_natural_v1_20268504`, 16 spp RGB + NIR with the split active pass, measured with nothing else on the GPU):

| change | triangles | distinct BSDFs | GPU per frame | GPU memory (rendering) | image |
|---|---|---|---|---|---|
| dataset scene | 12.17 M | 215 | 97 ms | 7.4 GB | — |
| heavy meshes decimated (`tools/decimate_meshes.py`, 71 units ≥ 50k triangles to 10%) | 3.48 M | 215 | 88–90 ms | 3.9 GB | mean +0.08%, sofa folds smoother |
| materials folded into atlases (`tools/atlas_materials.py`, not in the repo) | 12.17 M | 47 | 100 ms | 11.9–13.3 GB | mean within 0.02% |

* **Triangles.** OptiX ray traversal grows roughly with the logarithm of the triangle count, so cutting triangles by 72% saved 9% of the frame. It still halves the GPU memory.
* **Materials.** Folding them saved per-render tracing and code generation (Mitsuba 3.7), which dr.freeze replay no longer pays. It cost 4–5 GB for the float atlas pages and doubled the load time. It does cut the CPU half of a frame, though (see below): the frozen replay fell from 7.8 to 1.9 ms.
* **Textures.** Mitsuba keeps bitmaps as float32 RGB on the GPU, so a 4096² map costs about 200 MB. On `sim_apt_22572521_vanilla_r2` (41 structure maps, 623 others) GPU memory while rendering was 14.2 GB with 4096 structure maps and 128 px for the rest. With 2048 and 512 it was 9.3 GB, with no change in frame time (78–79 ms).

**Where a frame's time goes.** A frame is GPU work plus a CPU half on the server's render thread (camera write, the frozen replay, readback), about 10–17 ms whatever the size.

* **Readback overlap.** The server queues frame N+1 before reading N back, but Dr.Jit's readbacks (`dr.sync_thread`, `np.array`) wait for the whole CUDA stream, so reading N also waited for N+1. The next frame's CPU half then ran with the GPU idle: GPU busy 81% at 512x384 and 58% at 256x192. `opticalnav_sim/readback.py` puts each image's and depth's copy to page-locked host memory on the stream right behind its own kernels, with a CUDA event, and waits for that event alone. It calls Dr.Jit core's exported `jit_cuda_stream`, `jit_var_data` and `jit_memcpy_async` and the CUDA driver through ctypes. `OPTICALNAV_ASYNC_READBACK=0`, or a build without them, reads back as before. The server alone, 3 views in flight, base, 16 spp: 512x384 went from 19.1 to 22.9 fps (GPU busy 96%), 256x192 from 52.3 to 73.2 (84%). Alternating two opposite cameras 120 times, every result was its own camera's (depth exactly equal).
* **The frozen replay is the scene walk.** About 8–10 ms a frame, and a frozen no-op over the same inputs (scene, sensor) costs the same: Dr.Jit walks every input variable each call. The walk follows the registry, which holds every live BSDF and texture, nested ones included (two-sided wrappers, `rgb2nir` and its colour). On `sim_apt_22572521_vanilla_r2` that is 304 shapes, 690 BSDFs and 1170 textures for the 286 BSDFs and 517 textures the scene lists. On `20268504` the material atlas took it from 225 / 525 / 901 to 61 / 77 / 136 and the replay from 7.8 to 1.9 ms.

## Environment setup

The client side (agents, `MatterSim`, evaluation, the browser viewer) needs only Python and numpy (plus Pillow for the viewer). The render server needs an NVIDIA GPU, a Mitsuba 3 build with the right variants, and the scene packs. This section walks through the render host. The paths in the examples are Device 1's (RTX 5090, WSL2).

### 1. Host

| Item | Requirement | Device 1 |
|---|---|---|
| GPU | NVIDIA with OptiX; one resident scene takes about 10 GB, large residences more | RTX 5090, 32 GB, driver 580.97 |
| CUDA toolkit | only to build Mitsuba | 12.8 |
| OS | Linux, or WSL2 | WSL2 (Ubuntu) |
| Python | the version Mitsuba was built for | 3.10.12 (`/usr/bin/python3.10`) |

On WSL2 the CUDA driver library lives in `/usr/lib/wsl/lib`, so put it on the library path in every shell that imports Mitsuba:

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
```

### 2. Mitsuba 3

**Variants.** `polar` mode uses `cuda_rgbn_polarized` when the build has it (see below), else `cuda_rgb_polarized` (the server falls back to `cuda_ad_rgb_polarized`, which renders the same images but needs more GPU memory). `--variant cuda_rgb_polarized` keeps the two-slot render on a build that has both. `rgb` mode uses `cuda_rgbn` when the build has it (R, G, B and near-infrared lanes without Mueller matrices: RGB+NIR without polarization, about as fast as plain RGB), else `cuda_rgb` or `cuda_ad_rgb`, which render RGB only (the viewer then greys out its NIR controls). A PyPI `mitsuba` wheel ships a fixed set of variants; check `mi.variants()`, and build from source when the RGB polarized variants are missing.

**Real-time rendering** needs `dr.freeze` (Dr.Jit ≥ 1.0 with Mitsuba ≥ 3.6; this code also passes `auto_opaque`, present in Dr.Jit 1.2). Without it every frame re-traces the scene, about 50 s per polar frame.

**Plugins for `active_polar`.** Scenes render through the robomituba fork of Mitsuba (`robomituba/modules/mitsuba3`): v3.7.1 plus the `polarized_area` emitter (commit `0b79cb01`, branch `stable`). Two-pass `active_polar` scenes also need the `path_nocaustics` integrator. In that tree it is still an uncommitted file (`src/integrators/path_nocaustics.cpp`, listed in `src/integrators/CMakeLists.txt`), and the simulator needs its camera-assist options (`caustics`, `assist`, `assist_mode`). This repository keeps a copy with those options in `mitsuba/path_nocaustics.cpp`: copy it to `src/integrators/`, add `add_plugin(path_nocaustics path_nocaustics.cpp)` to that folder's `CMakeLists.txt`, and build. With them, one resident scene renders a variant with the flash and without it (see *Active light on and off*). A build without them reports `path_nocaustics=False` and hides those variants. `base` and `perturbed` need neither plugin. To add the plugin to an existing build, run `ninja path_nocaustics` in the build directory (about 30 s on Device 1, which has it since 2026-10-12).

**Mitsuba 3.9.1 with `cuda_rgbn_polarized` (recommended).** `mitsuba/mitsuba-3.9.1-opticalnav.patch` carries everything above onto upstream v3.9.1 (Dr.Jit 1.5), plus:
* **`cuda_rgbn_polarized`.** Its spectrum is `MuellerMatrix<Color<Float, 4>>`: R, G, B and a near-infrared lane travel one path, each with its own Mueller matrix, so one render holds both bands. Reflectances get their near-infrared lane from `rgb2nir` (pseudo NIR), lights from `bandscale` (per-class levels), the sky from `path_nocaustics` `sky_nir`, and named conductors (`Ag`, `Al`, …) from their spectral eta/k averaged over 800–900 nm; any other colour's lane is its luminance. `stokes` writes `S0.R, S0.G, S0.B, S0.N`, … On a Device 1 apartment it matched the two-slot render within noise (means ≤ 0.2% apart in all six Stokes images).
* **Moving one small shape rebuilds only its acceleration structure.** Before, every write to the flash's `to_world` rebuilt the GAS of every mesh in the scene (~40 ms a frame on Device 1).
* **`cuda_rgbn`** (2026-11-26): the same lanes without polarization, `Color<Float, 4>`. `stokes` accepts it and writes `S0.R … S0.N` with S1 to S3 zero (the polarized RGBN layout, read the same way); the film keeps R, G, B. Checked against `cuda_rgbn_polarized` on a diffuse sphere: equal S0 lanes.
* **`path_nocaustics` `unpolarized`** (2026-11-26): in a polarized variant the path carries the light's intensity alone (R, G, B and the near-infrared lane), each BSDF and emitter value its Mueller matrix's (0, 0) entry, no basis rotations; the result is a depolarizer (S0, zero S1 to S3). No BSDF changes: Dr.Jit leaves the BSDF and emitter call outputs nothing reads out of the kernel. REF_CS02 512 x 384, 16 spp, same seeds: GPU 5.5 ms (cuda_rgbn 5.4 ms, polarized 67.1 ms), frozen replay 7.8 / 9.3 / 64.3 ms; S0 within 0.04% of cuda_rgbn per lane. The server then renders its `rgb` mode on the polarized scene (`shared_rgb`): one scene on the GPU for polarized and unpolarized cameras, one load, recordings of one scene; switching polarization after both are recorded takes a second.
* `path_nocaustics` `hidden` and `hidden_specular`: lights a camera ray (and, for `hidden_specular`, a non-diffuse bounce) passes through, Blender's light visibility switches.
* Two 3.9.1 build fixes: the `batch` sensor's traversal also registers `m_last_index`, and a build without `_ad_` variants links `drjit-extra`.
* **`path_nocaustics` light grid** (2026-11-28): the scene's lights picked per place instead of once for the whole building. The server
  gives the integrator a 1 m grid of alias tables (`grid_meta`, `grid_pdf`, `grid_prob`, `grid_alias`, `grid_lut`; `build_light_grid`);
  next-event estimation draws the light from the hit point's cell and the emitter-hit MIS uses the same pmf. See *Mitsuba against Cycles*.
* **`path_nocaustics` `hidden_tab`** (2026-11-28): the hidden lights as a table the server writes (shape registry id -> hidden), not a
  comparison with each one. The comparisons wrote registry ids into the render kernel; with Mitsuba's parallel XML load those ids
  changed from run to run, so did the kernel's code, and its compiled form never came from the cache (see *First frame*).
* **Deterministic mesh merge** (2026-12-15, `mitsuba/mitsuba_merge_deterministic.patch`): the `merge` shape (every XML load
  merges meshes by default) emitted its merged meshes in `std::unordered_map` order, keyed by BSDF pointers, so `scene.shapes()`, the
  OptiX build order and the hit on coincident surfaces (BUNDANG11_08's two `small_whole_crystal_chandelier_*__part_2` lie on each
  other) changed from run to run, even with a serial load. The albedo table had 380–383 shapes on BUNDANG11_08 (395–401 on the 5090)
  run to run. Now first-seen order: 6 loads gave the same shape order and a bitwise-equal albedo table, 3 `path` frames (512x384
  16 spp, three 3090s) bitwise equal.
* **Recording time with pushable objects** (2026-12-17, `mitsuba/shapegroup_trivial_csi_optix.patch`): with bodies, pushed objects
  are instances, and `ShapeGroup::compute_surface_interaction` (never called on OptiX, a hit names the child mesh) was still traced
  once per group, its call over all shapes nested inside. Now it returns zeros on CUDA, as `Instance`'s does. Robot spawn to first
  picture on BUNDANG11_09 (5090, `jai_fusion_night`): 425 s -> 170 s, same frame.
* **`cyclestex`** (2026-11-28, `mitsuba/cyclestex.cpp`): Blender's texture nodes evaluated per lookup with Cycles' own functions. See
  *Procedural materials*.

```bash
git clone --recursive --branch v3.9.1 https://github.com/mitsuba-renderer/mitsuba3 mitsuba3-3.9.1
cd mitsuba3-3.9.1 && git apply <opticalnav_sim>/mitsuba/mitsuba-3.9.1-opticalnav.patch
(cd ext/drjit && git apply <opticalnav_sim>/mitsuba/drjit_optix_split_modules.patch)   # parallel OptiX compile (see First frame)
git apply <opticalnav_sim>/mitsuba/mitsuba_merge_deterministic.patch   # same shape order every load (see below)
git apply <opticalnav_sim>/mitsuba/shapegroup_trivial_csi_optix.patch   # much shorter recordings with pushable objects
mkdir build && cd build && cmake -GNinja .. -DPython_EXECUTABLE=/usr/bin/python3.10
# in build/mitsuba.conf: "enabled": ["scalar_rgb", "cuda_rgb", "cuda_rgb_polarized", "cuda_rgbn_polarized", "cuda_rgbn"]
cmake . && ninja
```

On Device 1 (`/home/jinnyeong/robomituba-build/mitsuba3-3.9.1`), with the 3.9.1 build, RGBN and the server changes of 2026-10-13, an `active_polar` RGB+NIR frame at 4 spp went from 244 ms to about 70 ms with a moving camera, and a scene loaded in 65–85 s instead of 144 s. The `.cpp` files in `mitsuba/` are the patch's versions of those plugins.

**Build** (once per host and Python version):

```bash
cd robomituba/modules/mitsuba3          # or: git clone --recursive https://github.com/mitsuba-renderer/mitsuba3
mkdir -p build && cd build
cmake -GNinja .. -DPython_EXECUTABLE=/usr/bin/python3.10 \
    -DMI_DEFAULT_VARIANTS=scalar_rgb,cuda_rgb,cuda_rgb_polarized,cuda_ad_rgb_polarized
# MI_DEFAULT_VARIANTS seeds build/mitsuba.conf when it is created. In an existing build directory, edit its
#   "enabled": ["scalar_rgb", "cuda_rgb", "cuda_rgb_polarized", "cuda_ad_rgb_polarized"]
# and run cmake -GNinja .. again.
ninja                                    # tens of minutes; each variant adds compile time
```

Device 1's build is at `/home/jinnyeong/robomituba-build/mitsuba3` and also enables `cuda_spectral`, `cuda_ad_spectral` and `cuda_ad_spectral_polarized`.

**Activate and check.** A build only imports in the Python it was configured with. With any other version, `import drjit` fails with "the Python version for which Dr.Jit was compiled (3.10.12) is incompatible with the current interpreter".

```bash
B=/home/jinnyeong/robomituba-build/mitsuba3
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$B:$LD_LIBRARY_PATH PYTHONPATH=$B/python   # or: source $B/setpath.sh
/usr/bin/python3.10 - <<'PY'
import mitsuba as mi, drjit as dr
print(mi.__version__, dr.__version__, "freeze:", hasattr(dr, "freeze"))
print([v for v in mi.variants() if v.startswith("cuda")])
mi.set_variant("cuda_rgb_polarized")
for spec in ({"type": "polarized_area"}, {"type": "path_nocaustics", "assist": "camera_assist", "assist_mode": "exclude"}):
    try:
        mi.load_dict(spec); print(spec["type"], "ok")
    except Exception as exc:
        print(spec["type"], "missing")
PY
```

On Device 1 this prints `3.7.1 1.2.0 freeze: True`, the CUDA variants, `polarized_area ok` and `path_nocaustics ok`.

### 3. Python packages

| Process | Python | Packages |
|---|---|---|
| render server (`opticalnav_sim.server`), `tools/check_parity.py` with a local renderer | the Mitsuba Python (3.10 on Device 1) | numpy, Pillow |
| `MatterSim` client, agents, `opticalnav_sim.eval`, replay and generation tools | any Python ≥ 3.8 | numpy (`pip install -e .`) |
| browser viewer (`opticalnav_sim.gui`), sample frames | any Python ≥ 3.8 | numpy, Pillow (`pip install -e .[gui]`) |
| `tools/record_episode.py` | any | numpy, Pillow, and the `ffmpeg` binary |

### 4. Scene packs

Build packs from a robomituba OpticalNav project with `tools/build_pack.py` (see *Scene packs*), or copy one from another host. With `--link hard` a pack costs no extra disk on the same filesystem; use `--link copy` for a pack you move elsewhere. Each scene folder holds its scene XMLs and assets (relative paths only), `scene.json`, the navigation support graph, the original episodes and a few dataset reference frames.

### 5. Start and warm up

```bash
cd opticalnav_sim
B=/home/jinnyeong/robomituba-build/mitsuba3
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$B:$LD_LIBRARY_PATH PYTHONPATH=$B/python:.
CUDA_VISIBLE_DEVICES=0 timeout 6h /usr/bin/python3.10 -u -m opticalnav_sim.server \
    --pack packs/opticalnav-v0.2 --port 18770 --modes polar,rgb --max-resident 2 \
    --preload infinigen_apartment_natural_v1_20268504:base:polar
```

* The start line should read `modes={'polar': 'cuda_rgbn_polarized', 'rgb': 'cuda_rgbn'} … freeze=True` (or `cuda_rgb_polarized` on a build without the RGBN variant).
* **Expect waits.** Loading a scene takes about 100 s (`--preload`, or the first request for it). The first frame of each spp and resolution records the freeze, about 25 s on the 3.9.1 RGBN build (light on and off together), 90–100 s per pass on the 3.7.1 build. Later frames replay in tens of milliseconds. With `--max-resident 1`, every scene switch pays the load and the recordings again. A variant switch within a scene does not reload (see *One resident scene for all three variants*); `base` and `perturbed` share their recordings. `GET /v1/status` (and the viewer's status bar) says which of these is running.
* **GPU memory.** Use `--max-resident 1` when the GPU is shared. Freeze recordings failed twice when the card was nearly full, and a server whose recording failed fails every later render until it restarts.
* **Shared machines.** Start servers under `timeout` so a forgotten one does not hold the GPU. Bind beyond localhost only with a token (`--host 0.0.0.0 --token …`). On WSL2, other machines reach the port only after Windows forwards it (`netsh interface portproxy add v4tov4 listenport=18780 connectaddress=<WSL IP> connectport=18780` and a firewall rule).

### 6. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ImportError: … Python version for which Dr.Jit was compiled (3.10.12) is incompatible` | wrong interpreter: run the Python the build was configured with |
| `libcuda.so` not found, or no CUDA device (WSL2) | `export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH` |
| `no Mitsuba variant for polar mode` | the build lacks `cuda_rgb_polarized` / `cuda_ad_rgb_polarized`: enable it in `mitsuba.conf` and rebuild |
| start line says `freeze=False` | Dr.Jit older than 1.0: every frame re-traces (~50 s polar); upgrade Mitsuba/Dr.Jit |
| `active_polar` missing for new scenes, `path_nocaustics=False` | build the fork's `path_nocaustics.cpp` with the assist options (`ninja path_nocaustics`) |
| `record(): … not permitted` or `error encountered while recording a frozen function` | a freeze recording failed, usually with GPU memory nearly full; restart the server, keep `--max-resident 1`, free the GPU |
| the server dies with `CUDA driver error 700` / `CUDA_ERROR_ILLEGAL_ADDRESS` | another process is busy on the same GPU: stop it, or start the server with `--ser off` (*One busy CUDA process per GPU* below) |
| `another render server with shader execution reordering on runs on this GPU` | two such servers kill each other: use the running one, or start both with `--ser off` |
| the first frame takes minutes | a scene load or freeze recording; see `GET /v1/status` or the viewer's status bar |
| every 30 s or so everything seems to stall for 3.6 s (WSL2) | the guest's clock: its `tsc` clocksource ran 10% slow against Windows (60.3 s against 67.0 s) and WSL stepped the wall clock forward 3.6 s every 32 s. Nothing stalls; a timer on `time.time()` sees the step (the code times with `time.monotonic()`). `echo hyperv_clocksource_tsc_page \| sudo tee /sys/devices/system/clocksource/clocksource0/current_clocksource`, or `wsl --shutdown`, re-reads the clock |

## API

| MatterSim | opticalnav_sim | Notes |
|---|---|---|
| `setDatasetPath(path)` | render-server URL | default `$OPTICALNAV_SIM_URL` or `http://127.0.0.1:18770` |
| `setNavGraphPath(path)` | connectivity directory | optional; otherwise fetched from the server |
| `setCameraResolution(w, h)`, `setCameraVFOV(rad)` | same | default is the dataset polar camera: 512x384, 90° HFOV |
| `setElevationLimits`, `setDiscretizedViewingAngles`, `setRestrictedNavigation`, `setBatchSize`, `setSeed`, `setRenderingEnabled` | same | init-only where MatterSim's are |
| `setPreloadingEnabled`, `setCacheSize` | accepted, no effect | the server owns scene residency (`--max-resident`) |
| `setDepthEnabled(True)` | raises | polarization only |
| `newEpisode`, `newRandomEpisode`, `getState`, `makeAction`, `close`, `resetTimers`, `timingInfo` | same | |

State fields `scanId`, `step`, `rgb`, `depth`, `location`, `heading`, `elevation`, `viewIndex` and `navigableLocations` behave as in MatterSim. `ViewPoint` has `viewpointId`, `ix`, `x`, `y`, `z`, `rel_heading`, `rel_elevation` and `rel_distance`.

Extensions:

| Call | Purpose |
|---|---|
| `setVariant("base" \| "perturbed" \| "active_polar")` | Default optical variant. A scan id `<scene>__<variant>` overrides it per episode. It applies from the next render, mid-episode too. |
| `setActiveLight(enabled)` | The camera-mounted active polarized light on (`active_polar`) or off (`perturbed`), from the next render. The server reuses the loaded scene, so switching reloads nothing. |
| `setRenderMode("polar" \| "rgb")` | `polar` renders the dataset's Stokes sensor. `rgb` loads the same scene without the Stokes wrapper on a non-polarized variant, so it is faster and returns `state.radiance` only. |
| `setDenoiser(True)` | Runs the OptiX AI denoiser on every frame, with albedo and normal guides when the server renders the frame (see *Denoiser guides* below). In polar mode it denoises the images behind linear polarizers at 0°, 45°, 90° and 135°, `(S0±S1)/2` and `(S0±S2)/2`, then recombines S0, S1 and S2; S3 stays as rendered. |
| `setRenderSpp(n)`, `setRenderSeed(s)`, `setStokesDtype("float16" \| "float32")` | Noise and precision. Dataset frames used 1024 spp; the default is 64. |
| `teleport(scanIds, positions, headings, elevations)` | Start at free camera poses. A position is `[x, y, z]` in the connectivity frame, with z the height above the floor. `location.viewpointId` is the nearest viewpoint, and moving to a candidate snaps back onto the graph. |
| `renderCamera(scanId, camera_to_world)` | Render one raw dataset camera, such as `index.jsonl` `camera_to_world`. Returns `{rgb (RGB), s0..s3}`. |
| `state.radiance`, `state.stokes`, `state.camera_to_world`, `state.variant` | Linear RGB radiance (equal to S0 in polar mode), the polarization images (polar mode only), the exact camera that rendered them (dataset convention), and the variant used. |
| `opticalnav_sim.stokes.derived(s0, s1, s2)` | DoLP, AoLP and normalised S1/S0, S2/S0, computed as the dataset defines them. |
| `opticalnav_sim.RenderClient(url).render([...])` | Low-level batch rendering of dataset-convention cameras. |

## Conventions

* **Connectivity / state frame.** The frame is right-handed and z-up, like Matterport3D: `(x, -y_dataset, height)`. `heading` follows MatterSim: 0 looks along +y, and positive turns right. `elevation` is measured from the dataset camera's pitch (about -8.5 degrees), so `elevation = 0` reproduces dataset views exactly. Positive elevation looks up.
* **Joining with the training data.**
  * `viewpointId` is the dataset `vp_id`, a `support_pose_*` node of `navigation_support_graph.json`.
  * Dataset heading `h_XXX` is yaw XXX degrees. The simulator heading for it is `pi - radians(XXX)`, so discretised heading step k is `h_{(180 - 30k) mod 360}`.
  * `state.camera_to_world` uses the same row-major matrix convention as `index.jsonl`.
* **Camera.** At graph viewpoints the optical centre follows the dataset rig exactly. It sits at 1.5 m height, offset 0.1 m from the viewpoint in a heading-dependent direction. `tests/test_sim.py` reproduces stored dataset camera matrices to 1e-9. `teleport` puts the optical centre exactly at the given position.
* **Stokes.** The channels are linear RGB radiance per component, in reference basis `world_gravity_y_v1` (reference axis = world up), the same as the dataset `stokes_data.npz`.
* **Variants.** `active_polar` follows the protocol each scene was rendered with, recorded in `scene.json` as `variants.active_polar.protocol`.
  * `active_polar_flash_nocaustics_v1` (the re-rendered scenes) is `perturbed` plus a flash-only pass, summed as linear Stokes. The flash pass uses a camera-aligned linearly polarized `polarized_area` emitter and the `path_nocaustics` integrator.
  * `rgb_stokes_12_active_polar_compact_flash_v2` (older scenes) is a single pass with the room lights and a camera-aligned area flash together. In that protocol the polarizer sits behind the emitter, so the flash is effectively unpolarized. This matches those scenes' training data.
* **One resident scene for all three variants.** `perturbed.xml` is `base.xml` plus mirror and glass cubes (`mirror_auto_*`, `glass_auto_*`, 7–38 per scene) and their BSDFs, and nothing else differs. `active_polar` adds the camera-assist shapes: the flash rectangle, and in older scenes its polarizer. Older scenes' `active_polar.xml` is `perturbed.xml` plus those shapes, apart from the sensor that the server sets every frame. The server checks these relations when it plans a variant, and loads only the largest scene of a scan. `base` is that scene with the mirror and glass cubes collapsed to a point (degenerate triangles, so nothing hits them and they cast no shadow), restored from a copy for `perturbed`. Switching among the three edits GPU memory and loads nothing, so `--max-resident 1` keeps all three resident. `GET /v1/status` lists every variant that a resident scene serves.
* **Indoor lights and sky.** A view may also carry `"lights"` (a factor on every indoor emitter's radiance; 0 is all off, and the camera flash is not affected) and `"env"` (`{"map": "original" | <name>, "scale", "rotate_deg"}`). At load, the scene's environment emitter (a `constant` sky, or a plain `envmap`) is replaced by an `envmap` at 1024x512 whose pixels reproduce the original. Maps are the `.exr`/`.hdr` files in `<pack>/envmaps` (or `--envmaps DIR`), resampled to that size, and `GET /v1/info` lists them as `envmaps`. A uniform envmap rendered the same as the constant sky (0.28% apart at 1024 spp on a test scene, within noise). In the MatterSim API these are `setIndoorLights(level)` and `setEnvironment(name, scale, rotate_deg)`. In the viewer they are the 실내등 button (I), the 하늘 menu, and its rotation slider.
* **spp, denoising, sun.** The server records at `--freeze-spp` (default 16) only: a request for a multiple of it replays that recording several times with new seeds and averages (64 and 256 spp then took 0.47 and 1.0 s, with no recording). `POST /v1/denoise` (`RenderClient.denoise`) runs the OptiX denoiser on finished images, so the viewer accumulates raw passes and denoises the mean it shows, instead of averaging denoised 16 spp passes, which smeared detail. A sun in an environment map is spread over a Gaussian of `--sun-deg` degrees (default 8), keeping its power. Sunlight reaches a wall through window glass only along delta paths, which a path finds by chance, so a 0.5° sun carrying 62–83% of a map's light (`sunny_day`, `blue_hour`) rendered as fireflies. The peak drops from 133,920 to 114 for `sunny_day`; `overcast_day` is unchanged.
* **Progress.** `GET /v1/status` adds `activity.progress` while a scene loads or a frozen render records (`opticalnav_sim/progress.py`):
  * For a load: the files read so far, from Mitsuba's Debug log, against those the scene file names. A Device 1 apartment read 3528 files in 121 s.
  * For a recording: the call (1/2, 2/2), the stage, and the last log lines, from Dr.Jit's log hooked through ctypes (`jit_set_log_level_callback`). The stage is tracing, then code generation with kernels k/N. A Device 1 apartment took 22 s of tracing, then 68 s of code generation for one 107k-op kernel.
  * An estimate of the time left. A load uses the files times seconds per file. A recording uses an earlier recording of the same settings if there is one, otherwise the scene's size (BSDFs + textures + shapes in the XML) times seconds per element. Past rates are kept in `~/.cache/opticalnav_sim/freeze_timings.json`. On the second recording of a setting, the estimate was 181 s against 189 s taken.
  * The server listens before `--preload` loads, so the viewer shows all of this from the start.
* **Nothing here records again.** Hidden mirrors (collapsed vertices), the flash's place, light radiance (opaque `srgb`/`uniform` values) and the envmap's pixels, scale and rotation are all scene parameters that a frozen replay reads. Each is written once as an opaque value before the first recording: a plain Python float for `scale` would be baked in as a literal and record again on its first change. On a test scene, 8 such changes in a row made 0 new recordings, and every frozen frame matched an unfrozen render of the changed scene exactly. Shapes cannot be hidden by instancing them instead: a frozen render cannot trace the nested call into a shape group.
* **Near-infrared band.** Four plugins in `mitsuba/` turn this on. Copy them into the fork and build them (`ninja rgb2nir bandscale batch path_nocaustics`, 28 s on Device 1):
  * `rgb2nir.cpp` (`src/textures/`) wraps every base colour (`diffuse_reflectance`, `specular_reflectance`: 1281 slots in a Device 1 apartment). It returns the colour, or robomituba's `pseudo_nir_albedo`, `dot(max(c, 1 - c), [0.229, 0.587, 0.114])`, computed per lookup, so no second set of textures is loaded.
  * `bandscale.cpp` (`src/textures/`) scales a light's radiance per band.
  * `batch_slot_time.patch` adds `slot_time` to `src/sensors/batch.cpp`.
  * `path_nocaustics.cpp` (`src/integrators/`) adds `sky_nir`.

  A view's `"bands"` is `"rgb"` (the default), `"nir"` or `"both"`. **Both bands render in one call.** A `batch` sensor holds two copies of the camera, and `slot_time` gives the second slot's rays time 1. `rgb2nir` and `bandscale` read the ray's time, and `path_nocaustics` (`sky_nir`) scales the sky those rays see, so the left half is visible and the right half near-infrared. Each slot has 3 pixels a side to spare, cropped off, so the reconstruction filter does not blend the bands at the seam. On a test scene each half matched a single-band render (0.28% and 0.30%).
  * Light levels per band are shared `uniform` textures: `light_rgb_<group>`, `light_nir_<group>_<class>`, `flash_rgb`, `flash_nir`. Classes come from the scene file's `opticalnav-obj` notes: a `PointLampFactory` lamp without a panel shape is incandescent, ceiling panels and softboxes are LED. The near-infrared levels default to robomituba's `NIR_PASSIVE_SCALE_POLICY` (LED 0, incandescent 0.45, daylight 0.75; daylight 0.30 when the view's `"nir_nm"` is 940, where water vapour absorbs sunlight), and a view's `"nir"` overrides them. Changing a level or the flash band (`"flash_band"`: `"rgb"`, `"nir"` or `"both"`) writes a value and records nothing.
    Window glass is not in the defaults: the panes pass both bands alike, real ones hold near infrared back. For an indoor view lit through windows, give the level yourself, `"nir": {"daylight": x}` (`setNirScales(daylight=x)`):

    | Window (double glazing) | 850 nm | 940 nm |
    |---|---|---|
    | none (outdoors, ASTM G173) | 0.64 | 0.30 |
    | clear glass | 0.44 | 0.19 |
    | low-e that passes much of the near infrared (Cardinal LoE180, AGC iplus Top 1.1, ClimaGuard Premium2) | 0.36 | 0.13 |
    | low-e that blocks it (Viracon VE12M, VNE63, Solarban 67 and 70, Cardinal E366) | 0.03 | 0.006 |

    Medians of 4, 3 and 5 products' measured spectra (LBNL WinCalc's test products), each with a 6 mm clear pane, light at normal incidence; products of the last group reach 0.12 and 0.03. The view out of the window dims with it, so outdoor cameras keep the default. With the robot's flash on the choice matters little (GYEONGGI14_02: the median pixel at 850 nm falls to 90, 88 and 76 % of the default's); by daylight alone the picture scales with the level.
  * The uniforms are declared with distinct odd values and found by them after loading. The loader merges objects with equal properties, and uniforms declared alike (0 or 1) became one object that every switch wrote at once.
  * Near-infrared Stokes images are collapsed to luminance, `nir_s0..nir_s3` (HxW). In the MatterSim API these are `setBands`, `setFlashBand`, `setNirScales` and `state.nir_stokes`. In the viewer they are the 대역 and 조명 대역 menus and the NIR, NIR DoLP and NIR AoLP panes.
  * Measured on Device 1 at 16 spp, 512x384, steady frames: RGB 78 ms, RGB+NIR 149 ms, `active_polar` RGB+NIR with the flash in both bands 257 ms. Rendering the bands one after the other cost 310 ms, most of it two whole-scene parameter updates per frame.
  * **`cuda_rgbn_polarized` replaces the two slots** (see *Environment setup*): every render holds both bands, so `"rgb"`, `"nir"` and `"both"` cost the same and share one recording. The server turns the film's four lanes into the same RGB and near-infrared outputs as before (`stokes.rgbn_band`). `active_polar` at 16 spp, 512x384: 237 ms with two slots, 185 ms with RGBN, on the same 3.9.1 build.
* **Lighting modes.** `"lighting"` is `"none"`, `"fixtures"` or `"all"` (the default, as in the dataset). Fixtures are Infinigen's own lights: emitter cubes or ceiling panels at its lamp and ceiling-light meshes. `all` adds the room softboxes that robomituba's importer synthesizes for even fill (`light:softbox:...`). A light a mode leaves out is dark (its group's uniforms at 0) and lifted 3 m out of the room at full size. Rectangle lights load as two-triangle PLY meshes: the first write of a rectangle's `to_world` after a recording added 64 opaque inputs and recorded again, while vertex moves replay. In the MatterSim API this is `setLighting`; in the viewer, the 조명 menu or I.
* **Random mirrors and glass walls.** `tools/build_perturbation_pool.py` runs robomituba's `navigation_dataset.optical_perturbation` unchanged at density 4. Mirrors go on wall runs from the Infinigen wall meshes (or room rectangles when those meshes are gone), and glass walls across the viewpoint graph's longest edges with a detour left. The result is kept as `scenes/<scene>/perturbation_pool.json`, holding the cube XML (as robomituba's render daemon writes it) and, per glass wall, the R2R edges it blocks.
  * The server loads the whole pool hidden. `"mirrors": {"density": d, "glass": k}` shows d/4 of the mirrors by rank and the first k glass walls instead of the variant's own. Each pool shape has its own BSDF, a millionth apart, so the loader does not merge it into, say, the window glass.
  * The R2R graph is a lane graph, so most glass walls that block a lane cut part of the scene off. Those are flagged (`splits_r2r`) and used only with `"glass_blocking": true`.
  * MatterSim's `setMirrors(density, glass)` drops the blocked edges from `navigableLocations`. In the viewer this is 거울 배치 (데이터셋 / 랜덤 풀), 밀도 and 유리벽.
* **Switches on Device 1** (RGB+NIR, after the first recordings), none of them recording again:

  | Switch | Time |
  |---|---|
  | lighting none, fixtures and all, back and forth | 0.8–1.6 s |
  | pool density, glass walls, dataset mirrors | 1.3–2.1 s |
  | `base`, `active_polar` | 0.26–0.66 s |

  The time goes to rebuilding the acceleration structure.
* **One recording per pass, and nothing records again.** A frozen render's inputs are its arguments plus every live shape, emitter and sensor (Dr.Jit's registry), each variable keyed as literal or evaluated and by size. Three things changed those inputs after a recording, and each made recordings record once more (about 90 s each on Device 1):
  * A transform written from the host stays a literal until a render evaluates it. Frames that moved the flash and frames that did not gave two layouts, 64 opaque variables apart (43627 vs 43691). The server now evaluates every written transform at once (`Resident._evaluate_transforms`).
  * The dual sensor, made on the first RGB+NIR frame, joined the registry and changed every earlier recording ("number of elements in the input changed from 181902 to 181905"). Its first render also filled its slot index and film storage. It is now made, sampled once and prepared before the first recording at that size.
  * A recording's first call evaluated its literal inputs and prepared the film, so its second call recorded the whole render again. That is why every new spp and size used to record twice. `Resident._prepare_inputs` now does both before recording, with a frozen function that only takes the scene and the sensor.

  On a test scene, the viewer's switch sequence (walk, `base`, flash, lighting, sky, RGB+NIR, flash bands, back to RGB) went from 13 recordings to 4, one per key. Frozen frames matched unfrozen renders to 2e-7. On Device 1, 29 switches made no recording after the first of each kind. The RGB passes recorded once each (passive 104 s, flash 87 s, against 187 s and 170 s before), and the first RGB+NIR frame took 199 s with 2 recordings instead of about 7 minutes.
* **Active light on and off.** `path_nocaustics` renders the light passes with its assist options:
  * *passive* (`caustics=true`, `assist_mode=exclude`) is `path` with the assist shapes ignored: rays pass through them without a bounce and their emitter is never counted. This is `perturbed`.
  * *flash* (`assist_mode=only`) lights the scene with the flash alone, sampled directly, as the two-pass protocol's flash-only scene did. `active_polar` is passive plus flash for re-rendered scenes, and the scene's own integrator for older ones.
  * Checked on a test scene at 4096 spp against two separate scenes: the flash pass is bit-identical, and the passive pass differs by 0.14% (another seed differs by 0.57%).
  * Switching loads nothing and adds no GPU memory (21.4 GB in use with both recorded, on Device 1 with other processes holding about 8 GB). Each pass records its freeze once per spp and size (16 spp at 512x384: 187 s passive, 170 s flash). After that, alternating the variant on every frame took 151 ms per frame with the light off and 196 ms with it on (one request at a time, including the flash moving with the camera).
  * With the light off, the assist shapes are shrunk to nothing once, so frames update only the camera. With it on, the flash follows the camera, which takes a whole-scene update each frame.
  * Older scenes render every variant with the scene's own integrator, so on and off share one recording. Re-rendered scenes record their passive and flash passes together on the first frame of a spp and size: 255 s on Device 1 at 16 spp, 512x384, against 187 + 170 s one at a time. After that, alternating `perturbed` and `active_polar` frames took 260 ms and 402 ms.
* **The first switch recorded once more, now during recording.** On Device 1, after the first recording, the first switch of any kind recorded once more (about 85 s), and later switches never did. Dr.Jit's freeze log (`warn_after=2`) reported "The number of opaque variables in the input changed from 42405 to 42469". Light and sky values did not set it off; a moved shape did. Any switch away from the camera-only path re-parks the flash, and the first acceleration-structure rebuild after a recording changes the frozen render's inputs. The server now pays it while recording (`Resident._absorb`): it changes the lights, the sky and the parked flash once, replays, and puts them back. The first frame of a spp and size took 327 s instead of 241 s. After that, lights off, lights at 0.5, `sunny_day`, `base`, `active_polar` and `perturbed` each took 0.16–0.56 s, with no recording.

## Fidelity

Scene packs contain the exact Stokes scene files the dataset renderer loaded. For each variant this is the newest render version, found through the dataset's observation manifests. Each pack scene also stores a few dataset frames per variant under `reference/`, so parity stays checkable after the raw renders are gone.

```bash
python tools/check_parity.py --pack packs/opticalnav-v0.2 --scene <scene> --spp 256 [--variant base]
```

The check rebuilds the camera from viewpoint and heading (so it also tests the frame conventions) and compares Stokes images with the stored frame. Re-rendering a stored dataset view (`infinigen_apartment_natural_v1_20268504`, perturbed, `support_pose_00050` at `h_270`) gave these results.

| spp | mean S0 (dataset 0.3101) | mean abs S0 error / S0 |
|---:|---:|---:|
| 16 | 0.3101 | 4.5 % |
| 64 | 0.3100 | 2.4 % |
| 256 | 0.3100 | 1.3 % |

The residual falls with spp, so it is Monte Carlo noise rather than a scene difference. Through the full client and server path, a base view (`support_pose_00085` at `h_090`, 256 spp) gave these results.

| Check | Result |
|---|---|
| camera matrix error vs. dataset | 0.0 |
| mean S0 (simulator / dataset) | 0.18925 / 0.18922 |
| S0 correlation, 8×8 blocks | 0.99998 |
| S1 / S2 correlation, 8×8 blocks | 0.954 / 0.925 |

`scene.json` records where a pack cannot be exact:

* `variants_unavailable` lists variants whose staged scene file was deleted after rendering.
* `"inferred"` marks a variant whose scene file was matched by object ids because the dataset's observation manifests no longer exist. Those variants have no reference frames and are unverified.

### Frames by samples per pixel

![One view of REF_CS02 at 4096 spp and single renders at 16, 64 and 256 spp, as RGB, DoLP and AoLP](docs/media/spp_samples.jpg)

`blend_REF_CS02`, `base`, one view of the lab: single renders at 16, 64 and 256 spp (no accumulation, no firefly hold-back, no denoiser) against the mean of four 1024 spp renders. On this view S0 is off by 24.9%, 14.1% and 8.0% of the mean (mean absolute error) and DoLP by 0.043, 0.028 and 0.019: a lab lit through a window and by ceiling panels, with glossy metal everywhere, is a noisier scene than the Infinigen apartment this figure showed before (16.2%, 8.4%, 4.6% and 0.023, 0.012, 0.007 there, against the dataset's own frame). DoLP is drawn black to red over 0–0.2. AoLP maps 0–180° once around the colour circle (0° and 180° red, 90° cyan), with brightness DoLP / 0.2 so weakly polarized light goes dark, and nothing of the RGB image underneath. Polarization is noisier than intensity, so DoLP and AoLP need more samples than S0 to approach the reference. The errors are for this one view of another scene than the three-view averages in *Performance and hosting* (measured on the Infinigen apartments).

## Performance and hosting

The scene is loaded once (25–35 s) and stays on the GPU. Dr.Jit's kernel history splits each frame into four parts: CPU tracing of the scene into JIT IR, code generation, compile, and GPU ray tracing. The server reports all four in the `X-Render-Timing` header. These are the measurements on Device 2 (RTX 3090, Dr.Jit 0.4, no `freeze`), at 512x384 and 128 spp with the scene resident:

| Mode / variant | CPU tracing | code generation | GPU ray tracing | frame | with freeze (GPU + post) |
|---|---:|---:|---:|---:|---:|
| rgb, `cuda_rgb` | 9.3 s | 1.8 s | 0.56 s | 11.7 s | 0.63 s (1.6 fps) |
| polar, `cuda_ad_rgb_polarized` | 40.8 s | 8.0 s | 2.33 s | 49–53 s | 2.5 s (0.4 fps) |
| polar, `cuda_rgb_polarized` (per 128-spp pass) | 41 s | 8.5 s | 2.31 s | about 50 s | 2.4 s |

* **Tracing dominates.** Tracing and code generation repeat on every render call, whatever the resolution or spp; a 64x48 frame at 1 spp still took 10.6 s. Compile only happens for a new resolution or kernel, since the camera pose is not baked into the kernel.
* **The AD and non-AD polarized variants trace at the same cost** on this build.
* **GPU time grows linearly with spp.** rgb measured 0.56, 1.17 and 2.34 s at 128, 256 and 512 spp.
* **Freeze removes the per-call overhead.** It records the render once and replays its kernels, so with freeze a frame costs only GPU time plus post-processing. The server enables it automatically when the build has it.

| Build | Polarized variant | Freeze | Use |
|---|---|---|---|
| Device 1 (RTX 5090, Mitsuba 3.7, OptiX 8) | `cuda_rgb_polarized` | yes | Realtime evaluation. The production dataset renderer measured 2.6–3.9 s per view at 1024 spp with 8–12 view batches. |
| Device 2 `mitsuba3-optix7` | `cuda_ad_rgb_polarized` (+ `cuda_rgb`) | no | Correctness checks, at about 50 s per polar pass and 11 s per rgb pass. |
| Device 2 `mitsuba3-optix7-rgbpolar` | `cuda_rgb_polarized` | no | Same tracing cost as AD; no speed gain. |

The first frame for each spp and resolution records the freeze once per pass: about 90–100 s on Device 1. Later frames replay, for any camera and any seed. Use `--preload` to load scenes at start. Each server process serialises renders, and all Mitsuba calls run on its main thread; run one server per GPU to scale out. The server reads the pack's scene list at start, so restart it after adding scenes.

Without freeze, renders are split into passes to bound GPU memory: at most 64 spp in polar mode (`OPTICALNAV_SIM_SPP_CHUNK`) and 256 spp in rgb mode (`OPTICALNAV_SIM_SPP_CHUNK_RGB`). Each pass is traced again, so frame time grows with the number of passes.

The render server's film uses a box reconstruction filter (`OPTICALNAV_SIM_RFILTER`, default `box`; the scenes' `hdrfilm` names none, and Mitsuba's default is a Gaussian). With the Gaussian, each sample was spread over its neighbours and the noise was correlated from pixel to pixel (0.37 at one pixel), which the OptiX denoiser took for texture once it was small. That is why the denoiser used to change frames at 128 spp and above by only about 0.5%. Measured on CS02 at 512 x 384 (relative Laplacian on a plain wall), the denoised noise against the raw:

| spp | Gaussian: raw → denoised | box: raw → denoised |
|---|---|---|
| 16 | 0.53 → 0.016 | 1.34 → 0.002 |
| 64 | 0.30 → 0.19 | 0.76 → 0.005 |
| 256 | 0.165 → 0.164 | 0.43 → 0.013 |

The box film's raw noise is larger because nothing blurs it, and its correlation is 0.002. `OPTICALNAV_SIM_RFILTER=gaussian` renders as the dataset's exports did. Below 64 spp the denoiser makes blotches of the coarser noise, so the viewer and the robot cameras denoise a picture only from 64 spp on by default (`gui.DENOISE_MIN_SPP`, `OPTICALNAV_DENOISE_MIN_SPP`): a moving camera's 16 spp frames are shown raw, fireflies held back.

**Denoiser guides and consistency between frames (December 2026).** A view the server denoises (`"denoise": true`) also gets the first surface's diffuse albedo and shading normal through each pixel (`Resident.guide_images`: one ray a pixel, no noise, a frozen function like the render's), and the OptiX denoiser takes them as guides (`OPTICALNAV_DENOISE_GUIDES=0` turns them off). `POST /v1/denoise` (finished images, no camera) stays unguided. The guides cost about 17 ms a frame on PH56 at 512 x 384 (16 spp denoised: 16.1 → 12.9 fps); recording the guide kernel the first time at a new size took the server to 6.2 GB for a moment (3.1 GB after the trim). Measured on the PH56 walk (rgb, the viewer's options, against an exact 2048 spp render):

| | flicker between two seeds, same view | view-to-view disagreement, 7 cm / 1.1 m / 40° turn | error |
|---|---|---|---|
| 128 spp raw | 0.109 | 0.163 / 0.219 / 0.256 | 0.131 |
| 16 spp denoised | 0.023 | 0.058 / 0.117 / 0.085 | 0.072 |
| 16 spp denoised, guides | 0.017 | 0.052 / 0.128 / 0.081 | 0.066 |
| 64 spp denoised | 0.010 | 0.030 / 0.049 / 0.043 | 0.035 |
| 64 spp denoised, guides | 0.009 | 0.030 / 0.049 / 0.040 | 0.034 |

Disagreement: the error of one view (image minus the reference) warped into the other through depth and pose, against the other's own error, where both see the same surface. Denoised views agree far better than raw ones, partly because they are wrong the same way (smoothed texture). The disagreement grows with the baseline (a surface seen at another scale is smoothed differently); the guides help with seed flicker and short baselines, not with that. Two other ideas did not help on this walk: the OptiX temporal denoiser (with flow from depth and pose: error 0.072 → 0.085, the same with zero flow) and accumulating reprojected frames before denoising (error 0.072 → 0.14: the reprojected history blurs and its noise is correlated, which the denoiser keeps as texture).

**Mixing the last denoised picture (viewer).** A moving camera's denoised frames each carry their own low-frequency blotches, which crawl as the camera moves. `gui.DENOISED_TAA` (`OPTICALNAV_DENOISED_TAA`, default 0.3, 0 off) mixes that share of the last denoised picture shown, reprojected through both depths and held within 2 local standard deviations of the new frame, into a moving camera's denoised frame below `OPTICALNAV_DENOISED_TAA_MAX_SPP` (64) samples. How much the error changes from frame to frame (the PH56 walk; error against the exact render): 16 spp 0.060 → 0.047 at 0.3 (error 0.067 → 0.068), 0.050 at 0.5 (error 0.083); at 128 spp the mix makes it worse (0.024 → 0.027, error 0.024 → 0.031), so pictures of 64 samples and more are shown as denoised. More samples help most: 128 spp denoised crawls 0.024, 16 spp 0.060. For a moving camera with per-frame denoising, the viewer runs with `OPTICALNAV_TEMPORAL_SPP=0 OPTICALNAV_DENOISE_MIN_SPP=16`.

To measure a build, run `tools/benchmark_modes.py`. It sweeps mode, spp and denoiser over the scene's dataset reference views. For each setting it reports steady-state fps with a render / denoise / post-processing breakdown, and S0 error against the 1024-spp dataset frame.

```bash
python tools/benchmark_modes.py --pack packs/opticalnav-v0.2 --scene infinigen_apartment_natural_v1_20268504 \
    --modes rgb,polar --spp 128,256,512,1024,2048 --denoise off,on --frames 3 --out bench.json
```

### First frame

A scene's first frame is its load, the render kernel's compile and the frozen recording. The compile dominated (PH33: 6 s, 16–23 s with
procedural materials) and repeated on every server start: the kernel's code changed from run to run (hidden lights compared by registry
id, and Mitsuba's parallel XML load giving objects run-dependent ids), so neither Dr.Jit's nor OptiX's cache (`~/.drjit`) ever had it.
With `hidden_tab` and a one-thread load (`OPTICALNAV_LOAD_PARALLEL=0`, the default, about 3 s slower to load) PH33's first frame is 15 s
from the second start on (compile 0.13 s), 35 s before; a new scene or material combination still compiles once (25–40 s). What is left:
Mitsuba parsing about 6 s, Python setup (light grid, hidden shapes, weights) about 2.5 s, tracing and two recordings about 4 s. To see a
first frame's parts: start the server with `--kernel-history` and read `compile_s` in `X-Render-Timing`; `OPTICALNAV_PRINT_IR=1` writes
every kernel's code to the log (diff two runs to find what changes a kernel). `OPTICALNAV_JIT_TIMELINE=FILE` appends every Dr.Jit log
line with a timestamp to FILE (tracing, codegen and compile of each kernel can be read off it).

**The OptiX compile ran on one core** (2026-12-14, Device 2, 3090, OptiX 7.6 port): a heavy scene's kernels are mostly direct
callables (one per BSDF, texture, shape and emitter method; 310 in BUNDANG11_08's render kernel, 143 in its albedo table), and
`optixModuleCreateWithTasks` made two tasks of the whole module. `mitsuba/drjit_optix_split_modules.patch` (Dr.Jit core, apply in
`ext/drjit`) compiles each callable as a module of its own (with copies of the internal functions it calls) and the raygen with the
rest, all in parallel, and links them in one pipeline. The code is the same, so the frame is the same (bitwise, below); OptiX's disk
cache then keeps each callable on its own, so a kernel that differs in a few callables (another seed, a scene sharing materials)
compiles only those. `DRJIT_OPTIX_SPLIT=0` compiles one module as before. BUNDANG11_08, cold caches, 3090 / 32 cores (Device 2;
the 5090 below):

| | one module | split |
|---|---|---|
| albedo table (`albedo_table`) | 146.5 s | 20.8 s (8.7 s from the OptiX cache) |
| render kernel, 16 spp | 410–424 s | 39–48 s |
| same kernel, other seed | 410 s (recompiled) | 2.5 s |

Albedo tables of both bitwise equal; the spawn-0 view, 512 x 384, 16 spp, same seed, box filter (`stokes`/`path` of base.xml),
bitwise equal (max abs diff 0, PSNR inf); a Cornell box with six BSDFs too. The OptiX cache of the split
kernels took 49 MB for this scene.

The 5090 machine (32 threads, 2026-12-15, through the render server: load, albedo table and a first 512 x 384, 16 spp
view, cold Dr.Jit, OptiX and albedo caches; `/mnt/d/opticalnav_goldpass/b11_test`). b10 is one module, b11 the split:

| first view, cold | b10 | b11 | albedo table b10 / b11 | render kernel build b10 |
|---|---|---|---|---|
| BUNDANG11_08 | 236.6 s, 231.6 s | 99.7 s, 99.5 s | 75.9 s / 20.5 s | 98 s |
| SEOUL9_07 (1495 meshes) | 1367.8 s | 353.4 s | 580.6 s / 118.3 s | 649 s |

Another seed costs 0.1 s on both: the seed is a runtime value of the frozen kernel, not a constant. The frames of b10 and
b11 are not bitwise equal here, but neither are two cold runs of one build (BUNDANG11_08: b10 against b10 mean abs diff
0.0105, b10 against b11 0.0072): the albedo table changes from run to run (395 to 401 shapes met by the same rays), a
nondeterminism older than the patch, not yet traced.

### Pipelining and the frame-rate ceiling

![Frame rate by samples per pixel: measured, estimated overlap ceiling, GPU limit, and measured with pipelining](docs/media/fps_by_spp.png)

A server that handles one request at a time renders on the GPU, then post-processes and sends on the CPU, and the GPU idles meanwhile. Overlapping one frame's CPU work with the next frame's GPU work shortens the frame interval to the longer of the two. The estimate below was made from the measured GPU time and about 100 ms of CPU work per frame, before the overlap was built.

| spp | one request at a time | overlap ceiling (estimate) | GPU limit (estimate) | bottleneck |
|---:|---:|---:|---:|---|
| 16 | 7.0 | ≈ 10 | 25.7 | CPU |
| 32 | 5.5 | ≈ 10 | 13.0 | CPU |
| 64 | 3.9 | 6.5 | 6.5 | GPU |
| 128 | 2.5 | 3.2 | 3.2 | GPU |
| 256 | 1.44 | 1.6 | 1.6 | GPU |
| 1024 | 0.41 | 0.39 | 0.39 | GPU |

**Measured after building it (16 spp).** Pipelined views on the render server, camera-only updates and a render loop in the viewer brought the viewer to about 11.5 fps while accumulating (from 7.0). The render server alone reached 11.4, 12.7 and 13.9 fps with 1, 2 and 3 requests in flight. That is past the old estimate because the per-view CPU work fell from ~100 ms to ~45 ms (camera update 15–30 ms, freeze replay ~23 ms). It is still short of the GPU limit, because that CPU work is as long as the GPU work and the camera update waits for the previous view's GPU work.

* **Ceiling on one GPU at 512×384.** About 6.5 fps at 64 spp and 3.2 fps at 128 spp, where the GPU is the bottleneck. Below 32 spp the CPU side decides. Getting near the GPU limit (25.7 fps at 16 spp) needs the per-view CPU work cut further, for example double-buffered cameras so the update does not wait for the GPU.
* **One agent cannot overlap.** Its next action waits for the current observation. Overlap pays off only with several environments at once (`setBatchSize` N, several clients, or the viewer's render loop).
* **More GPUs.** Run one server per GPU; throughput grows almost linearly.
* **One busy CUDA process per GPU** (or `--ser off`). Polarized kernels with shader execution reordering on (Dr.Jit's default on RTX 40 / 50) die of `CUDA_ERROR_ILLEGAL_ADDRESS` (700) when any other process keeps the GPU busy: a second server, stock Mitsuba, plain CUDA compute. Measured November 25, 2026 (RTX 5090, Windows driver 580.97 under WSL2, 1024 spp frames of `floorH3_hotel`):

  | condition | frames | crashes |
  |---|---|---|
  | one server alone, SER on | 1005 | 0 |
  | next to a busy process (a second server or stock Mitsuba), SER on | 159 | 21 |
  | the same, SER off | 95 | 0 |

  Every death leaves an `nvlddmkm` event 153 in the Windows system log (2263 of them since September). Two stock Mitsuba processes without any of this server's code crash too (`cuda_rgbn_polarized`, cornell box); plain RGB kernels did not, nor polarized ones next to an idle CUDA context. Ruled out: GPU memory (19.8 of 32.6 GB in use), out-of-bounds access (Dr.Jit's debug checks found none in 50 M paths), the OptiX callable stack (depth 1, sized for 2; four times the size changed nothing), register spilling to shared memory, and the mix of OptiX 580.95.05 with the 580.76.04 CUDA of this driver (580.76.05 crashed the same). Why a kernel with reordering does not survive sharing the GPU is in the driver or in Dr.Jit and is not known.

  So: `--ser on` (default) refuses to start a second polarized server on the GPU; `--ser off` is for a GPU shared with other work and takes 2.8 times as long a frame (17.6 s against 6.3 s alone). A job that is not one of these servers cannot be detected: start the server with `--ser off` next to training. Two servers on one GPU never were faster: one alone renders 6.3 s a frame, two with crashes 10.8 s each.

Self-hosting requirements are in *Environment setup*.

## Scene packs

`packs/opticalnav-v0.2` holds 16 scenes with 3,100 R2R episodes (2,324 train, 392 val_seen, 384 val_unseen).

* **Packs without a navigation graph.** A scene whose `scene.json` has `"spawn": [{"position": [x, y, z], "heading_deg": h}, …]` (connectivity frame) and no connectivity file starts at those points: `MatterSim` makes them viewpoints `spawn_0`, … with no edges, and the viewer starts at the first one and moves freely. The render server needs no graph at all (`GET /v1/scans/<scan>/connectivity` then answers 404).
* **Unused materials are left out at load.** Top-level `<bsdf>` and `<texture>` elements that nothing refers to are dropped before the scene loads (`server.strip_unreferenced`, after every text transform). A Device 1 apartment's `base.xml` carries 562 shared BSDFs no shape uses, and Dr.Jit traced every one into each recording: recording `active_polar` took 44.6 s and 14.2 s (light on, off) with them and 11.6 s and 3.3 s without, with the same image. `OPTICALNAV_KEEP_UNREFERENCED=1` keeps them.
* **Exceptions.**
  * `infinigen_office_20260823` and `infinigen_office_20260824` predate the support graph or have no renders, so they are not packed.
  * For `infinigen_apartment_natural_v1_20260827`, `_20260904` and `_20260828_lit_texturecan_v1_structural_pbr_v1`, variants are inferred and unverified.
  * The base variant of `large_residence_v1_20273004` is unavailable.
* **Episode length.** Episodes live on the 0.25 m support lattice, so a shortest-path agent needs about 230 steps per episode (30 m on average). R2R's panoramic graphs need about 5. The shortest-path agent in `examples/run_agent.py` reaches SR 1.0 / SPL 1.0 on val_unseen, which checks the graph, tasks and evaluator together.

Build packs with `tools/build_pack.py` from a robomituba OpticalNav project.

```bash
python tools/build_pack.py --project <robomituba>/out/opticalnav/opticalnav-v0.2 --out packs/opticalnav-v0.2 \
    [--scene SCENE ...] [--link hard|copy]
```

```
packs/<name>/
  connectivity/<scene>_connectivity.json   connectivity/scans.txt
  tasks/R2R/data/R2R_{train,val_seen,val_unseen}.json
  scenes/<scene>/{base,perturbed,active_polar,active_polar_flash}.xml  scene.json  r2r.json  assets/  reference/
  scenes/<scene>/navigation_support_graph.json  episodes/<split>/<episode_id>.json
```

Assets are hard links by default, so a pack costs no extra disk on the same filesystem. Use `--link copy` to produce a pack you can ship. Annotations follow R2R: `scan`, `path`, `heading`, `distance`, `instructions` and `path_id`, plus `episode_id`, `goal_node` and `actions`. Episodes come from the dataset's support-graph episodes with consecutive duplicate nodes removed.

Then compact the assets with `tools/compact_assets.py`. It needs Mitsuba, and a second run changes nothing. It makes two changes:

* **Textures.** Each texture is renamed by its content hash, so identical images become one file. Materials that now name the same files load as one object: Mitsuba's loader merges equal nodes, and the meshes sharing a material merge too.
* **Meshes.** Each OBJ is converted to a binary PLY by Mitsuba's own OBJ loader. Each PLY is loaded back and checked against the OBJ: positions, faces and UVs must match exactly, normals within 1e-6.

New files go next to the hard links and the old ones are unlinked, so the robomituba project is never touched.

```bash
python tools/compact_assets.py --pack packs/opticalnav-v0.2 [--scene SCENE ...] [--keep-unused]
```

Results on `infinigen_apartment_natural_v1_20268504` (perturbed, unused materials left out, Mitsuba 3.7):

| | Before | After |
|---|---|---|
| Texture files | 2,951 | 916 |
| Mesh files | 576 OBJ, 3.07 GB | 575 PLY, 0.92 GB |
| Scene folder | 3.2 GB | 1.0 GB |
| Distinct BSDFs | 487 | 194 |
| Meshes after merging | 487 | 194 |
| Load from local disk | 14.5 s | 3.1 s |
| First render, tracing | 11.8 s | 2.4 s |

The image matches the original within Monte Carlo noise.

On the render server (Mitsuba 3.9.1, `cuda_rgbn_polarized`, active_polar, 4 spp at 512x384, unused materials left out), measured on the same scene:

| | Before | After |
|---|---|---|
| Load | 84–87 s | 5.4 s (local disk) |
| Active recording | 11.6 s | 8.2 s |
| Passive recording | 3.3 s | 1.1 s |
| Frame | 45.6 ms | 39.2 ms |

Loading from a network share costs far more than any of this: 116 s instead of 3.1 s on the `/jarvis` CIFS mount. Keep packs the server loads on a local disk.

**Decimating a built scene.** robomituba reduces meshes at import (Blender, before the texture bake). Scenes built without that can be reduced afterwards with `tools/decimate_meshes.py`, after compaction. It needs `pip install pymeshlab xatlas`.

```bash
python tools/decimate_meshes.py --pack packs/opticalnav-v0.2 --scene SCENE [--ratio R] [--min-faces N] [--dry-run] [--keep-unused]
```

* **Policy.** robomituba's `ir_semantic_lod_v1` ladder:
  * Meshes under 50k triangles are kept (`--min-faces` moves the line: a market of product meshes holds most of its triangles between 5k and 50k).
  * Larger meshes keep at most 30% of their triangles, 10% from 250k, 3% from 1M and 1% from 5M.
  * Glass, mirror and metal shapes keep at least 60%; emitters are left alone.
* **How a mesh is reduced** depends on how its material reads the UVs:
  * Continuous UV atlas: texture-aware quadric collapse, so the existing textures still fit.
  * One UV island per triangle: Infinigen bakes some objects that way. The welded geometry is collapsed, xatlas lays out a new atlas, and each texture is baked again from the closest point of the original surface. The normal map is dropped.
  * No texture: only the geometry is reduced.
* **Checks.** Each mesh is measured against its source: surface distance under 1% of its size, and UV shift under 2 texels. A mesh over the limits is retried at twice the fraction, then kept.
* **Records.** `scene.json` records every mesh under `mesh_decimation`.

On `infinigen_apartment_natural_v1_20268504`:

* 76 of 77 meshes over 50k triangles were reduced: 34 kept their atlas, 25 were re-baked and 17 had no texture.
* Triangles went from 9.0 M to 2.8 M, and the scene folder from 949 MB to 384 MB.
* Renders match within Monte Carlo noise.

The geometry no longer matches the dataset's reference frames exactly.

**Render test without the GPU.** `tools/cpu_check.py` tests a pack scene on the CPU (Mitsuba's `scalar_rgb`, no server, `CUDA_VISIBLE_DEVICES=` empty): the server's own scene preparation (lamps lit from their parts, tags), `path_nocaustics` with the softboxes hidden, RGB intensity only (no Stokes, mirrors or flash). It loads the scene, renders four headings from each spawn point and fails on a black or non-finite view, saves a contact sheet, and with `--apply-spawns` picks the start poses from depth the way `check_spawns.py` does. A scene loads in 6 to 190 s and its 4 to 12 views render in 1 to 8 s at 192x144, 32 spp. On the 22 scenes of the October 2026 batch, none failed.

**Glass, frost and doors of Infinigen offices.** Three things in the imported scenes made the glass partitions wrong, each fixed after the fact by a tool run on a built scene (rebuild it to undo):

* **Single-sheet glass bends what it shows.** Partitions, window panes and big glass panes are one zero-thickness sheet with `dielectric` (ior 1.5). A dielectric refracts a ray and sends it on bent; with no back face to leave through, a ray crossing the sheet at 40 degrees left it 23 degrees off (measured on floorO2's partition), so everything behind the glass was shifted and warped. `thindielectric` would go straight but has no polarized variant (its source says so: the reflection would lose its polarization). `tools/slab_glass.py` gives each sheet mesh under 3 mm a thickness of 6 mm: its triangles twice, 6 mm apart along the normal, the back copy turned inside out. A ray enters by one face and leaves by the other, parallel to where it came, and both faces use the polarized `dielectric`. The importer's newer generators build 6 mm slabs themselves, and a mesh already 3 mm thick is left alone.
* **Frosted film is an opaque band.** `GlassPartitionFrost_*` (the privacy film, 1.65 m high, coplanar with the glass) comes in as white plastic, so the office looked like a bare wall from one side. `tools/open_doors.py` removes it (`--keep-frost` keeps it).
* **A closed leaf fills its doorway.** The same tool removes the leaf shapes of a door (`LiteDoorFactory_<seed>_.spawn_asset_<n>`) that stands closed in its casing (`DoorCasingFactory_<seed>_.spawn_asset_<n>`); a door swung open stays, and a door in the building's outer wall stays closed (`--exterior` opens it).

```bash
python tools/slab_glass.py --pack packs/opticalnav-sim-v1 [--scene SCENE] [--thickness 0.006] [--dry-run]
python tools/open_doors.py --pack packs/opticalnav-sim-v1 [--scene SCENE] [--keep-frost] [--exterior] [--dry-run]
```

Both write `scene.json` (`glass_slabs`, `doors_opened`). Applied to the 44 scenes of the pack: 17 sheet meshes became slabs, O2 lost 7 frost bands and B and J one each, and 5 closed interior doors were opened (D3 2, market 1, pivotHouse 2). The glass partitions that a kit built across a door casing (floorC, cafeP_nordic) need the importer's `*_glassfix` blends, not these tools. The random mirror pool was checked and is not the cause of a bare-wall look: none of O2's 55 mirrors lies within 25 cm of a glass pane.

**Grey textures as one channel.** The GPU holds every texture as float32, and roughness, metallic, occlusion and many albedo maps are grey (R = G = B) but stored as RGB PNGs. `tools/gray_textures.py` rewrites a texture whose channels agree within one 8-bit level everywhere (an RGB PNG without alpha, read by no normal map) as an 8-bit single-channel PNG, which Mitsuba reads as a monochrome bitmap, so it takes a third of the memory. On floorO2, 437 of 1,023 textures are grey: 1.42 GB less of 5.1 GB. Rendered from three views before and after, the mean differs by +0.016% and the pixel differences fall as 1 / block size (9.8% per pixel, 0.5% over 24 x 24 blocks): Monte Carlo noise, no bias; the converted scene also renders in the polarized GPU variant. Over the 44 scenes it saves 40.3 GB of GPU float32 in all. Rebuild a scene to undo it.

```bash
python tools/gray_textures.py --pack packs/opticalnav-sim-v1 [--scene SCENE] [--dry-run] [--keep-unused]
```

**Start poses of graph-less scenes.** `build_pack.py` picks a scene's three spawn points from the authoring map's footprints, which cover the whole floor, so it took a grid corner: against a wall (0.2 to 0.9 m of open space in front), and in `sim_v2a_floorC` and `sim_v2a_floorA2` inside one, where every view was black. `tools/check_spawns.py` renders each candidate point of the three largest traversable regions (the server's raster preview, four headings, depth pass), scores a pose by its least open view (median depth, capped at 5 m) and takes the best one that the path tracer also renders lit:

```bash
python tools/check_spawns.py --pack packs/opticalnav-sim-v1 --server http://127.0.0.1:18770 \
    --project <robomituba>/out/opticalnav/opticalnav-sim-v1 --scene SCENE [--apply]
```

Without `--apply` it prints old and new poses and their openness; with it, `scene.json` gets the new `spawn` (each with `open_m`) and keeps the old under `spawn_before`. On the nine floors the open space in front of the spawn points went from 0.17 to 0.9 m to 1.1 to 4.4 m. Run it once the server serves the pack.

**Shrinking textures of small objects.** The GPU holds every texture as float32, so a scene of thousands of 512 px textures fills it before the BVH is built. `sim_v2a_floorM2_48500101` (a market, 1,772 objects) had 4,275 of them, 15 GB on a 32 GB card: frames took 10 to 112 s, a first mirror render 23 min, and the server died with CUDA out of memory when the raster preview started. `tools/shrink_textures.py` cuts each texture to its largest user's size:

```bash
python tools/shrink_textures.py --pack packs/opticalnav-sim-v1 --scene SCENE [--px-per-m 512] [--min-px 128] [--dry-run]
```

A texture gets `px-per-m` texels per metre of the longest side of the largest object that uses it, rounded up to a power of two, at least `min-px`, never more than it has. A 0.2 m bottle gets 128 px, a 0.5 m crate 256 px, anything of a metre or more keeps 512, and walls, floors and ceilings (2048 px) are untouched. On the market, 3,548 of 3,886 textures shrank (13.7 to 3.7 GB as float32) and the scene folder went from 1.0 GB to 0.6 GB. Frames then took 0.5 s (from 10 to 112), a mirror render 0.5 s, and the raster preview works (it needs fewer than 2^24 triangles: the market has 24.4 M, 15.1 M after `decimate_meshes.py --min-faces 5000`). Run it after `decimate_meshes.py`; `scene.json` records the run under `texture_shrink`. Rebuild with `build_pack.py` and `compact_assets.py` to get the full-resolution textures back.

The scene tools (compact_assets, decimate_meshes, and the server's compaction on start) take an exclusive lock on `<scene>/.compact.lock`. A second writer skips the scene instead of racing the first one.

### Mesh merging and movable objects (`tools/merge_meshes.py`, `tools/physics_tag.py`)

A converted `.blend` names every object a shape of its own: `REF_CS02` has 4,964 (leaves, screw holes, dial ticks) of 48 materials. Mitsuba's loader merges them into about 200 meshes, but the 4,964 come first and take Dr.Jit's registry ids, so the merged meshes have ids near 5,000. With a robot in the scene (its links are instances), every Shape call of a frozen render carries an offset table as long as the largest id, rebuilt at each replay: about 285 such calls times 5,075 entries, 11 ms a frame for every camera. `tools/merge_meshes.py` merges a scene's static meshes in the pack, one mesh per material: CS02 goes from 4,964 shapes to 258, a replay with the robot from 16.5 to 8.6 ms, a load from 0.8 to 0.1 s; triangles, area and the ground map are the same.

* **What stays apart:** emitters and lamp parts, lights the server finds by id (`light_*`, the flash, the dataset's mirrors and glass walls, robot bodies), shapes any file of the scene names, shapes that differ between the scene's variant files (so a variant stays "base plus its extra shapes"), and the movable objects below.
* **Reversible:** `merged_meshes.json` keeps every object (its note, file, XML, its slice of the merged mesh), so `--unmerge` gives back the scene files byte for byte, and the ground map reads a merged scene as it was. The original meshes stay in the scene folder.
* **When:** the converter merges after every conversion (`--no-merge` to keep objects apart), and the server merges a scene the first time it opens it (`--if-needed`; a text scan when nothing is to do; `OPTICALNAV_SIM_MERGE=0` turns it off). The status bar says `메시 병합` meanwhile.

**Movable objects** (`tools/physics_tag.py`, run just before the merge). For every object (its parts grouped by the converter's `object` note, the parent at the top of its Blender hierarchy, or, in older scenes, by asset prefix, label and contact) the tool estimates a mass (closed-mesh volume times a density by material, or shell area times a wall thickness), finds what holds it up (the floor, another object, a wall) and decides:

* fixed: structure (walls, doors, rails, pipes), over 2.5 m or 2 m² of floor, thinner than 3 mm or lighter than 30 g, a marking on the floor (under 2 cm), touching the ceiling, over 50 kg, nothing under it, carried by structure over 2 m (a downlight on a duct), fixed furniture (shelves, racks, benches, light fixtures), a plant without a pot;
* movable: a movable word (chair, stool, cart, box, case, bin, cone, ...; compounds first: hand truck, platform cart, step ladder) on something; else free-standing on the floor, under 1.2 m tall (2.2 m under 10 kg), 0.6 m² (1.5 m² when under 0.6 m tall) and 30 kg, off the walls (unless under 10 kg); else on something and under 10 kg and 0.6 m;
* robot-reachable: movable, standing on the floor (not on a rack's bottom shelf), its bottom within 0.4 m of it.

Ground is a ground word or a part with over 20 m² of upward faces (a street merged with its buildings, named by its material). Every object of 10 scenes was reviewed by eye and the rules redesigned on it: 94.9 % -> 99.5 % agreement, every pushable object found ([docs/physics_rules_review.md](docs/physics_rules_review.md); `tools/physics_review.py` draws the contact sheets, `tools/physics_eval.py` scores against `docs/physics_truth/`).

The decisions go to the scene's `physics.json` (each object's mass, centre of mass, bounding box, a convex hull of up to 64 vertices, friction, and the reason in words). On CS02: 322 objects, 79 movable, 13 at the robot's height (the service cart, a stool, cases, bins and binders on the rack's bottom shelf); on a cafe scene 30 of 127 (chairs, tables, stools); on a cafeteria 80 chairs. The merge keeps the reachable ones apart, and what lies on them (`physics.keep` in `scene.json`: `reachable`, `movable` or `none`; `physics.dynamic`: regexes of objects to treat as movable). Each kept object becomes one mesh per material (`dyn_<object>_<n>`) with a vertex attribute (`vertex_body`) that keeps Mitsuba's loader from merging it again. The viewer's scene tab lists them, the reachable first, with mass and reason, and the map marks them.

![The scene tab's movable objects of REF_CS02 and their footprints on the map (orange: at the robot's height)](docs/media/viewer_movable.jpg)

A shape holding several of one movable thing (PH33's bin asset, modelled as two cans) is split into its pieces, each its own body:

![PH33: one of the two bins of one mesh pushed 0.6 m, its twin left where it was](docs/media/viewer_2026-11-28/11_split_bins_push_one.jpg)

Limits: masses are estimates; a material's mesh across the room (ph19's fire extinguisher plates) is not split (nothing says what its pieces are); tools that edit a pack's XML by object id must run before merging or after `--unmerge`.

### Sharing packs

A pack is too large for git (71 GB, 60,740 files, mostly text OBJ meshes), so the code travels through GitHub and the scenes through a shared folder, one compressed archive per scene.

**Receiving.** You need `tar` and `zstd` (Ubuntu: `apt install zstd`), plus `pip install gdown` for a Google Drive link.

```bash
git clone https://github.com/divisonofficer/OpticalNav_Sim && cd OpticalNav_Sim
python tools/fetch_pack.py --from https://drive.google.com/drive/folders/15R3yz1y2VCdmBkJn_TE0O6gz6H6OzQtI --out packs/opticalnav-v0.2 --list        # scenes on offer
python tools/fetch_pack.py --from https://drive.google.com/drive/folders/15R3yz1y2VCdmBkJn_TE0O6gz6H6OzQtI --out packs/opticalnav-v0.2 \
    --scene infinigen_apartment_natural_v1_20268504                                              # or all scenes
```

`fetch_pack.py` downloads only the scenes asked for and checks each archive's sha256 against `manifest.json` before it unpacks it. It then rewrites `pack.json`, `connectivity/scans.txt` and the R2R task files for the scenes present, so a partial pack works with the simulator and the evaluator. Run it again with more `--scene` options to add scenes later. `--from` also takes an rclone remote (`<remote>:path`) or a local folder.

**Sharing.** `tools/export_pack.py` writes the archives and the manifest. Upload the folder as is.

```bash
python tools/export_pack.py --pack packs/opticalnav-v0.2 --out packs/share-opticalnav-v0.2 --verified-only
rclone copy packs/share-opticalnav-v0.2 <remote>:dataset/opticalnav_sim/opticalnav-v0.2 --progress
rclone link <remote>:dataset/opticalnav_sim/opticalnav-v0.2   # a link anyone can open; or share the folder in Drive
```

`--verified-only` leaves out the three scenes whose variants were matched by object ids (`scene.json` "inferred"). Hard links are stored as files, so each archive unpacks on its own. A Drive folder link lists at most 50 files for gdown, which is plenty for one archive per scene. `<remote>` is an rclone remote of storage type `drive`, set up once with `rclone config`. On WSL2 the browser step opens a localhost URL that Windows reaches.

## `.blend` to Mitsuba converter (`tools/blend_to_pack.py`)

robomituba's importer bakes every object's albedo, coverage, normal, roughness and metallic maps through Cycles (its own log comment: 976 objects in 13.6 hours). `tools/blend_to_pack.py` reads the `.blend`'s node graphs instead, in one Blender process, and writes a pack scene (`base.xml`, `assets/`, `scene.json`, `blend/scene.blend`) in seconds: sim_v2a_REF_PH19 (66 objects, 39,877 triangles, 32 materials, 12 lights, 16 alpha decals) converts in 4.8 s of Blender, 18 s with start-up.

```bash
# a scene the pack already has (its .blend, offset and spawns are reused) -> scenes/sim_v3_REF_PH19
python3 tools/blend_to_pack.py --pack packs/opticalnav-sim-v1 --scene sim_v2a_REF_PH19

# any .blend, no pack scene needed: offset from the bounding box, spawns from the .blend's cameras, the Blender world as the sky
python3 tools/blend_to_pack.py --pack packs/opticalnav-sim-v1 --blend /path/to/PH40_passed_r005.blend --scene-id sim_v3_REF_PH40
#   --link-blend            development: scene.json points at the source .blend (no 100 MB copy; the Cycles backend then needs that path)
#   --print-max-strength N  image Emission up to N becomes a lit print (default 5)
#   --instance-min-polys N  a mesh used 3+ times becomes a shapegroup from N polygons (default 2000)
#   --sky-rotation DEG      world map turn (default 270, measured)
```
Then restart the render server (it reads the pack's scenes at start) and pick the scene in the viewer (a `sim_v3_*` scene opens at the .blend's own cameras; `Cycles` in the viewer's Render tab renders the same pose from the .blend). Check a new scene against Cycles: render the spawn poses with both and compare the median radiance (0.85 to 1.5 so far) and the images.

* **Meshes**: evaluated, triangulated, split by material slot, into the Mitsuba world (`(bx + ox, bz + oz, oy - by)`), welded, binary PLY.
* **Materials** (from the Principled BSDF's values, not from names): `pplastic` (alpha = roughness squared, written here: the server does not apply `--alpha-power` to `blend_direct_v1` scenes), `roughconductor` for metallic >= 0.95 (eta and k from the base colour, Gulbrandsen), a `blendbsdf` of the two for a metallic map or a middle value, `dielectric` / `roughdielectric` for transmission >= 0.5, under `normalmap` (the author's own normal image), `mask` and `twosided`. Emission shaders become area emitters on their shapes.
* **Node graphs are evaluated, not baked**: an Image Texture seen through Mapping, HSV, Mix, Math, Map Range, Invert, Brightness/Contrast, Color Ramp ... is computed from the image's pixels (numpy). A graph with a procedural texture (Noise) or a colour attribute is written as a `cyclestex` program instead (see *Procedural materials*); a graph with a node the program does not have keeps the numpy path, where a noise texture counts as its mean (`procedural_fallback` in the report). A texture on **Object** or **Generated** coordinates (PH19's wall and floor: Object coordinates through a Mapping) gets its uv from the vertex's object coordinates, with the Mapping as the bitmap's `to_uv`. Mitsuba's PLY loader does not flip v and its images run top down: every `to_uv` includes v' = 1 - v (found on the "16" graffiti: IoU 0.95 against Cycles, 0.35 without).
* **Instances.** The evaluated depsgraph's instances are exported, not just `scene.objects`: trees, vines and grass are leaf and branch objects instanced on the vertices of a parent (PH37: 1,976 of them; without them the scene had no vegetation). A mesh used three or more times and of at least `--instance-min-polys` polygons becomes one Mitsuba `shapegroup` holding all its material parts, with one `instance` (matrix) per use: PH37's two tree meshes (29,000 polygons, 986 uses) are 29 M of 30 M triangles expanded, 1.0 M as a group. Dr.Jit's frozen recording traces every top-level shape (about 450 s for 8,000 shapes, 46 s for 1,100), so small repeated meshes are expanded instead (Mitsuba merges meshes of one material); mirrored copies, emitters, alpha cutouts and world-space textures stay separate shapes. A roughness under 0.1 (a puddle's 0.02) is floored to alpha 0.01 (`ALPHA_MIN`).
* **BOX projection** (PH33's brick, tiles, doors, carpet; PH19's wall and floor): an Image Texture on Object coordinates with projection BOX looks the image up by the axis pair of the surface's dominant normal axis (x -> (y, z), y -> (x, z), z -> (y, x), as Cycles does). The Mapping node's 3D scale, rotation and location are applied to the vertex's object coordinates first, per triangle; the uv written is the result. (FLAT, 28 textures of PH33: (x, y).) One mesh may cover a whole floor of walls (PH33's brick: x 4 to 27.5 m, y -1.5 to 26 m), which is why the importer needed a per-object bake of it.
* **BOX axes measured, not remembered**: on a cube in Cycles with a u = R / v = G gradient image, seen from outside u grows to the right: +x u = +y, -x u = -y, +y u = -x, -y u = +x, +z u = -y, -z u = +y; v = z on the x and y faces, x on the z faces (three faces had the wrong sign before: mirrored textures).
* **Image emission as a print**: an Emission shader coloured by an image, up to `--print-max-strength` (default 5: PH33's banners at 1, wayfinding signs at 3), becomes a `pplastic` with the image as albedo (it polarizes like a lit print; an emitter's light is unpolarized, DoLP 0); stronger ones (the room numerals, 14) stay emitters.
* **Emission is two-sided in Cycles** (a plane reads 5.0 from the front and from the back), a Mitsuba area emitter is not: a thin emitter (a painting, a sign, a screen) gets a copy facing the other way (PH33: 18); the copy sits 0.5 mm in front of the original on its own side: coplanar, the ray that met the original first (facing away) left the painting black. **A textured emitter breaks Dr.Jit's frozen recording** in the polarized CUDA variant (`record(): error encountered while recording a frozen function`; the same 20 emitters as constants render), so an image emission (PH33's paintings, banners, signs: 13) is flattened to its mean radiance, `textured_emission_flattened` in the report. Open: why, and a way to keep the image.
* **Alpha cutouts become geometry.** Mitsuba's `mask` hides a shape from the camera only, a shadow ray still stops at it: the wall behind a decal's transparent part went dark and sparkled. A planar quad with an alpha texture (decals, signs, number plates) is cut into opaque rectangles over a 256-cell grid where the alpha is above 0.5 (PH19: 16 decals, 3,889 rectangles).
* **The world is the scene's sky.** The Blender world (an HDRI with its Mapping and strength, a procedural sky, a gradient with noise ...) is rendered by Cycles with everything else hidden into `sky/world.exr` (1024 x 512 equirectangular, strength included; the camera looks along -x with +z up: Blender's own world lookup), and `scene.json` gets `"sky": {"file", "gain": 1, "rotation_deg": 270}`. The server registers it as the environment map `<scan>:sky` and `sky_for` returns it for a `blend_direct_v1` scene, instead of the default urban sky. Blender's and Mitsuba's equirectangular conventions differ by a quarter turn: measured on PH24 (the log-image correlation of the upward views against Cycles, rotations 90 / 270 / 0 / 180: 0.86 / 0.93 / 0.83 / 0.88), 270 is right. Sun lights become `directional` emitters (irradiance = strength, measured). PH19's median radiance against Cycles went from 1.2 to 0.98 with its own sky.
* **Coordinates a texture is looked up by**: UV (and the UV Map node), Object, Generated, and the Geometry node's Position (world space; the alley scene PH24's brick, asphalt and plaster use it: without it they were white).
* **Lights the camera does not see.** Every Blender light of PH19 and PH33 (32 area lights, 22 spots) has Ray Visibility > Camera off: Cycles shows no panel on the ceiling, only the light. The importer made visible emitter boxes of them (white squares under every ceiling). The converter names such a light `light_hidden_<i>_<name>`, and for `blend_direct_v1` scenes the server's `hidden` prefix is `light_hidden_` (camera rays pass through, the light still lights the room; the importer's scenes keep `light_softbox_`).
* **A lit sign** (an image Emission stronger than `--print-max-strength`, the room numerals at 14): the plate stays dark, the texels above half the image's peak glow as opaque rectangles cut from the image, on both sides (`glowing_cutouts`).
* **Lights** keep the importer's box format and `metadata.light` (now with `basis`: the light's own axes in the scene's frame); the server turns each box into the light's own kind when it loads the scene (`boxes_at_blender_power`): an area light keeps its size, shape and the way it faces; a spot becomes Mitsuba's `spot` (intensity `W / (4 pi)`, the cone's half angle as `cutoff_angle`, `beam_width` where Cycles' `spot_blend` edge reaches full); a point light a `point`, or a glowing sphere when it has a radius. A sun gets no box (it is the `directional` emitter; the server drops the box older conversions wrote).

**Blender's light power, measured.** Against Cycles (a lone light over a Lambertian plane, world black): an area light's radiance is `W / (pi A)` (disk, square and rectangle all within 1% of it), a point or spot light's intensity `W / (4 pi)` W/sr, a sun's irradiance its strength. The formulas the server used for the importer's scenes are `W / (pi^2 A)` and `W / (4 pi^2)`, pi times too weak; the fill softboxes and the sky hid it there, and those scenes keep them (their fill gain and sky were tuned against them). Scenes with the protocol `blend_direct_v1` get `watt_gain = pi`. A closed 6 x 6 m room with one 45 W disk: Mitsuba / Cycles 0.28 before, 0.81 to 0.92 after; PH19's median radiance over four poses: 1.19 to 1.28 times Cycles' (the importer's pack: 1.4 to 4.5 times).

### Lights hidden from reflections and glass (`hidden_specular`)

A Blender light whose Ray Visibility has Camera, Glossy and Transmission all off (the window light of CS02) is written as
`light_hidden_spec_<i>_<name>`. The `path_nocaustics` plugin's `hidden_specular` option (source: `docs/patches/path_nocaustics.cpp`,
build target `path_nocaustics` in the Mitsuba 3.9.1 tree) makes such a shape invisible to the camera and to any ray whose last bounce
was not diffuse (mirror, metal, glass, rough glossy), front and back; it still lights the room. Lights with only Camera off stay
`light_hidden_` (still seen in reflections, like Blender). A server on an older plugin loads without the option (the squares show).

## Mitsuba against Cycles

Measured on PH33 (and CS02, PH27) with the scene's `.blend` rendered by the Cycles backend at the same pose. The noise figure is the
relative MSE of the luminance against the engine's own 4096-spp mean, floored at (0.1 x the image mean)^2 (a fixed floor made it depend
on the image's exposure).

**Light sampling.** 58 % of PH33's light comes from three LED-strip meshes spanning the building (27 x 26 m); one emitter each, most light
samples went to a strip in another corridor. Three changes, each unbiased (the mean stays): emitting meshes over 2 m are cut into 1 m pieces
(`split_emitter_meshes`, `<id>__e<k>`, cached), the lights are weighted by their distance to the camera (`aim_emitter_weights`), and the
integrator picks each light sample from the hit point's 1 m grid cell (light grid, build b7). Switches: `OPTICALNAV_SPLIT_EMITTERS=0`,
`OPTICALNAV_VIEW_EMITTER_WEIGHTS=0`, `OPTICALNAV_LIGHT_GRID=0`.

| PH33, server camera | 16 spp | 64 spp |
|---|---:|---:|
| Mitsuba before | 1.46 | 0.35 |
| + meshes cut, camera-distance weights | 0.87 | 0.21 |
| + light grid | 0.66 | 0.16 |
| Cycles (no denoiser) | 0.57 | 0.08 |

![PH33 at 16, 64 and 4096 spp: Mitsuba before, Mitsuba with the light grid, Cycles](docs/media/mitsuba_light_grid_noise.jpg)

With the viewer's denoiser (on from 64 spp), the order turns: at 64 spp Mitsuba + denoiser 0.008 (69 ms) against Cycles + denoiser 0.048
(175 ms; its 64-spp fireflies smear into orange blots).

![PH33 at 64 spp, with and without the denoiser, against each engine's reference](docs/media/mitsuba_cycles_64spp_denoise.jpg)

**Lights.** Every Blender light became a 0.6 m square facing down; the server then made a spot a 5 cm disk inside a black tube (a real
object: shadows, reflections, a hard edge). With spots and points as Mitsuba's own lights and area lights facing their own way (above), PH33's
brightness against Cycles went from 1.15–1.26 to 0.92–1.00 and its blue excess (the 1000 W blue spots: B 1.37–1.58 x) is gone; CS02's three
spawn views read 0.96 / 1.03 / 1.13, PH27's 0.86 / 0.93 / 0.94.

![PH33: Mitsuba with the spot as a disk in a tube, with Mitsuba's spot, and Cycles](docs/media/mitsuba_lights_before_after.jpg)

### Procedural materials (`cyclestex`)

Blender's floors, walls and bricks are image textures under room-sized procedural layers: PH33's floor is a tile image times a Noise
(scale 0.5, stains) times a colour attribute (grime), mixed toward a dark, smooth colour by a second Noise (scale 1.6: wet patches, a low
roughness). The converter used to count every Noise as its mean (0.5) and an attribute as its average, so only the tile repeated, with
no stains and no wet sheen (and no warning).

`mitsuba/cyclestex.cpp` is a Mitsuba texture that evaluates the node graph the converter writes as a program (`op arg ...;` per node),
with Cycles' own functions taken from the kernel sources Blender ships (`scripts/addons_core/cycles/source/kernel/svm`, Apache-2.0; Perlin
noise from OSL, BSD-3-Clause): Noise (2D/3D FBM, distortion, colour), Map Range, Mix (every blend), Math, Color Ramp (Blender's 256-entry
table), Hue/Saturation, Mapping, Separate/Combine, Invert, Gamma, Brightness/Contrast, Clamp, Vector Math, Image and Attribute. The graph is
fixed per material, so the list is walked once while the kernel is traced: every node is plain Dr.Jit arithmetic in the render kernel.
Object and Generated coordinates are written per object as the hit position through the object's inverse transform (`opos`); a first
version read them as a mesh attribute, which is a dispatch over every shape of the scene at each lookup (PH33: first frame 300 s, a frame
2 s). A pushed object's procedural pattern therefore stays where the object was converted.

* Against Blender (a Noise Texture rendered on a plane, read at pixel centres): correlation 0.999999, mean difference 0.00002
  (`tests/test_cyclestex.py`).
* PH33's floor pattern against Cycles (band-pass correlation of the floor): 0.950 -> 0.976 at the stains' scale, 0.944 -> 0.973 finer.
* Cost (PH33 floor view, 512 x 384, 16 spp): rgb 24 -> 51 ms, polar 139 -> 183 ms.
* Polarization: the wet patches are smooth, so they reflect polarized: the floor's mean DoLP 0.21 -> 0.30, its 95th percentile 0.40 -> 0.67;
  the 16-spp DoLP error rises 0.106 -> 0.134 (Cycles renders no polarization to compare with).
* `OPTICALNAV_PROCEDURAL=0` loads the scene with each program's preview (its image or mean colour) instead; the raster and solid previews
  always show the preview. A Mitsuba build without the plugin needs that switch.

![PH33: Mitsuba before (noise as its mean), with cyclestex, and Cycles](docs/media/mitsuba_procedural_before_after.jpg)

![PH33 polarized: S0, DoLP and AoLP without and with the procedural layers](docs/media/mitsuba_procedural_polar.jpg)

## Scenes straight from `.blend` files

The render server can serve a `.blend` without a hand-made pack: it converts the file with `tools/blend_to_pack.py` into the *blend pack* (`packs/blend-cache`, scenes `blend_<file name>`) and caches the result (until the file, or the converter, changes).

```bash
python -m opticalnav_sim.server --blend /path/a.blend --blend /path/b.blend            # converted at start (seconds to minutes the first time)
python -m opticalnav_sim.server --blend-tsv promoted_ref_scenes.tsv                    # offered in the viewer's scene list, converted when chosen
python -m opticalnav_sim.server --blend-library /bean/infinigen_invers3r                # a scene library (ref/, cs/, old/ + MANIFEST moves): copies opened, never the originals
python -m opticalnav_sim.server --blend-dir /path/to/blends                            # the same for every *.blend in a folder
export OPTICALNAV_BLEND_TSV=/bean/.../promoted_ref_scenes_20261102.tsv                  # default list (also OPTICALNAV_BLEND_DIRS, ':'-separated)
```

The viewer's scene list then ends with a group **.blend 불러오기**; choosing one has the server convert it (the server's status shows `converting <id> in Blender`) and start it at the file's own cameras. `GET /v1/blends` lists the offered files (id, path, ready), `POST /v1/blend {"id" | "path"}` converts and serves one (`RenderClient.blends()` / `open_blend()`). The scene's `scene.json` points at the `.blend` itself (`--link-blend`), so the Cycles renderer renders the same file; to ship a scene, run `tools/blend_to_pack.py` without `--link-blend` (the `.blend` is packed into the scene folder).

**Scene gallery.** The viewer's scene picker is a gallery: a card per scene (its first finished frame, or the bird's-eye map of a scene converted from a `.blend`, else initials), a search box, the current scene first, then the served `.blend` scenes, the `.blend` files the server lists (marked *변환 필요*; clicking one starts the conversion in the background, the banner shows the elapsed time) and the packs' scenes. Pictures are kept in `~/.cache/opticalnav_sim/thumbs/`; `python3 tools/make_thumbs.py` fills in the packs' scenes by rendering each start view small (about 15 s a scene on this machine, the server loads each one: run it while the GPU is free).

**Bird's-eye map.** The converter renders the scene from above (`map/birdeye.png`, orthographic, Cycles on the CPU, everything above 2.4 m over the floor hidden: ceilings, roofs, tree crowns) around the author cameras and the place's geometry, and `scene.json` gets `"map": {"file", "bounds": [x0, y0, x1, y1]}` in the R2R frame the map draws. The viewer draws it under the viewpoint dots (the author cameras are the scene's spawn points). The render takes 10 to 30 s (CPU); `tools/blend_to_pack.py --no-map` skips it.

## Cycles backend (the scene's .blend, rendered by Blender)

A third renderer next to Mitsuba's path tracer and the raster preview: a view with `"renderer": "cycles"` (`sim.setRenderer("cycles")`, the viewer's **Cycles** button) renders the scene's own `.blend` with Blender Cycles on the GPU (OptiX). RGB only: `s0` is the radiance, `s1`..`s3` are zero. The camera is the simulator's (pose, horizontal field of view, size) and so is the sample policy: the viewer sends passes of 16, 16, 32, 64, 128 ... spp, each with its own seed, and accumulates them when the camera stops, as it does for Mitsuba. What does not carry over is everything Mitsuba-side (its lights, sky, flash, lighting groups, near-infrared, polarization): the `.blend`'s own lights and world are used. The viewer's denoiser switch still works (it denoises the accumulated mean).

**The `.blend` travels with the pack.** `tools/attach_blend.py --pack packs/opticalnav-sim-v1 [--scene S]` opens the scene's promoted `.blend` (robomituba's `promoted_ref_scenes_*.tsv`, by id) in Blender, packs every external image and the sky HDR into it and saves `scenes/<scene>/blend/scene.blend` (PH19 15 MB, PH33 94 MB); `scene.json` gets `"blend": {"file", "origin_offset", "source", "images_packed", "images_missing"}`. `tools/repack_scenes.py` runs it last, so a repacked scene keeps its `.blend`; share the scene folder as before and the `.blend` goes with it. The server lists the scenes that have one under `cycles.scans` in `GET /v1/info`; asking for Cycles on another scene is a 400.

**Frame.** The importer put a Blender point `b` at the plan position `(bx + ox, oy - by, bz + oz)` and the simulator's Mitsuba world is `(x, height, y)` of the plan: `Mitsuba = (bx + ox, bz + oz, oy - by)`, a rotation (`origin_offset` is the authoring map's). `cycles_backend.blender_camera` turns a `camera_to_world` into the Blender camera; checked on PH19's 12 lights (tests) and, side by side with Mitsuba at one pose, on PH19 and PH33 (the same doors, lights, extinguisher, signs and LED strips in the same places).

**Process.** One Blender (`blender -b scene.blend --python opticalnav_sim/cycles_worker.py`) for the last scene asked for; a request is one JSON line, the frame comes back as a float32 file in `/dev/shm`. Measured on the RTX 5090: Blender up in 10-14 s per scene (the first start after a driver or Blender change compiles the Blackwell kernels, about 5 minutes, then Blender caches them), 512x384 at 16 / 64 / 256 spp in 0.14 / 0.2 / 0.5 s, 0.7 s per 256 spp pass through the server. `OPTICALNAV_BLENDER` points to another Blender (default: robomituba's infinigen copy; its `lib/` has no soname links, `cycles_backend.lib_dir()` makes them once in `~/.cache/opticalnav_sim/blender_libs`); `OPTICALNAV_DRIVER_DIRS` the WSL driver dirs (default `~/driver-dist:/usr/lib/wsl/lib`, as for the OptiX note above).

**One GPU, two renderers.** `--cycles-gpu share` (default): Blender and the resident Mitsuba scenes stay loaded together; whichever runs out of GPU memory takes it from the other (Blender is stopped, or the Mitsuba scenes and Dr.Jit's cache are dropped) and retries once. `--cycles-gpu exclusive`: using one frees the other at once. By hand: `curl -X POST :18770/v1/gpu/free -d '{"backend": "cycles"}'` (`"mitsuba"`, or `"all"`) answers with what was freed and the GPU's memory. `--cycles-device CUDA` for a card without OptiX.

## Hardware in the scene: robots and cameras (`opticalnav_sim.hw`)

![The Ranger Mini with its mast of T-slot aluminium extrusions and two cameras on top, in CS02](docs/media/hardware_rig_closeup.jpg)

*The robot as the scene sees it: the Ranger Mini's own meshes, an 80 cm mast of 30 mm T-slot extrusions, the rig's cameras on its top.*

![Three poses of a drive: an observer camera, the rig's HDR camera and its 12-bit camera](docs/media/hardware_rig_cs02.jpg)

*Three poses of a drive (first version of the mast): a fixed observer camera (left), and the rig's two cameras through their measured calibrations: the LUCID TDR054S `left` (middle) and the TRI032S `12_left` (right), 1.18 m above the floor.*

![What the cameras deliver, through the sensor model and the ISP](docs/media/hardware_sensor_isp.jpg)

*Through the sensor model and the ISP. Top: the 24-bit HDR camera (tone mapped), the 12-bit camera at its auto exposure, and at six times that (30 % of the pixels full). Bottom: the 12-bit camera at 1/40 of it (read noise), the polarization camera's colour image, and its degree of linear polarization (edges light up: the sensor's four angles look at four places).*

Robots, cameras and the equipment on them are defined in Python and attached to one another, as in CARLA: move the base and everything on it follows. The robot is in the scene (its shadow, its reflection in a mirror, its polarization), and moving it rebuilds no mesh. The plan, with what is done and what is next: [docs/hardware_platform_plan.md](docs/hardware_platform_plan.md).

```python
from opticalnav_sim import hw
from opticalnav_sim.hw import Transform, cameras, robots

world = hw.SimWorld(scene="blend_REF_CS02", spp=64)                       # a render server at OPTICALNAV_SIM_URL
robot = world.spawn(robots.RangerMini2(), at=world.on_floor(20.9, -12.4, yaw_deg=110.0))
cam = world.spawn(cameras.LucidTDR054S(), attach_to=robot, link="top_plate",
                  mount=Transform((0.22, 0.0, 0.12), (0.0, 5.0, 0.0)))    # x forward, y left, z up; pitch > 0 looks down
pol = world.spawn(cameras.FlirBFS51S5PC(), attach_to=robot, link="top_plate", mount=Transform((0.22, 0.12, 0.12)))

robot.spec.apply(robot.state, hw.RangerControl("ackermann", linear=0.5, steering_deg=18.0))   # or hw.Twist(vx, vy, wz)
for _ in range(30):
    world.tick()                                                            # kinematics, 0.05 s a tick
frame = world.render(cam)   # frame.s0..s3 (Stokes, H x W x 3), frame.image (uint8), frame.intrinsics, frame.pose
```

A measured rig instead of cameras placed by hand (`hw.rigs`): a mast on the robot and the cameras of a multi-camera calibration on its top.

```python
rig = hw.rigs.spawn_camera_rig(world, robot, "multi_cam_calibration.yaml", cameras=("left", "12_left"))
hdr, twelve = world.render(rig["left"]), world.render(rig["12_left"])

raw, frame = world.capture(rig["12_left"])        # the sensor's raw (uint16 BayerRG12), and the Stokes render behind it
image = hw.isp.process(raw)                       # the camera's 8-bit image
```

* **Frames.** The world is the R2R frame (x, y, height); every actor and link is ROS REP-103 (x forward, y left, z up, yaw counter-clockwise from +x), so a mount is what a URDF or a tape measure gives. A camera's `optical` link is OpenCV's frame (z forward). `hw.camera_to_world` and `hw.to_mitsuba` are the only places that know the renderer's axes.
* **Ground: heights, obstacles, friction from the scene's own materials** (`opticalnav_sim.groundmap`, `hw.ground`). `world.load_ground()` (or `python3 tools/build_ground_map.py --scene <scene dir>`) samples the scene's meshes from above into a 5 cm grid, without the renderer (CS02: 22 s, 18 M samples): the height of every cell, the material of the surface a wheel can stand on, and each material's friction coefficient. The coefficient comes from what the scene says: the name gives the kind of surface (asphalt 0.80, concrete 0.75, epoxy 0.60, tile and terrazzo 0.50, grass 0.45 ...) and a state when the author named one (`apron_wet`: 0.75 x 0.55; `icy`: 0.10); without a named state the PBR roughness speaks (under 0.35 the surface is smoother than its kind: PH11's terrazzo at roughness 0.10 is 0.50 x 0.71 = 0.36), and a metal is 0.45. Every value is listed with its reason (`GroundMap.friction`) and can be overridden per material (`ground.set_material(name, mu)`) or per region (`ground.add_region(polygon, mu)`): optical roughness is not a friction measurement. With a ground map loaded a robot follows the floor (its height, roll and pitch are the plane of its four wheel contacts: an 8 degree ramp tilts it 8 degrees), and stops when its footprint would cover something more than a step (3 cm) above that plane (`robot.state.collided`); the part of a step that is free is still taken (it turns away from a wall or slides along it); outside the map is not driven onto.
* **Wheel dynamics** (`robots.RangerMini2(dynamics=True)`, `robots.ranger_mini(dynamics=True)`). A planar rigid body on four tyres: each tyre's force grows with its slip up to mu times its load, in the slip's direction (one friction circle for driving and cornering), mu taken under each wheel from the ground; the drives hold their speed setpoints with a torque limit. `state.twist` is the body's real velocity, `state.odometry` what the wheels' turning adds up to (encoders), `state.slip` and `state.mu` per wheel. Against the closed forms: braking from 1 m/s takes 0.084 / 0.254 / 0.510 m on mu 0.6 / 0.2 / 0.1 (v^2 / 2 mu g within 1.5 %); a hard start on mu 0.05 gains 0.245 m/s in 0.5 s (mu g t) while the wheels spin at 1 m/s and odometry reads 0.47 m for 0.06 m travelled; with the left wheels on 0.1 and the right ones on 0.8, braking turns the robot 6 degrees to the grip; with grip to spare the path is the kinematic one within 4 cm after 4 m. 1.1 ms a tick. Not modelled: load transfer, suspension, three-dimensional contact (kerbs, tipping).
* **Robot.** `robots.ranger_mini()`: the AgileX Ranger Mini, four steered and driven wheels, with its real shape when `packs/hardware/ranger_mini_v3` is there (`python3 tools/robot_from_usd.py --usd <robomituba>/assets/robots/ranger_mini_v3/ranger_mini_rokace.usdc --out packs/hardware/ranger_mini_v3`: 9 links, 202k triangles, wheelbase 0.494 m, track 0.365 m, wheel radius 0.100 m measured on the meshes), else as boxes (`robots.RangerMini2()`). Its numbers are the maker's manual's (V2.0.1: 738 x 500 x 338 mm, wheelbase 494, track 364, 64.5 kg, 1.5 m/s, 0.75 m/s past 20 degrees of steering, spin up to 3.259 rad/s). `RangerControl` has the robot's modes as its CAN command has them (`ackermann`: the inner wheel's angle, up to 40 degrees, which sweeps the manual's 810 mm minimum turning radius; `oblique`, `spin`, `lateral`); `Twist` is the driver's `cmd_vel`. Wheels turn at a rate, drive along their heading, and the body moves as they roll without slipping (least squares over the four); a change of mode turns the wheels with the base at rest. Links to attach to: `base_link` (on the floor), `chassis`, `top_plate`, `steer_*`, `wheel_*`. The speed and steering limits are estimates.
* **Cameras.** A sensor and a lens: `LucidTDR054S` (Sony IMX490, 2880 x 1860), `LucidTRI032S` (IMX265, 2048 x 1536), `FlirBFS51S5PC` (IMX250MYR, 2448 x 2048, colour polarization), each with the Fujinon HF6XA-5M 6 mm by default. `render_scale` (default 0.25) is the share of the sensor's resolution that is rendered; `spec.intrinsics()` is the camera matrix and distortion of that image. `CameraSpec(calibration=Intrinsics(...))` replaces the lens model with a measured one.
* **Calibrated rigs.** `hw.calibration.RigCalibration.load` reads OpenCV's YAML of a multi-camera calibration (`k_X`, `d_X`, `t_X_transform_in_<ref>`: X's pose in the reference camera's optical frame). `rigs.spawn_camera_rig` puts a `Mast` (a frame of 30 mm T-slot aluminium extrusions, 0.80 m by default: four posts, rungs front and back, a camera bar on top) on the robot's deck and the chosen cameras on its top, each with its measured intrinsics and its measured pose relative to the others; `reference_mount` (where the reference camera sits on the mast) is the one thing a camera calibration does not hold, and its default is an estimate. Names map to models in `rigs.camera_for` (`left` / `right`: TDR054S read out at 1440 x 928; `12_*`: TRI032S at 1024 x 768); `models={name: factory}` for others. On the rig's own file every pixel of eight of its nine cameras inverts to 1e-10 px (one camera's model folds back in a corner: 0.2 % of its pixels), and the calibrated fields of view (73.8 and 61.3 degrees) are the datasheet model's within 0.4 degrees.
* **Another camera or lens** is a `SensorSpec` and a `LensSpec` (or a calibration) in a `CameraSpec`; nothing else knows the models.
* **Lens.** OpenCV's model with up to 12 coefficients: radial, rational, tangential, thin prism (`hw.optics`: `project`, `rays`, checked against `cv2.projectPoints` to 1e-9 px; the inverse is Newton's method, OpenCV's fixed-point iteration diverges at the edge of some rational calibrations). The server renders a pinhole wide enough for every ray of the sensor and `world.render` resamples it into the lens's image (`render_plan`, `remap`). The default lens model is fitted to the datasheet: effective focal length 6.14 mm and k1 = -0.104 reproduce its angle of view on 2/3" (74.7 x 58.1 degrees) and agree with its TV distortion (-2.85 %: k1 = -0.106).
* **Bodies on the server.** A spec with `visuals()` is a body: `POST /v1/bodies` registers its links (boxes, cylinders, mesh files, each with a material: plastic, metal, rubber, mapped to `pplastic` / `roughconductor` like the `.blend` converter's), and a view places it with `"bodies": [{"id", "model", "links": {link: 4x4}}]`. In the scene a link is a `shapegroup` and each body draws it through an `instance`; a move writes the instances' transforms, so only the scene's top-level acceleration structure is rebuilt and a frozen render replays. Measured (RTX 5090, 512 x 384, 16 spp): 15 links moved in 3.4 ms a frame on a 437k-triangle scene (16.6 ms for 60), frames as fast as with nothing moving, no recording after the first, and the moved scene's image equal to a scene loaded with the links there (difference 0.997 of the noise between two seeds, at 1024 spp). A scene with bodies is its own resident scene: the first view that brings a new set of body models loads it. A camera's image of 720 x 464 (a 792 x 514 pinhole, 16 spp) takes 0.26 s while driving, 0.17 s of it the server's render; each new image size records once (20 to 30 s).
* **Sensor model** (`hw.sensor`). `raw, frame = world.capture(cam)` renders the camera and exposes its sensor: the colour mosaic (and, on a polarization sensor, each pixel's polarizer, from the render's Stokes images turned into the sensor's own frame), the lens's fall-off, photoelectrons, shot noise, the well's capacity, read noise, gain, and the converter's bits. `raw.data` is what the camera delivers: `uint16` BayerRG12 for the TRI032S, `uint32` BayerRG24 for the TDR054S (one linear value from its four readouts), a 4 x 4 colour-polarization mosaic for the FLIR camera. The numbers are the makers' EMVA 1288 ones (TRI032S: 10 565 e- and 2.11 e-; TDR054S: 0.54 e- noise floor, 123.6 dB, 50.8 dB best SNR, reproduced by the model; how its four readouts share that is an assumption). Checked: a flat field's variance is the linear model's (581 against 581 counts^2 at 4000 e-), the HDR value is linear from 1 e- to 800 000 e- with the expected dip in SNR where the small photodiode takes over, a noise-free polarization mosaic gives back a smooth Stokes field to 0.002 in DoLP and 0.3 degrees in AoLP. The simulator's radiance has no physical unit, so one scale (`sensor.RESPONSIVITY`) is free.
* **The noise model** (`hw.sensor.expose`) is the linear camera model of the EMVA 1288 standard, applied per pixel of the mosaic to the denoised render:

  | step | formula | TRI032S (IMX265) |
  |---|---|---|
  | light on the pixel | `L` = the render's channel under the pixel's colour filter (and polarizer) × lens fall-off `cos^4` | RGGB |
  | mean electrons | `mu_e = R * L * t`, `R = RESPONSIVITY * sensitivity * (pixel / 3.45 um)^2 * (4 / N)^2` | 3.45 um, f/4 (`RESPONSIVITY` = 1e6 e-/s for radiance 1: the free scale) |
  | shot and dark-current noise | `n_e ~ Poisson(mu_e + I_dark * t)` | `I_dark` = 0 (not in LUCID's data) |
  | saturation | `min(n_e, full well)` | 10 565 e- |
  | read (temporal dark) noise | `+ N(0, sigma_r^2)` | 2.11 e- |
  | gain, ADC | `DN = black + n_e / full well * (2^b - 1 - black) * 10^(G / 20)`, rounded, clipped | 12 bit, 0 to 24 dB |

  The HDR sensor (TDR054S) reads one exposure through four such wells of different sensitivity and keeps the most sensitive one not near its top. The noise is drawn from a seeded generator (the view's seed); `pixels_per_sample` averages binned pixels (the noise of the mean). **Not modelled:** photo-response and dark-signal non-uniformity (PRNU, DSNU: fixed pattern), row and column noise, hot pixels, a rolling shutter (`SensorSpec.shutter` is recorded, not simulated), ADC non-linearity, temperature. **Order:** the path tracer's own noise is removed first (the OptiX denoiser on the linear HDR image: it is the renderer's sampling error, not light), then the sensor model draws the camera's noise on that mean, then the ISP. Leaving the render noise in would count a sampling error as photons, with the wrong statistics (it falls with spp, not with exposure, and has fireflies).
* **In a plain render request** (`/v1/render`): a view's `"camera": true` (or a model name, or `{"model", "exposure_s", "gain_db", "noise", "seed", "isp_exposure", "isp_gain", "motion"}`) returns `rgb` through this model and the ISP, and `exposure` = [seconds, dB]. The ISP's output gain is fixed (saturation is white), as a machine vision camera's is, so a room the auto exposure cannot follow (30 ms and 24 dB) is darker, not lifted again; `"isp_exposure": "auto"` stretches the 99th percentile to white as a phone does. `"motion": {"velocity", "angular_velocity"}` (scene frame, m/s and rad/s; `/v1/robot/cameras` gives each camera's from the robot's twist) renders the blur of the exposure: poses over the exposure time ending at `camera_to_world`, the time given, or the last frame's (`previous_exposure_s`), or 30 ms; the reply's `motion_blur` = [seconds, poses]. Measured on GYEONGGI14_02 (640 x 480, mean of 255): normal 120 (30 ms, 1.6 dB), dim 113 (15.8 dB), outage_night 33 (24 dB), decor_only 15.
* **Near-infrared cameras and two-sensor cameras.** A sensor's `band` ("rgb" or "nir") picks the render's lane: a NIR camera's view asks for `"bands": "nir"` and reads the NIR lane as grey light (`hw.sim.nir_as_stokes`). `lucid_tri032s_nir`: the mono IMX265 (LUCID's EMVA numbers) behind an 850 nm band-pass, its NIR response an assumption. Rig `rgb_nir_pair`: a TRI032S and that NIR camera 6 cm apart, two cameras. **JAI Fusion** (`jai_fs3200d`, `jai_fs1600d`, rig `jai_fusion_post`): a Bayer and a NIR Pregius sensor behind one dichroic prism and lens, `hw.cameras.PrismCameraSpec`: one render (`"bands": "both"`), two channels each with its own exposure time, gain, auto exposure, noise, fixed pattern and ISP, as the camera's SourceSelector sets them; the reading holds both raws and shows the two side by side. JAI publishes only the maximum SNR and the absolute sensitivity threshold per channel: saturation 8 810 / 7 980 e- and dark noise 2.17 e- are worked out from them (with an assumed 0.62 QE at 525 nm), and the NIR response at 810 nm, 0.486 of the colour channel's; not published: dark current, DSNU, PRNU, the two sensors' registration, the exposures' alignment. One render serves both: a moving camera's blur is the colour channel's exposure. **NIR cameras render at 256 spp at least** (`CameraSpec.nir_spp`, 0 gives the world's back; a call's own `spp` wins): the NIR lane's light comes by long indirect paths (on the PH64 wall none by direct light, almost none before the fourth bounce), and 64 spp through the denoiser leaves streaks that change with the seed and reads 14 % low; 256 spp is steady (seed correlation 0.95, 4 % low, 4 s a frame against 1 s), 1024 spp little better (`lowlight_spp/denoise_spp.py`). The RGB lane of the same render comes at 256 spp too.
* **A sensor's own light (`hw.emitter.Emitter`).** A camera or ToF module that carries active illumination says it once (`emitter`: `band` nir/rgb/both, `offset_m` right, up, forward from the server's flash, which sits on the axis 0.2 m behind the optical centre, `scale`): its views then carry the active variant, the flash's band and where it sits (`CameraSpec.emitter`, `ToFCamera.emitter`; a rig camera entry takes `emitter: {band, offset_m, scale}`, see rig `jai_fusion_night`: the lab robot's lamp, 15.5 cm left, 26.5 cm below and 1 cm behind the lens, `[-0.155, -0.265, 0.19]`, camera at 0.93 m). `beam: true` (a view's `"flash_beam": true`) gives the flash that lamp's light against the angle instead of an even one: half of its peak some 16 degrees to either side (`data/jai_lamp_beam.json`; held constant outside the angles measured). It needs the `bandscale` plugin of this repository (`ninja bandscale`; `/health` says `flash_beam`), an older one refuses the field; the raster preview leaves it out. On office photos the fit had not seen, the error inside flat surfaces is 0.145 stop with this place and beam, 0.21 with the default flash. Without one a view asks for nothing new. The flash's strength is the render server's (`flash_nir`/`flash_rgb`), the same for every emitter: a datasheet's optical power is not wired in, so how bright a night NIR picture is is the server's setting, not the module's. PH64, outage_night, JAI NIR: no emitter 5/255 (sensor noise), with a 4 cm offset emitter 101/255. The LiDAR's emitter still lives inside the renderer.
* **Rolling shutter (opt-in, `CameraSpec.readout_s`, `hw.rolling`).** A camera whose rows are read out one after the other (`readout_s` > 0, the first row to the last; 0, the default, is every row at once as before) sees a turning or moving scene skewed: each row was exposed from where the camera had got to. The render server draws one view with its depth at the frame's end pose; `rolling.apply` makes each band of rows by moving that view to the pose the camera had then (`hw.events.warp`, the poses from its last two frames: `SimWorld.poses_before`), a band a power of two up to 32, one per 1.5 px of skew. Cost: the depth and a warp a band, no extra render. Limits, stated: the bands are cut in the pinhole image before the lens bends them (a strong barrel lens curves them), a surface the move uncovered keeps the end pose's pixel, and the readout time of a sensor is not in this repository (the IMX490's is not published): give it. Checked on a turning camera (3 degrees a frame, readout one frame: the first rows are the previous pose's picture, the shift grows steadily down the rows, the last rows are the frame's own) and in PH64 at 45 deg/s.
* **Render cost of a hw camera (512 x 384, 512 spp, PH64, RTX 5090, denoised, RGB + NIR in one render).** Polarized render (what a plain camera asked for until now): 5.4 s. A camera that does not see polarization now asks for the unpolarized render (`mode "rgb"`): 1.3 s with the server's default far-surface shortcut, 2.1 s exact. `rr_depth 2` (unbiased, +6 % noise) 0.9 s; with the far-surface albedo shortcut for every bounce after the first (`far_albedo_m [0, 0.001]`) 0.3 s, which is 13 % off in the dark half and 23 % low in NIR. NIR cameras ask for `far_albedo` off: the shortcut (and the server's default band, 1-10 m) leaves out most of the NIR, which comes by long indirect paths (PH64 wall: NIR 0.80 of the exact with it, 0.98 without). Measured by `speed_512/bench.py` and `quality.py` (goldpass), error against a 4096 spp exact render, display-white clip.
* **Machine-vision cameras do not stretch their picture.** LUCID TRI032S (colour and NIR), FLIR BFS-U3-51S5PC and the JAI Fusion show what their auto exposure set, through the sRGB curve: a dark room stays dark, with the sensor's noise (PH64 outage night, 30 ms +24 dB: means 7 to 25 of 255; before, each frame's 99th percentile was stretched to white and the noise came out bright). A polarization camera's picture is S0 halved (S0 adds two crossed polarizers' light). Day pictures of the three: 123 to 127. The server's `"camera"` views already held the output gain fixed and are as before (`"isp_exposure": "auto"` still stretches). The OAK-D's picture is its own, as before.
* **Auto exposure is on by default.** Each camera actor carries its exposure (`cam.state.exposure`, an `ExposureControl`): every captured frame is metered (the image's mean against a target of 0.27 of the range, LUCID's default) and the next frame's setting moves half of the way there in stops, the time first up to its limit (30 ms), then gain (up to 24 dB): a camera driven from a bright room into a dark one takes a few frames to follow, as the real one does; the first frame starts settled. `cam.state.exposure.auto = False` with `exposure_s` and `gain_db` holds a fixed exposure; `world.capture(cam, exposure_s=...)` takes one frame at another without touching the camera's setting.
* **ISP** (`hw.isp`). `isp.process(raw)` is the 8-bit image: black level, lens shading, demosaic (Malvar-He-Cutler or bilinear), white balance (gains or gray world), colour matrix, exposure, tone curve (sRGB, or Reinhard's operator for the 24-bit sensor), with saturated areas kept neutral. `isp.polarization(raw)` gives a polarization sensor's `s0`, `s1`, `s2`, `dolp`, `aolp_deg` at half size. The same code takes a real camera's raw: the rig's recorded BayerRG12 and BayerRG24 frames go through it unchanged.
* **A polarization sensor is not the render's Stokes image.** On a rendered scene the FLIR camera's DoLP differs from the render's by 0.015 where the light is even and by 0.21 at edges (the four angles of a block look at four different places: the instantaneous field of view error of every such sensor), almost none of it from sensor noise. Rendered at a quarter of the sensor's resolution the blocks are four times larger than the real ones, so the effect is overstated at the default `render_scale`.
* **A robot is a configuration file** (`hw.config`). Two kinds of file. A **robot** (`<name>/robot.yaml`) is a base and what belongs to it; a **rig** (`rigs/<name>.yaml`) is equipment, a structure with its cameras, that goes on any robot's `deck`: `config.spawn(world, "turtlebot4", rig="hdr_12bit_frame", at=pose)` gives `robot.base`, `.parts`, `.sensors`, `.lights`. Shipped: `ranger_mini` and `turtlebot4`; rigs `hdr_12bit_mast` (the 80 cm mast), `hdr_12bit_frame` (a low frame of 20 mm extrusions), `polar_frame`. A file under `packs/hardware/` or `$OPTICALNAV_ROBOTS` registers itself. A frame is written bar by bar (`type: frame`: `bars: [{from, to}]`, `plates`, named `points` to mount on), a camera by its model with its `lens`, image `sensor`, `isp` and `exposure`. `extends: turtlebot4` starts from another robot's file (its values changed, parts changed, added or `remove`d), `edits` changes a rig's parts where it is used. Every unknown key, at any level, is an error that names the nearest known one; a file that does not load is listed with what is wrong in it. Masses add up to the base's payload, and a load over the maker's limit is said (80 cm mast on a TurtleBot 4: 12 kg of 9). Built from the files, the Ranger's rig stands exactly where the hand-written `spawn_camera_rig` put it. New kinds are one function each: `register_base`, `register_part`, `register_sensor`, `register_camera`.

![The same spot, four combinations: TurtleBot 4 with the low frame and with the polarization camera's post, Ranger Mini with the low frame and with the 80 cm mast](docs/media/robots_and_rigs.jpg)

* **Drives** (`hw.drive`). A base is a `Drive`: where it touches the floor, its outline, how a command moves it, what an obstacle does to it, what a driver's keys mean, what its wheels report. `WheeledDrive` (kinematics, or a planar rigid body on its tyres) serves any number of wheels and casters; `FourWheelSteering` (the Ranger) and `DifferentialDrive` say only where their wheels are and how a motion becomes wheel speeds. The world asks a drive, and knows no wheel count. Load shares are statics about the mass centre; casters carry load without friction. Checked: an arc against its closed form, wheels-locked braking with a caster carrying a quarter of the weight, a round base stopped by a wall and still turning, the Ranger's earlier closed forms unchanged. A strong drive on a light wheel (the TurtleBot's: 25 times past the explicit step's limit) is integrated implicitly.
* **A real drive's imperfection** (`hw.drive.Imperfection`, opt-in; 2026-12-15). Measured on the real Ranger Mini 2.0 by the VLN team, 2026-12-14/15 (dual Ackermann, steering command 0, flat indoor floor, battery ~50 %, wheel odometers, a camera check on 8 forward steps): with the steering encoders at 0.0 the right wheels travel more than the left, 1.0525 times on average over 58 uncorrected 250 mm steps (deviation 0.0325 a step, 1.051 forward, 1.056 backward, the same at 0.025 to 0.1 m/s; `tests/data/ranger_mini_steps_2026_12.csv`), so the heading turns about +1.9 degrees a step forward and -2.1 backward; a step travels 252.8 mm (deviation 2.9 mm); a 15 degree spin turns 15.8 by the camera while the robot's reported angular velocity integrates to 14.7. Where the drive turns a command into wheel speeds the left wheels get g 2/(1+r) and the right ones g 2r/(1+r) (the mean travel g times the command's), the steering stays as commanded, and the body turns by (right - left travel) / track, as a differential drive (fed the uneven speeds, the rolling model would turn 0.68 degrees a step by its least squares and 0.42 on its tyres, against the 1.92 measured); a turn in place gets the turn gain 15.8/15, the reported angular velocity 14.7/15.8 of the true one. `asymmetry: constant` draws r per step (`ranger_mini_2026_12`); `floor_field` makes it a smooth random field over the floor, seeded by the scene, plus 0.02 a step (`ranger_mini_2026_12_floor`: on one 1.25 m strip, 11 blocks forward and back, the ratio followed the place on the floor, 1.01 to 1.09; field deviation 0.033 and correlation length 0.31 m fitted by maximum likelihood to those ten position means: a hypothesis from one strip). A step is from rest to rest; a new draw every start and every 0.25 m. Simulated, 240 steps in blocks of 5 forward and 5 back: ratio 1.051 (deviation 0.033), heading +1.90 / -2.04 degrees a step (the robot's track, 0.364 m; their yaws imply 0.367 to 0.371), 253.0 mm (2.96); r = 1.05 exactly gives 1.92 degrees per 250 mm, kinematic or with tyres. Not modelled: wheel slip against the odometer beyond the tyre model's, other floors, the battery's level, the steps' slow variation within a block other than by place. On: `base: {params: {imperfection: ranger_mini_2026_12}}` in a robot file (or `{preset: ranger_mini_2026_12, ratio_sd: 0}` to change numbers; `robots.RangerMini2(imperfection=...)` in code). **Wheel encoders** (`hw.sensing.WheelEncoders`, part type `wheel_encoders`) read it as the real robot's logs have it: per wheel the travel from its true rotation, the steering encoders, rpm, the reported angular velocity and its integral, and per step the right/left ratio and the odometric yaw; the viewer's robot state carries the same (`wheels_travel_m`, `reported_yaw_deg`, `last_step`).
* **Sensors** (`hw.sensing`). Every sensor answers `request` (what to render) and `read` (a `Reading`: data, a picture, a line about it); `world.sense(actor)` is a measurement of any of them, and the viewer and recordings know no kinds. Cameras are sensors that need light; `DepthCamera` (stereo noise growing with the distance squared) and `Lidar` (any number of elevations, four 90 degree depth views a turn) measure geometry: the server's `renderer: "depth"` traces one ray a pixel and records nothing (0.05 s and 0.1 s a measurement on CS02). `rate_hz` limits how often one is taken. Checked against an analytic room: LiDAR ranges within 4 cm at 1024 px a quadrant (the pixel grid), depth noise as its formula. Not modelled: a LiDAR's motion during a turn, returns through glass (a pane is a surface), reflectance.
* **IMU** (`hw.sensing.Imu`, part type `imu`; 2026-12-15). The specific force (acceleration less gravity, 9.80665 m/s^2 along the world's -z) and the angular rate of the link it is on, in its own frame, one sample at `rate_hz` a reading: a level IMU at rest reads (0, 0, +9.81). The motion is the link's world pose over world time (the second difference of its last three positions, the turn between the last two), so the drive's tilt on rough ground, slip and turns are in it; it renders nothing. Noise as IEEE 952 and Kalibr write it: white noise density (a sample's deviation is density x sqrt(rate)), a bias random walk over world time, a turn-on bias drawn once per sensor, range and converter step; the biases are the actor's state and drift across readings. `model: bmi270` (default), `sensing.BoschBMI270()`: the OAK-D Pro's IMU (Luxonis' [spec sheet](https://cdn.shopify.com/s/files/1/0630/8950/8583/files/OAK-D-PRO_Spec_Sheet.pdf) names a BNO085, its [product page](https://docs.luxonis.com/hardware/products/OAK-D%20Pro) a BNO086, and the sheet says most cameras made from Q2 2021 to Q2 2023 carry a BMI270 instead; the BNO08x datasheets publish no raw noise). From the [BMI270 datasheet](https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmi270-ds000.pdf) (rev 1.6): 0.16 mg/sqrt(Hz), 0.007 dps/sqrt(Hz) (performance mode), offsets +-20 mg and +-0.5 dps (taken as one standard deviation), 16 bits. Assumptions: performance mode, +-8 g and +-2000 dps (the datasheet's noise conditions; DepthAI's settings are not published), 100 Hz (DepthAI offers 25 to 250), the bias random walks (Bosch publishes none: a stand-in, [VINS-Mono](https://github.com/HKUST-Aerial-Robotics/VINS-Mono/blob/master/config/euroc/euroc_config.yaml)'s 4e-5 m/s^3/sqrt(Hz) and 2e-6 rad/s^2/sqrt(Hz) for EuRoC's ADIS16448). Checked: gravity at rest and turned by a tilted mount, a turn's rate and its centripetal force (w^2 r within 1 %), the noise's deviation and the walk's growth as their densities say. The robot moves at the world's tick (20 Hz in the viewer): shaking faster than 10 Hz is not in the poses, so not in the readings. A drive recorded and played again (`robot_record`, `robot_dataset`) holds the world's time: the IMU reads gravity and no turn there, the event camera nothing, and a dataset keeps their pictures, not their samples or events. Not modelled: scale factors, misalignment, the gyroscope's g-sensitivity, temperature, the filter's delay.
* **Event camera** (`hw.events`, `hw.sensing.EventCamera`, part type `event`; 2026-12-15). `events.emulate` is the pixels alone, v2e and ESIM's model as a pure function of images of linear intensity, their times and the pixels' state: per pixel, log(I + eps) goes linearly in time between images; every crossing of the threshold over (ON) or under (OFF) the reference is an event at its interpolated time, and the reference moves one threshold (several events an interval); thresholds differ pixel by pixel (a fixed pattern, drawn once per sensor), a dead time after each event (the change in it is lost), the reference leaks (ON events under constant light), shot noise (v2e's rule, a quarter of the dark rate at white, or a power law through two published rates), a latency on every timestamp. Its output is a time-sorted structured array (`t` float64 s, `x`, `y` uint16, `p` int8 +-1). The sensor sees K images between its last pose and this one (turn by slerp, position straight; K the apparent motion in pixels over 1.5, rounded up to a power of two, up to 8) and runs the pixels over them; readings more than 2 s apart start the reference again; its picture is the interval's events on white, ON red, OFF blue. How the K images are made, `subframes` (2026-12-15): `"reproject"` (default) renders one view a reading, at the pose now, with its depth (64 spp, denoised), and moves it and the last reading's image pixel by pixel to the poses along the way (`events.warp`: forward splatting to the nearest pixel, a z-buffer, no resampling; the last reading's image where this one's did not see, the nearest pixel for cracks), so a render's noise stays on the surfaces it was drawn on; the last reading's image is carried into this one's by half where both see the same surface (inverse depth within 5 %) and differ by less than 0.5 in log, since each render is a new draw of the noise and the step between draws would be events. Costs: a change of light under that is followed over a few readings, and within an interval reflections and the robot's bodies move with the surfaces (bodies are drawn where they are at its end). `"render"` renders the K views (16 spp, one request of one size, samples and seed), as before: each is a new draw of the noise where the image moved. Measured on the render server (PH64, the EVK4 at 320 x 180; GYEONGGI14_02, where the problem was seen, was not re-run): a still camera at one seed makes only the noise model's events either way (the server renders a pose the same for a seed); a still camera whose noise is drawn anew 8 times a reading, as a turning camera's is, makes 44 Hz a pixel rendered at 16 spp (21 at 64, 8 at 256) and 1.1 reprojected at 64 spp (0.6 without the 0.5 log limit); a turn of 3 degrees a 0.05 s reading made 2.2 and 7.0 events a pixel a reading rendered and 1.9 and 6.0 reprojected on two views, 77 % and 93-94 % of them within 2 px of a depth or luminance edge (the end frame's at 256 spp, warped along the interval) either way. Most of a turn's events are the scene's own: rendered at 16, 64 and 256 spp a turn made 12.0, 12.0 and 12.3 events a pixel a reading, and walls whose light falls off across them make events over their whole area at 256 spp too: where no edge is within 2 px, the 256-spp frames' own change over a reading predicts 8-10 events a pixel a second, and 7-13 were measured either way. A reprojected reading took 0.45 s (median) against 0.85 for 8 views of 16 spp.  `model: evk4` (default), `sensing.PropheseeEVK4()`: Sony IMX636, 1280 x 720, its 8 mm lens (H-FOV 41.4 degrees), threshold 0.25 in natural log ("25%(ln)": read as ln 1.25 it would be 0.223), 220 us latency, > 86 dB with imaging guaranteed from 5 lux (low light cutoff 0.08 lux), from the [EVK4 manual](https://prophesee.ai/wp-content/uploads/2023/01/EVK4-HD-Prophesee-Evaluation-Kit-Camera-Manual-1.1.pdf); a background event rate of 0.1 Hz at 1 klux and 10 Hz at 5 lux from [Sony's EVS page](https://www.sony-semicon.com/en/products/is/industry/evs.html). The render has no lux: a white of 1.0 in its units is taken as 1 klux (Sony's condition for the 0.1 Hz), so eps (the darkest light resolved) is 5 lux, 5e-3 (until 2026-12-15 the 86 dB were counted down from white: 5e-5), and the shot noise is a power law through Sony's two points (10 Hz at eps and under it, 0.1 Hz at white). A still EVK4 in PH64 (median pixel 0.07 of white) then makes 1.1-1.4 events a pixel a second (shot noise and leak; 0.2 with v2e's rule; with the leak, 0.2 Hz at white is twice Sony's figure). Not published, so assumptions: threshold mismatch 0.15 of the threshold and leak 0.1 Hz ([v2e](https://github.com/SensorsINI/v2e/blob/master/v2ecore/emulator.py)'s defaults), dead time 0.5 ms; `pixel: {...}` in a file changes them. Checked on synthetic images: a step of e^(nC) is n events a pixel spread over the interval, a moving edge's events at the times it passes, the dead time, nothing from a still scene, the noise rates, one seed one result; a room of two planes warped by a known turn and move is the image seen there (within half a pixel's change, the nearer plane in front, what it uncovered a hole), a noisy image warped by no motion is itself and makes no events. Not modelled: the photoreceptor's bandwidth in low light, the readout's limit on the event rate, flicker, the lens's distortion. The rig `event_imu_post` puts an EVK4 and a BMI270 on a 20 cm post (their places are estimates).
* **ToF camera** (`hw.tof`, part type `tof`; 2026-12-15). An indirect (continuous-wave) time-of-flight camera, direct light only: the render server's `lidar` picture at `subpixels` x `subpixels` rays a pixel (range along the path, near-infrared return) and, with `ambient`, a near-infrared path render; per modulation frequency K correlation taps with shot and read noise, the full well and an ADC; a pixel's rays add as phasors (flying pixels at edges), phases wrap past c / 2f and several frequencies are unwrapped together. `model: Helios2` (default; LUCID Helios2, Sony IMX556, 640 x 480, its distance modes' frequencies from LUCID's documentation, `mode: 8.3m` = 90 + 72 MHz) or `ADTF3175` (its frequencies are not published: 200 + 150 MHz assumed). Noise settings are VisionSIM's paper's (full well 50 ke-, read noise 10 e-, 12 bits); `signal_e_1m` and `ambient_e` are estimates. Calibration plan: a real Helios2 against the same scene (a white and a grey board at 0.5-6 m, lamps off and on) fits `signal_e_1m` from amplitude against distance, the noise from the per-pixel spread over 100 frames, and `ambient_e` from the amplitude offset under the lamps. Not modelled: multipath (later, from the integrator's phasor output), lens scatter, the illuminator's falloff, motion within the exposure.
* **TurtleBot 4.** Standard model on a Create 3: 342 x 339 mm, 72 mm wheels, track 233 mm, 3.945 kg, 0.31 m/s (safe mode), 1.90 rad/s, 9 kg payload, RPLIDAR A1M8, OAK-D Pro (depth and colour). From the [user manual](https://turtlebot.github.io/turtlebot4-user-manual/overview/features.html), [create3.urdf.xacro](https://github.com/iRobotEducation/create3_sim), [turtlebot4.urdf.xacro](https://github.com/turtlebot/turtlebot4) and Luxonis' [OAK-D Pro](https://docs.luxonis.com/hardware/products/OAK-D%20Pro) page. Estimates: motor torque, wheel inertia, acceleration, the colour sensor's electrical numbers, the depth noise. Its body is drawn as simple shapes (the maker's meshes are Collada); tipping is not modelled.
* **Ground maps are the robot's height.** An obstacle is what is lower than the robot with its rig (`config.height`), so a TurtleBot passes under a table that stops the Ranger with its mast; maps are kept per 10 cm of height.
* **URDF** (`hw.urdf`). `urdf.load(path)` reads links (boxes, cylinders, meshes with their scale and colour) and the joint tree; `.ply` and `.obj` meshes are drawn as they are, `.stl` is converted once, `.dae` needs pycollada (not installed here: the makers' Ranger and TurtleBot URDFs, whose meshes are Collada, were not run). A `four_wheel_steering` base with `urdf:` and `joints: {steering: [...], wheels: [...]}`, or a `differential` one with `joints: {wheels: [left, right]}`, measures its geometry on the joints and draws each URDF link with the base link it moves with; `geometry.wheel_radius` is the one number a URDF's visuals do not give. Checked on a synthetic URDF with an STL mesh.
* **Lights on a robot** (`hw.lights.AreaLight`, part type `light`). A lamp is a rectangle that emits along its x, on any link; it lights the scene from wherever the robot stands. In the render server it is a shape of its own moved with its link each frame (an instance cannot emit), written like the camera's flash: no reload, no re-recording. The Ranger's two front lamps are where the maker's model has their lenses (123 x 45 mm at y = +-0.123 m, z = 0.280 m); their radiance (150, the scene's units) is an estimate: measured on CS02, the floor before the robot gets 0.0035 per 30 of radiance (linear), against 0.29 to 0.47 from the room's own lights. Colour and brightness are fixed by the file at spawn (the real lamps are set over CAN): changing them is another model, so another resident scene.

![The Ranger Mini's front lamps lighting the floor before it (radiance 300 for the picture; 512 spp, denoised)](docs/media/hardware_headlights.jpg)

* **Cameras and hardware trees** (2026-11-26). The **카메라** tab lists every camera at one level: the editor camera (fixed, its switch its render on or off) and the robot's cameras and sensors once a robot stands in the scene; the one picked shows its place as a tree (the editor's rig with its camera and flash; a robot camera's path from the robot through its mount and structure) and its own render settings: accumulate when still, pass and target spp, resolution (a robot camera's share of its sensor). The Render card keeps what is the renderer's: caustics, split, polarization, path and RR depth. **Polarization** is off by default (every camera unpolarized RGB+NIR); on, either each camera as its model says (a polarization camera polarized, others not) or all polarized. The **로봇** tab starts empty ("로봇이 없습니다"): **로봇 추가하기** lists the registered robots with pictures (hw/preview.py, drawn from their parts without the render server; a rig chosen above them), and the robot spawned shows its parts as a tree (hw/tree.py: base, wheels, mounts, structures, cameras); `POST /api/robot/sensor_settings` sets a robot camera's render settings.
* **The robot in the viewer** (`opticalnav_sim/robot_view.py`; one viewer, no separate page). The viewer's own camera is the **editor camera**: the **로봇** tab's **로봇 스폰** puts the chosen robot on the floor where that camera looks, and the editor's view shows it (its links are bodies of the editor's view; its sensors render with the editor's lighting and variant). Beside the editor's pane are **sub viewers**, any number of them (**＋ 서브 뷰어**), each showing another channel of the editor's view (DoLP, AoLP, depth, ...) or one of the robot's sensors; a sensor is dragged from the robot tab's list onto a viewer, or switched on there. Sub viewers sit beside or under the editor (**배치**), the boundary drags, and the layout is remembered in the browser. `T` hands `W` `A` `S` `D` `Q` `E` `Space` to the robot (drive, steer or spin, sideways, stop; a command lasts 0.5 s, as the chassis's own timeout); the editor camera can ride with the robot (**카메라가 따라가기**: behind and above at first, from wherever it is flown to afterwards). The map shows the ground map around the robot (friction, obstacles), its trail and its odometry's; the tab chooses the robot and the rig on it (a robot that stands in the scene is exchanged where it stands; **편집** opens the rig's file, checks it and keeps it under a name of yours; `GET /api/robot/configs`, `POST /api/robot/config {"config", "rig"}`, `GET|POST /api/robot/rig`), lists the parts as the files name them and, per wheel, steering angle, speed, the friction of the surface under it and slip. The robot runs in real time (20 Hz) on its own thread. **Only what is shown is rendered**: a page's socket subscription names the sensors its sub viewers show, and the server renders those and no others (closing the viewer, or the page, stops its render; checked: two viewers open, both render; one closed, one renders; the page closed, none). A script switches a sensor on whoever watches with `POST /api/robot/sensors`. The editor's own view can be switched off too (**에디터 뷰 렌더** in the Render card, or the eye button of its pane; `configure {"editor_render": false}`): its last picture stays, moves only change the camera, and the GPU is the sensors'; switched on again it renders the view as it stands. Once a page has connected, a robot moving with no page left no longer re-renders the editor's view either. A shown sensor gets 16 spp denoised while the robot moves (0.4 s for the 720 x 464 HDR image), 256 spp after 0.6 s at rest. A camera's sensor model and ISP run in two worker processes (`hw.offload`; `OPTICALNAV_ROBOT_READ_PROCESSES=0` keeps them in the viewer's process): beside the viewer's other threads they waited for its GIL, an HDR reading of 80 ms taking 130-145 ms (offline, beside three busy threads: 127 ms in the viewer's process, 95 ms with the workers; the same raw and picture either way). Spawning takes under a minute on CS02 (the ground map around the spot: built once and kept; the scene with the robot in it; one recording per image size). The former **카메라 리그** tab is **에디터 카메라**: the editor camera's flash, its mount and its motion.

![The viewer: the editor's view with the robot in it, two sub viewers showing the robot's HDR and 12-bit cameras, the robot tab with its parts and sensors](docs/media/viewer_robot.jpg)

![The viewer with a TurtleBot 4: HDR camera, OAK-D Pro depth and RPLIDAR as sub viewers, the robot and rig choice on the right](docs/media/viewer_turtlebot4.jpg)

* **Recording a drive** (`opticalnav_sim/robot_record.py`; the robot tab's **● 녹화 시작**, or `POST /api/robot/record`). A live drive is shown as fast as it comes (16 samples, grainy); a recording of it is not. While a recording logs, every tick of the robot keeps its state (pose, wheel angles, speeds, slip, odometry) and the editor camera's pose; stopping it holds the robot's real time and renders the drive again frame by frame: the editor's view through the viewer's own session (its lighting and tone, accumulated to `spp` samples with fireflies held back, then denoised) and each open sensor viewer through its sensor model and ISP (eight passes, fireflies held back, then denoised: `robot_view.clean_render`), laid out with the ground map, the trail and the wheels' numbers, and encoded as an H.264 MP4 (`~/.cache/opticalnav_sim/recordings`, **영상 받기** on the page). The denoiser alone does not do: at 128 samples every frame kept white specks (fireflies), at 1024 with the hold-back they are gone. A frame whose render fails because the render server died is rendered again when the server is back (its supervisor restarts it): the first full recording here was lost at frame 350 of 378 to a CUDA 700 crash, before that retry existed. The drive at the top of this page: 18.9 s at 20 frames a second, 378 frames in 1464 s (3.9 s a frame, unpolarized: the editor's view at 800 x 600 with 1024 samples, two sensors with 512 each), 29 MB at 1920 x 1080. **카메라가 로봇 바라보기** (`follow` mode `track`) keeps the editor camera where it stands and turns it to the robot: a tripod, for rooms where a camera riding behind the robot would pass through walls.


* **Pushed objects** (`hw.physics`, MuJoCo 3.9; 2026-11-27). With a robot spawned, the scene's movable objects (`physics.json`: the robot-reachable ones and what lies on them) are free bodies: their convex hulls (an object whose parts fill less than 60% of its hull collides as up to 16 convex pieces of them), masses and friction, on the floor and against the fixed parts within a metre of them (convex pieces, boxes where a piece fills its box). The robot is a pusher that follows the drive model's pose; its push is capped at 400 N, about the Ranger's grip, and when what it pushes will not give way (a cart against a wall) it stops as against a wall instead of driving through. Objects sleep until touched: at rest nothing moves (0.000 mm in 5 s). A step costs 0.3 to 1.1 ms a tick. The ground map leaves the movable objects out (counted as obstacles, they stopped the robot short of them). The render server draws a pushed object through an instance (its meshes in a shapegroup, loaded with the robot): a push writes its transform, 0.9 ms a frame for one object, 4 ms for all 14 of CS02 at once (rewriting their vertices instead took 2.1 and 23 ms, `OPTICALNAV_OBJECT_INSTANCES=0`), with no re-recording; the instances cost about 1.8 ms more replay a frame. The robot state reports `pushed` (each object's distance and turn, what the robot touches), and recordings keep the objects' poses frame by frame. `tools/push_check.py` checks a scene offline (settling, pushes).
* **Robot cameras run side by side** (2026-11-27). Each robot camera is measured on a worker of its own: its render on the server beside the other cameras', then its sensor model and ISP. That reading (noise, readouts, demosaic, colour) runs in one of two worker processes (`hw.offload`, `OPTICALNAV_ROBOT_READ_PROCESSES=0` to keep it in the viewer), off the viewer's GIL; the lens remap keeps its sampling table, the Malvar filters run through SciPy. A clean render at rest gives way as soon as the robot moves. Per camera, the camera tab switches the **denoiser** (from 64 spp: below it, it makes blotches) and the **sensor·ISP** (off: the render through the lens with an auto exposure tone, a few ms instead of 30 to 100). Measured on CS02 with the HDR and 12-bit cameras while the robot turns: 0.9 and 1.0 frames a second each before, 4.4 and 7.3 after with the editor rendering too; the HDR reading is 80 to 100 ms, its limit now.
* **Ouster LiDAR with its noise** (`hw/ouster.py`, part type `ouster`: OS0-128, OS1-64, OS1-128, OS2-128; 2026-11-27). The render server traces each beam (renderer `lidar`, `Resident.lidar_image`, frozen like the renders: 0.27 s a 128 x 1024 scan with a robot's bodies in the scene, against a minute traced): the path length through glass (0.92 a surface) and off mirrors (phantom points behind them; a conductor smoother than GGX alpha 0.05 counts as one), skipping the room softboxes the camera sees through, and the surface's monostatic near-infrared reflectance (pi times its BSDF with the light going back the way it came, the cosine in it; the back of a one-sided BSDF read as its front; a lamp's glowing part 0.5). The sensor model then works from Ouster's datasheets: a beam is seven rays across its divergence (OS1 0.18 degrees FWHM), rays within 0.3 m make one return at their signal-weighted range (mixed points at edges), farther apart two (dual returns, the second kept at 30 % of the first or more); detection from the Rev 7 ranges at >90 % for 10 % and 80 % targets (OS1: 90 and 170 m, so R90 = 90 m x (rho / 0.1)^0.31) falling to 50 % as the Rev 6 datasheets' 50 % ranges say; range noise the Rev 6 precision for a 10 % target (OS1: 0.7 cm under 1 m, 1 cm to 20 m, 2 cm to 50 m, 5 cm beyond) times sqrt(0.1 / rho) within the Rev 7 span (0.5 to 3 cm), a constant offset per beam (0.8 cm, for the +-2.5 cm accuracy), 1 mm steps; glass or a mirror near normal incidence returns the beam itself; SIGNAL is Poisson, REFLECTIVITY Ouster's 8-bit code (1-100 Lambertian percent, log2 above to 255 at 864 times white), each beam at its own azimuth offset (the real sensors' staggering, destaggered in the picture). What it is not: no sunlight (NEAR_IR is 0), blooming, crosstalk, rain, temperature; the estimates (pulse length, the second-return share, the specular cone) are marked in the code. Measured at 1.25 m in six scenes (OS1-64): returns 86 to 99 % (the ideal sensor's 84 to 98 %), second returns 0.3 to 3 % (real OS0 data has 0.3 %: ours are on the high side in scenes full of glass), mirror phantoms up to 13 % in a `glassmirror` variant, walls noisy by about +-1 cm. The viewer's sensor pane shows the scan as Ouster Studio would: the points in 3D over the range and reflectivity images. The rig `hdr_12bit_mast_ouster` puts an OS1-128 on the mast (where it stands is an assumption).

![An Ouster OS1-64 at 1.25 m in a cafe with mirror and glass panels (its glassmirror variant): the sensor's range and reflectivity images; a slice at its height; the cloud without and with the noise model (grey: reflectivity; red: phantoms behind mirrors, cyan: the glass or mirror itself, violet: second returns, yellow: mixed points); a wall up close, ideal against noisy](docs/media/ouster_cafe_glassmirror.jpg)

* **Arms** (`hw/arm.py`, part type `arm`: an AgileX PiPER or a Franka Emika Panda; 2026-11-27). MuJoCo Menagerie's models (MIT and Apache-2.0), read where the `robot_descriptions` package keeps them (`$OPTICALNAV_MENAGERIE`; nothing is copied here). MuJoCo compiles the model: its bodies are the links, its visual meshes are drawn (merged per link and colour: the PiPER's 140 into 20), its forward kinematics and Jacobian drive an inverse kinematics (damped least squares; a walk from the present pose when the target is turned far from it, then restarts; a 7-joint arm's elbow held near a rest pose in the Jacobian's null space). The joints go to their targets at a joint speed, the gripper likewise; no dynamics, no collisions. The rigs `mast_ouster_piper` and `mast_ouster_panda` put one on the Ranger's deck in front of the mast, with the cameras and an OS1-128 (assumed placement); each arm has a folded pose for driving that keeps clear of the mast. `hw.physics.PushWorld.hold` holds a movable object where a gripper takes it (it collides with nothing then) and `release` lets it fall.
* **Picking a binder** (`tools/arm_pick_demo.py --arm piper|panda`; renders an MP4). The robot drives up to CS02's north rack, the arm reaches in front of the binder at the end of the bottom shelf's row (2 cm thick, its top 2 cm over its neighbours', 4 cm under the next shelf), goes straight in, the gripper closes on it, lifts it 1.5 cm, the robot backs off 0.45 m so the binder slides out, and the arm raises it. Below, polarized: S0, DoLP (black to red over 0 to 0.2) and AoLP (hue, brightness by DoLP), each 640 x 360 at 1024 samples without the denoiser (16 passes of 64 averaged with fireflies held back), and the OS1-128's 3D view, at 12 frames a second (about 11 s a frame). The Panda reaches that low and horizontal only with its wrist turned over (joint 5 near its limit): its shoulder is built for grasps from above. Not simulated: the arm's forces, collisions (a finger can touch the neighbouring binder), slip.

[![AgileX PiPER on the Ranger picks a binder off CS02's rack, polarized: S0, DoLP, AoLP and the Ouster OS1-128's 3D view](docs/media/arm_pick_piper_polar.gif)](docs/media/arm_pick_piper_polar.mp4)

[![Franka Emika Panda on the Ranger picks the same binder, polarized](docs/media/arm_pick_panda_polar.gif)](docs/media/arm_pick_panda_polar.mp4)

* **Rough ground: a body on springs** (`hw/suspension.py`; a wheeled base's `suspension_hz`, `suspension_zeta`: 0 Hz, the default, keeps the body on the plane through its contacts, as before; 2026-11-27). Each wheel's ground is where its rim meets it (a circle of its radius resting on the height profile: a step is climbed along an arc, a pothole narrower than the wheel bridged), and the body is a rigid mass on a spring and damper at each wheel (heave, pitch, roll; a wheel that would have to pull leaves the ground), integrated in 1 ms substeps. `tools/rough_drive_test.py` drives the Ranger Mini (3 Hz, damping ratio 0.15: estimates, lightly damped; the mast rig on it) over a course laid on blend_REF_PH45's parking lot (drawn as bodies, its heights added to the scene's ground map at 1 cm): a 6 m dirt strip (a 4 cm mound with ruts, potholes, lumps and stones), a rubber speed bump (6 cm x 40 cm) and a door threshold (2.5 cm, steep ramps). All of it is driven through, shaking: at 1.0 m/s the dirt strip pitches the body -6 to +10 degrees and rolls it +-7 degrees (6 m/s^2 up and down, the mast's HDR camera turning at up to 70 degrees/s), the speed bump -11 to +8 degrees and 6 m/s^2, the threshold +-5 degrees with two wheels off the ground for a moment; at 1.5 m/s the bump throws the body -12 to +15 degrees, 1.2 g, the camera at 167 degrees/s, and it rocks on for 1.5 m. Not there: tyre deflection, each wheel's own suspension geometry, the mast's flex, motion blur.

[![The Ranger Mini at 1.0 m/s over PH45's test course: the dirt strip, the speed bump, the threshold; beside it the mast's HDR camera and the body's pitch and roll](docs/media/rough_drive_ph45.gif)](docs/media/rough_drive_ph45.mp4)

![Pitch, roll, vertical acceleration and the HDR camera's angular rate over the course at 0.5, 1.0 and 1.5 m/s](docs/media/rough_drive_ph45_plots.png)

* **Not there yet** (the plan's later milestones): changing a lamp's colour or brightness while it runs; drive models other than four-wheel steering and differential (a URDF base that is neither stands still); commanding an arm from the viewer (the pick is a script) and its collisions; several robots in the viewer; a robot that tips over; Collada meshes without pycollada; fitting the sensor model to the rig's recordings (absolute sensitivity, colour response, the real cameras' tone mapping); rolling shutter and motion blur; bodies in the raster preview and in Cycles; a ROS 2 bridge. A camera sees through its own housing only because the housing is drawn behind its optical centre: a part of the robot in front of the lens is in the image, as on the real robot.

## Sharing a server

The server listens on `127.0.0.1` by default. To serve other machines, give it a token. It then refuses any request without `Authorization: Bearer <token>`, and it will not bind beyond localhost without one. Clients read the token from `OPTICALNAV_SIM_TOKEN`.

```bash
OPTICALNAV_SIM_TOKEN=<secret> python -m opticalnav_sim.server --pack ... --host 0.0.0.0
export OPTICALNAV_SIM_TOKEN=<secret> OPTICALNAV_SIM_URL=http://<server-host>:18770   # on the client
```

The protocol is plain HTTP and the token travels unencrypted. Across untrusted networks, prefer an SSH tunnel (`ssh -L 18770:127.0.0.1:18770 <gpu-host>`) or a VPN.

## Server HTTP API

| Endpoint | Returns |
|---|---|
| `GET /v1/info` | renderer, freeze, variants per scan, resident scenes |
| `GET /v1/scans` | scan ids |
| `GET /v1/scans/<scan>/meta` | camera rig, Stokes basis, variants, graph and episode counts |
| `GET /v1/scans/<scan>/connectivity` | connectivity JSON |
| `POST /v1/bodies` | Takes `{"name", "links": {link: [{shape, size, origin 4x4, material}]}}`; registers a body model that views place with `"bodies"` (see Hardware in the scene) |
| `POST /v1/gpu/free` | Takes `{"backend": "cycles" \| "mitsuba" \| "all"}`; frees that renderer's GPU memory, returns what was freed and the GPU's memory |
| `POST /v1/render` | Takes `{"views": [{scan, variant, camera_to_world 4x4, width, height, hfov_deg, spp, seed}], "stokes_dtype"}` and returns NPZ with `rgb_i`, `s0_i`..`s3_i` |

## Limitations

* Depth is exact (metres along the view axis, 0 where the ray leaves the scene; a view's `"depth": true` adds `depth` to the image, `"renderer": "depth"` gives it alone): a depth sensor's noise only through `hw.sensing`.
* Requests to one server are serialised.
* `active_polar` needs the custom plugins.
* Success in `eval.py` uses R2R's 3 m radius by default (`--error-margin`). OpticalNav's own protocol used 0.5 m on its 0.25 m lattice.

## License

GPL-3.0-or-later. Rendering uses Mitsuba 3 (GPL-3.0).


**Lamp power: Blender's watts, and what is left of the gap to Cycles (floorG, October 2026).** With the importer's own box radiances the simulator rendered floorG 4 to 9 times darker than Blender's Cycles at the same camera (the orchestrator's renders in `report_assets/cycles/`; Cycles AgX, 256 spp, denoised). The importer's boxes carry 1/3.5 to 1/10 of Blender's flux for point and area lights (60 W area lights: 1/7.5; the spots' on-axis intensity matches). `--lamp-power blender` lights every non-SUN light of the simulator's own scenes that carries `metadata.light.energy` at Blender's power: a flux of energy / pi for points and areas (a point's intensity is energy / 4 pi^2 W/sr), the spot's point-light intensity inside its cone (no flux gain for the walls). With it and `--fill-gain 1.0`, the view over the floor is within 1.16x of Cycles in linear light (before: 4.1x), the view of the ceiling 2.25x (before: 8.5x). Cycles' own render with the world off is the same as with it (0.995): floorG is lit by its lamps, not by the Nishita sky (strength 0.25), so the missing sky is not the gap. What is still off: the ceiling is darker and speckled at 1024 spp (Cycles' point lights shine in every direction and its render is denoised; our pendant disks face down only), the pendants are white globes in Cycles and metal domes here, and the window glass shows a bright sky behind it in Cycles. Default of the server stays `importer` until a second scene is checked against Cycles.


**Metal parts with the object's textures (`tools/metal_textures.py`).** robomituba bakes one albedo and one roughness atlas per object and writes them on its plastic parts; its metal parts (`roughconductor`, material Al, flat alpha 0.6) get none. A counter's steel appliances in `sim_v2a_cafeS_lphigh` rendered as bright rough aluminium, white and speckled, where Blender shows grey brushed steel. The tool gives such a part (27 of the scene's 31 conductors; the rest have no textured sibling) the atlas colour as the `specular_reflectance` of a perfect reflector (`material none`) and the roughness texture as `alpha`, the UVs being the same. Run it after `batch_import.py` and before `gray_textures.py`; it records `metal_textures` in scene.json. Not yet run on the other scenes of the pack.

**Roughness as Blender's alpha: `--alpha-power 2`.** The importer writes Blender's Principled roughness r as the microfacet alpha, where Blender uses r squared: a floor of roughness 0.25 is a Mitsuba alpha of 0.25 here and 0.0625 in Cycles, and its window reflections came out as a haze. `--alpha-power 2` raises the alpha of every `pplastic`, `roughconductor`, `roughdielectric` and `roughplastic` of the simulator's own scenes (numbers, and roughness textures: 16-bit grey copies written once to `~/.cache/opticalnav_sim/alpha_power`, `OPTICALNAV_ALPHA_CACHE` moves it) when the server loads them; the packs on disk stay as exported and the dataset's scenes keep theirs. On sim_v2a_cafeS_lphigh the floor reflects the counter and the windows as in Cycles (`report_assets/cycles/lphigh_alpha_power.jpg`). Default 1 (off) until the other scenes are compared with Cycles.

**Server options the simulator's own scenes are run with** (floorG, cafeS_lphigh and restaurantS_stillroom checked against Cycles; the dataset's scenes are untouched by all of them). They are the server's defaults now: `--default-sky urban_street_01 --lamp-power blender --fill-gain 2.0 --alpha-power 2 --default-depth 10`; `--lamp-power importer --fill-gain 1 --alpha-power 1 --default-depth 0` brings the importer's own look back. The sky is a street HDRI so the windows show a city (the kloofendal sky was a bright white sheet behind glass); the viewer's environment must be "original" for it to apply (a map chosen in the viewer overrides it). Candidates compared on lphigh's window view: `report_assets/cycles/lphigh_hdri_candidates.jpg`.

**See-through parts (`tools/sheer_parts.py`).** A material's alpha (`params.pbr.alpha` of the authoring map: `ir_cur_sheer`, the net between a window's curtains, is 0.12) is dropped by the export, so the sheer came out as an opaque white panel across the window. The tool finds the GLB primitives with such a material (the pack's `__part_<k>_` / `__<k>` shapes are the object's primitives) and wraps their BSDF in `mask` with the alpha as `opacity`. Four scenes carry `ir_cur_sheer`: cafeS_lphigh, floorH3_hotel, floorP2b_apt and restaurantS_stillroom. Run it after `batch_import.py`; it records `sheer_parts` in scene.json. Done on lphigh so far (rendering it through the polarized GPU variant works).

**Comparing with Cycles at Blender's own view transform (`tools/cycles_compare.py`).** The viewer fits its exposure to every frame, so its pictures cannot be compared in brightness with a Cycles render (most of the "4 to 9 times darker" and "16 times darker" findings above came partly from that). `tools/cycles_compare.py` renders a pose through the running server and writes the radiance through AgX at exposure 1 (three.js's approximation of Blender's AgX) beside the Cycles image, with the means. At fill gain 0.3 / 0.7 / 1.0 the Cycles / ours linear ratio of the five views checked (stillroom, lphigh P and Q, floorG C and B) is 1.9 to 2.8 / 1.5 to 2.5 / 1.4 to 2.3: ours stays darker at every gain; more fill brightens it (the sun and sky Blender lights the rooms with arrive through glass, which `path_nocaustics` drops).

**Lamps of a scene imported before the light export.** `--lamp-power blender` reads their Blender watts back from the importer's box radiance, which is `1 + 0.025 x watts` times the colour (checked on the 17 lights of the three scenes with `metadata.light`, and on stillroom's three kinds of light against its Cycles dump: tracks 12 W, pendants 60 W, sconces 25 W), takes the kind from the id (`_track_` spot, `_hung_` area, else point) and the colour from the radiance over its largest channel. With `--lamp-power blender` a lamp also glows in its light's colour (before, every lamp was white).

**Repacking from the staged output (`tools/repack_scenes.py`).** After robomituba re-imports and stages a scene (the importer's owner stages it, with its own `--texture-max`), `python3 tools/repack_scenes.py SCENE [SCENE ...]` moves the old pack folder to `packs/old_<scene>_<time>`, runs `build_pack.py`, `compact_assets.py` and `build_perturbation_pool.py` on the staged output (no re-staging: the staged texture size stays), then the pack-side repairs `metal_textures.py`, `sheer_parts.py`, `gray_textures.py` and `light_audit.py`, and copies the old start poses into the new scene.json. `--glass-slabs` / `--open-doors` add `slab_glass.py` / `open_doors.py` for a scene whose blend has neither fix. It runs without the GPU. The 47 scenes with UV-sampled image textures on overlapping UVs (`uv_scan_hits_20261026.tsv`) are to be re-baked by the importer's owner; this is the batch for after that.

**Measured: 1024 spp polarized renders (October 27, 2026).** RTX 5090 (another process held 9-22 GB of its 32 GB), 512x384, `cuda_rgbn_polarized` (RGB and near-infrared in one render), passive, no flash, the server's defaults for the simulator's own scenes, one pose per frame (new seed, heading and offset): steady frames take 5.8 s (cafeS_lphigh), 5.9 s (floorG) and 6.4 s (floorO2) on average (4.4 to 6.8 s), so 1000 frames take 1.6 to 1.8 hours in one scene. 16 spp takes 0.13 to 0.14 s, 128 spp 0.8 s: the time follows the spp. A scene's first render (load and the 16 spp recording) took 26 s, 31 s and 83 s; 40 scenes of 25 frames each add 20 to 60 minutes. A first request at 1024 spp on a freshly started server once ended the server with `CUDA_ERROR_ILLEGAL_ADDRESS` (cafeS_lphigh, not repeated): a 16 spp render of each scene first, as in these runs, did not. Not measured: the camera flash (`active_polar`), roughly twice the time at 16 spp.

**Rendering a route file with this renderer (`tools/glassmirror_variant.py`, `tools/render_routes.py`).** The jn1027 render kit (27 scenes, 1,335 routes, 105,282 frames, `glassmirror` variant, 1024 spp, 512x384) carries a per-scene `glassmirror.xml`: the base XML of the scenes' October 25 build plus `gm_glass_partition_*`, `gm_wall_mirror_*` and `gm_floor_mirror_*` shapes. The pack's layout has not changed (every shape of the current base.xml is in it) but base.xml has been repaired since, so `glassmirror_variant.py --pack ... --kit <kit dir>` copies only the added shapes, their notes and the `glassmirror_*` BSDFs into a new `glassmirror.xml` made from the current base.xml and registers the variant in scene.json (floorO2's removed frost bands are left out). `render_routes.py --server ... --pack ... --routes <kit>/routes --out <dir>` then renders every pose through the running server in the kit's formats (`images/<route id>/rgb/NNNN.jpg` JPEG 95; `pol/NNNN.png` R DoLP, G AoLP/180, B s0 over its 99th percentile; seed `crc32("<route id>/<k>") % 40000 * 100003`), skipping frames already done. Its looks are those of the server's options, not the kit's older renderer. A pilot of 12 frames each on clinicW (8.2 s per frame) and floorO2 (5.8 s) ran. The kit's seeds (up to 4e9) times the 64 replays of a 1024 spp render overflowed 32 bits in the server; the seed arithmetic now wraps. At about 6 to 8 s per frame, 105,282 frames take 8 to 9 days on one RTX 5090. The server's RGB preview is exposed from the scene's reference frames: with the brighter lights clinicW's walls came out near white, so the preview exposure should be checked before a long run.

**EXR output of `render_routes.py --format exr`.** One half-float (16-bit) ZIP-compressed OpenEXR per frame, `images/<route id>/exr/NNNN.exr`, 512x384 with 16 channels: `S0.R S0.G S0.B` ... `S3.R S3.G S3.B` (Stokes parameters of the RGB bands, linear radiance) and `NIR.S0` ... `NIR.S3` (near-infrared, collapsed to one channel); `--preview` adds the kit's RGB JPEG. The server's RGB+NIR variant renders both bands in one pass, so the frame time stays 6 to 8 s. A pilot of 12 frames: 4.0 to 4.7 MB a file (4.4 MB on average), so the kit's 105,282 frames come to about 460 GB. The installed OpenEXR (1.3.8, the old `OutputFile` binding) cannot write string attributes; the pose index, seed and spp are the file name's, the route file's and `render_info.json`'s. Half float keeps 11 bits: the S3 and NIR.S3 channels are mostly below its normal range (6e-5; 99% of NIR.S3 in the pilot), where it keeps fewer bits.

**Long renders: `tools/render_supervisor.py`.** `start --routes <kit>/routes --out /mnt/d/jn1027_frames` (detached, `--format exr` by default) keeps `render_routes.py` running until every frame of the route files exists: it starts the render server on the port when nothing answers `/v1/status` (the options the renderer runs with are the server's defaults), and when the renderer exits with an error (the server died: a CUDA error ends the process) it kills and restarts the server and runs the renderer again, which skips the frames already written; a frame that fails three times (`failed_frames.json`) is left out. It stops when the work is done, when `<out>/STOP` exists (`stop` writes it), when the disk has under 50 GB free, or after 200 restarts. `status` prints the frames done per scene, the last speed and the time left. Logs: `<out>/logs/{supervisor,server,render}.log`. Tested by killing the server (`kill -9`) in the middle of a 10-frame run: the supervisor restarted it in 2 s and the run resumed and finished.

**Uploading a long render as it goes: `tools/upload_finished.py`.** `start --routes <kit>/routes --out /mnt/d/jn1027_frames` (detached) checks every 10 minutes; a scene whose frames all exist is written to one tar (no compression), copied to `gcloud:dataset/opticalnav_sim/jn1027_frames/tar` with rclone, checked by size against the remote and deleted locally. A scene whose only missing frames failed three times first gets one more try (their failure counts are reset); if they fail again it is uploaded without them and `<scene>.missing.txt` lists them. `--done SCENE` marks scenes already uploaded. A tar of about 10 to 20 GB goes up at about 25 MiB/s in 10 to 35 minutes, where the same frames as loose files (bookstoreR: 12,000 files, 28 GB) took 1.5 hours at 2 to 3 MiB/s. `status` and `stop` as for the supervisor.

**OptiX on this WSL: `~/driver-dist` first in `LD_LIBRARY_PATH` (November 2, 2026).** After a Windows reboot and `wsl --shutdown` the render server failed on every scene with `Could not initialize OptiX!` (Dr.Jit: `jit_optix_api_init(): could not find symbol optixQueryFunctionTable`). `/usr/lib/wsl/lib` is an overlay that is rebuilt at each WSL start, and its `libnvoptix.so.1` is NVIDIA's 10 KB stub, which has no `optixQueryFunctionTable`. A real `libnvoptix.so.1` (580.95.05, with `libnvidia-rtcore`, `libnvidia-ptxjitcompiler`, `nvoptix.bin`) sits in `/home/jinnyeong/driver-dist` (and the driver package in `~/driver580`); with `LD_LIBRARY_PATH=/home/jinnyeong/driver-dist:/usr/lib/wsl/lib:<mitsuba build>` a Mitsuba scene renders again. (The native `/lib/x86_64-linux-gnu/libnvoptix.so.1`, 535, fails with `OPTIX_ERROR_INVALID_DEVICE_CONTEXT`.) `tools/render_supervisor.py` now puts `~/driver-dist` first when it exists; start a server by hand with the same path.

**Lights that no lamp took over: their own shape, size, height and power (`boxes_at_blender_power`, November 2, 2026).** The importer writes every Blender light as a 0.6 m square `ceiling_panel` box at one fixed power, whatever the light is (sim_v2a_REF_PH19's twelve corridor lights are 45 W area lights of shape DISK and size 0.18 m, drawn as 60 cm white squares and 1/7 as bright). With `--lamp-power blender` the light boxes that no lamp fixture took over now become what `metadata.light` says: a disk or rectangle of `area_size_m`, at `position` height (these sat inside the 30 cm ceiling slab, 1 cm above its lower face, blocked), at radiance energy / (pi^2 x area) in the light's colour (a box without metadata: the watts read back from its radiance). Lights of other types (point, spot, sun) that no lamp took over still keep the importer's box.

**Flat white parts (`tools/flat_colors.py`).** robomituba's stage writes a part waiting for a texture bake as `pplastic` with `diffuse_reflectance` 1 1 1. sim_v2a_REF_PH19 is never baked (its materials are plain authored colours), so its walls, doors, floor, skirting and frames were all white; the colours are in the authoring map (`render_binding.base_color_factor`). The tool writes them back for single-material objects (25 parts on REF_PH19). Run it after `repack_scenes.py`; not yet part of that script.

**Constant normal maps (`tools/flat_normalmaps.py`).** For a part with no relief (sim_v2a_REF_PH19's corridor walls and floor tiles) the baked tangent-space normal map is a constant that is not (0.5, 0.5, 1.0): 0.57 0.43 0.99 for the wall (every normal tilted 11.7 degrees), a 23 degree tilt for the tiles, standard deviation 0.01. Over a large flat surface it tilts the shading normal against each triangle's own tangent frame, so the shading jumps along the diagonals of the big triangles: pale and dark triangular sheets on the floor and a slanted bright line on a wall that moved with the camera. (Not the geometry: no triangle of the scene is off-axis, and the ray of the pixel hit the same tile mesh on both sides of the edge; lowering the floor plate 1 cm did nothing; dropping the normal map gave a clean floor.) The tool drops the `normalmap` wrapper of maps with a standard deviation under 0.02 and a mean tilt over 3 degrees. Part of `repack_scenes.py`. A whole-pack check of other scenes is pending.

**Glowing parts (`tools/emissive_parts.py`, a stopgap).** The importer drops Emission-shader materials (`emission_strength` 0), so the LED strips, sconces and downlights of sim_v2a_REF_PH33 were dark. `tools/emission_overrides/<scene>.json` lists `{"materials": {<material id>: {"color": [r, g, b], "strength": s}}}` (values from the scene's build script); the tool gives every shape whose object uses such a material an area emitter of colour x strength and records `emissive_parts` in scene.json (PH33: 16 parts). Run it by hand after `repack_scenes.py`. The `.blend` to Mitsuba converter replaces it (it reads Emission shaders from the `.blend`).
