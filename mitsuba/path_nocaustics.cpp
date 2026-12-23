#include <sstream>
#include <mitsuba/core/ray.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/string.h>
#include <mitsuba/render/bsdf.h>
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/integrator.h>
#include <mitsuba/render/mueller.h>
#include <mitsuba/render/records.h>
#include <mitsuba/render/fresnel.h>
#include <mitsuba/core/warp.h>
#include <drjit/if_stmt.h>
#include <drjit/while_loop.h>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _integrator-path_nocaustics:

Path tracer without caustics (:monosp:`path_nocaustics`)
--------------------------------------------------------

Identical to :monosp:`path`, except that emitter contributions reaching the
light through a *near-specular* bounce are discarded once the path has already
scattered off a rough surface. This is the "caustics off" option of production
renderers: diffuse -> mirror/glass -> small light paths cannot be sampled
efficiently by a unidirectional path tracer and appear as fireflies, whereas
camera-side specular chains (seeing through glass, seeing a lit wall in a
mirror, seeing the light's reflection) are kept.

A bounce is near-specular when its sampled lobe is delta/null, or when the
BSDF pdf of the direction exceeds ``specular_pdf_threshold`` (sr^-1). The same
classification is applied to emitter sampling and to BSDF-sampled emitter hits,
so both MIS strategies drop the same set of paths.

.. pluginparameters::

 * - max_depth, rr_depth, hide_emitters
   - as :monosp:`path`
 * - specular_pdf_threshold
   - |float|
   - Solid-angle pdf above which a bounce counts as near-specular. The GGX peak
     pdf is about 1/(4 pi alpha^2), so the default 20 covers alpha below ~0.06.
     (Default: 20)
 * - caustics
   - |bool|
   - Keep caustic paths, so the integrator behaves exactly like :monosp:`path`
     (apart from the camera-assist options below). (Default: false)
 * - assist, assist_mode
   - |string|
   - Camera-assist shapes are the shapes whose id starts with ``assist`` (for
     example ``camera_assist`` matches ``camera_assist_light`` and
     ``camera_assist_polarizer``). With ``assist_mode`` = ``exclude`` the path
     ignores them: rays pass through them without a bounce and their emitter
     is never counted, as if they were not in the scene. With ``only``, the
     emitter on an assist shape is the only light: other emitters (including
     the environment) are ignored, and it is sampled directly, as if it were
     the scene's single emitter. ``all`` (the default) changes nothing. This
     lets one resident scene render a passive pass and a flash-only pass.
     ``split`` renders both on one path: the other emitters as ``exclude``
     (with ``caustics`` as given), plus the assist emitter as ``only`` (its own
     emitter sample each bounce, and never caustics). Its expected value is the
     sum of an ``exclude`` and an ``only`` render, at the cost of one path and
     an extra shadow ray per bounce instead of two paths.
 * - hidden
   - |string|
   - Shapes whose id starts with ``hidden`` are invisible to the camera: a camera
     ray passes through them (at most two along one ray) and goes on. They still
     light the scene and show in reflections, like a Blender light with camera
     visibility off: a room's fill light without a white panel on the ceiling.
     (Default: none)
 * - hidden_specular
   - |string|
   - Shapes whose id starts with this are lights a mirror or smooth glass does not show (from Blender's light with
     camera, glossy and transmission visibility off): invisible to the camera, and to a ray whose last bounce was a
     delta (a mirror, smooth glass), front and back. A rough glossy bounce sees them, as its light sample lights them
     there (MIS needs both: left out, the light came short by a share that changes with the light pmf). They still
     light the scene (the emitter sample of a diffuse or glossy surface). Handled like ``hidden`` otherwise (a hidden
     prefix of its own is
     not needed). (Default: none)
 * - sky_nir
   - |float|
   - Factor on light from the environment emitter in the near-infrared: its lane in RGBN variants,
     otherwise along rays whose time is 0.5 or more (the near-infrared slot of a ``batch`` sensor with
     ``slot_time``). Daylight's near-infrared share.
     (Default: 1)
 */

template <typename Float, typename Spectrum>
class PathNoCausticsIntegrator : public MonteCarloIntegrator<Float, Spectrum> {
public:
    MI_IMPORT_BASE(MonteCarloIntegrator, m_max_depth, m_rr_depth, m_hide_emitters)
    MI_IMPORT_TYPES(Scene, Sampler, Medium, Emitter, EmitterPtr, BSDF, BSDFPtr, Shape, ShapePtr)

    enum class AssistMode { All, Only, Exclude, Split };

    PathNoCausticsIntegrator(const Properties &props) : Base(props) {
        m_specular_pdf_threshold = props.get<ScalarFloat>("specular_pdf_threshold", 20.f);
        m_caustics = props.get<bool>("caustics", false);
        m_sky_nir = props.get<ScalarFloat>("sky_nir", 1.f);
        m_max_radiance = props.get<ScalarFloat>("max_radiance", 0.f);   // 0: no clamp (Omniverse RTX's default is 3200)
        // clamp_indirect: as Cycles' Clamp Indirect, each contribution after the first bounce (a light sample or a light
        // hit at the second vertex on) scaled so its brightest visible channel is at most this; the near-infrared lane of
        // RGBN variants is left as it is. 0: off. With runtime_settings an input (rt_clamp_indirect)
        m_clamp_indirect = props.get<ScalarFloat>("clamp_indirect", 0.f);
        /* glass_split: at the first two surfaces a camera path meets, where they are smooth glass, the reflection is taken with this chance
           in place of Fresnel's (a pane's 4 % a side: at 16 samples what a window mirrors came in one or two of them, and the dot removal
           and the denoiser took it for fireflies), each branch weighed by Fresnel's share over its chance: unbiased. Roulette goes by the
           throughput without that weight. 0: off. With runtime_settings an input (rt_glass_split) */
        m_glass_split = props.get<ScalarFloat>("glass_split", 0.f);
        if (m_glass_split < 0.f || m_glass_split > .9f)
            Throw("glass_split must be 0 .. 0.9");
        m_unpolarized = props.get<bool>("unpolarized", false);
        /* polar_first (polarized variants): a path carries its Mueller matrix through its first rough vertex (and the mirrors and
           glass before it) only; from there on its light's intensity, by the unpolarized path. What is left out is the polarization
           of the light that reaches that vertex from other surfaces (lamps are unpolarized, and a diffuse surface keeps none of it). */
        m_polar_first = props.get<bool>("polar_first", false);
        /* polar_keep: "rough" here is what takes polarization away, not what scatters: a vertex counts as the first one when its Mueller
           matrix passes on less than this share of the polarization that reaches it (the matrix without its first column, over its
           (0, 0) entry). Brushed metal is rough and passes all of it: cut there, a counter's steel lost 0.19 of its 0.45. */
        m_polar_keep = props.get<ScalarFloat>("polar_keep", .5f);
        /* stokes_rows (polarized variants): the rows of a path's Mueller matrix it carries. The lights are unpolarized, so the picture is the
           matrix's first column and each of its entries needs its own row alone: 3 gives S0, S1 and S2 exactly (S3 is left 0), 0 or 4 all.
           analyzer_deg: one row, the response of a linear polarizer at that angle from the image's x axis (reference axis analyzer_up),
           I = (S0 + S1 cos 2a + S2 sin 2a) / 2, written as S0. */
        m_stokes_rows = props.get<int>("stokes_rows", 0);
        if (m_stokes_rows != 0 && m_stokes_rows != 3 && m_stokes_rows != 4)
            Throw("stokes_rows must be 0, 3 or 4");
        /* analyzer_mosaic: four angles "a b c d", one a pixel as a polarization sensor has them (a b on even rows, c d on odd ones), from the
           image's x axis towards its up as each pixel's ray sees it (hw.sensor.sensor_frame_rotation; taken from the ray differentials).
           analyzer_width and analyzer_spp: the film's width and the samples a pixel of one render, which place a ray in the mosaic.
           analyzer_contrast: (r - 1) / (r + 1) of the polarizers' extinction ratio r. */
        std::string mosaic = props.get<std::string>("analyzer_mosaic", "");
        if (!mosaic.empty()) {
            std::istringstream is(mosaic);
            for (ScalarFloat &a : m_mosaic)
                if (!(is >> a))
                    Throw("analyzer_mosaic must be four angles in degrees");
            m_analyzer_width = props.get<uint32_t>("analyzer_width");
            m_analyzer_spp = props.get<uint32_t>("analyzer_spp");
            if (m_analyzer_width == 0 || m_analyzer_spp == 0)
                Throw("analyzer_mosaic needs analyzer_width and analyzer_spp");
        }
        m_analyzer_contrast = props.get<ScalarFloat>("analyzer_contrast", 1.f);
        /* analyzer_common: the four pixels of a 2 x 2 block draw the same random numbers (their top left pixel's). Polarization is the small
           difference of the four, and their noise, made of the same paths but for the pixels' places, goes out of it. */
        m_analyzer_common = props.get<bool>("analyzer_common", true);
        m_analyzer = props.has_property("analyzer_deg") || m_analyzer_width > 0;
        m_analyzer_deg = props.get<ScalarFloat>("analyzer_deg", 0.f);
        m_analyzer_up = props.get<ScalarVector3f>("analyzer_up", ScalarVector3f(0.f, 1.f, 0.f));
        // runtime_settings: max_depth, rr_depth, caustics, sky_nir and unpolarized are inputs (opaque, traversed as
        // rt_*), not constants of the traced code: one frozen recording serves every camera's settings
        m_runtime = props.get<bool>("runtime_settings", false);
        // runtime_polarization: also polarization on or off as an input (both paths traced: a frozen recording of PH56
        // took 19.5 GB of host memory instead of ~12, past the machine). Off: 'unpolarized' stays a constant
        m_runtime_polarization = m_runtime && props.get<bool>("runtime_polarization", false);
        // ris: light samples on the grid drawn as that many candidates, one kept by resampled importance (below); 0 off.
        // With runtime_settings the count is an input (rt_ris), the candidate loop traced once either way
        m_ris = props.get<uint32_t>("ris", 0);
        /* glass_nee: light samples go on through thin glass (a smooth dielectric: delta transmission and nothing else) as
           a straight line, times each interface's Fresnel transmission (a Mueller matrix in polarized variants, IOR
           glass_eta), instead of being blocked; and a BSDF-sampled path that reaches a light through such glass alone
           after its last rough bounce is no longer counted (the light sample has it). Window panes: a street lit by
           the rooms behind them came only through refraction paths a BSDF sample rarely finds (PH56's lit windows).
           Thin-pane approximation: the pane's sideways shift and total internal reflection are ignored. With
           runtime_settings, rt_glass (0: off, as before) switches it per frame. */
        m_glass_nee = props.get<bool>("glass_nee", false);
        /* secondary_lod: the vertices after a path's first are handed to their BSDFs marked (time + 1e4, on a copy of the
           interaction): cyclestex runs its program with fewer noise octaves there (three quarters of PH56's GPU time,
           for about a sixth of its light). rt_lod switches it per frame. */
        m_secondary_lod = props.get<bool>("secondary_lod", false);
        /* far_albedo: a path's vertices after its first, on surfaces whose first vertex (what the pixel shows) is far
           from the camera, skip their BSDF (and its procedural textures): a diffuse bounce with the hit shape's albedo
           from albedo_tab (shape registry id -> 4 floats, the server's estimate of the BSDF's reflectance). Exact up to
           rt_far_near metres from the camera, approximate past rt_far_far, in between chosen at random with the
           exact share falling linearly (no seam). On PH56 the vertices after the first were three quarters of the GPU
           time for about a sixth of the light. Biased: far surfaces' indirect light loses gloss and pattern. */
        m_far_albedo = props.get<bool>("far_albedo", false);
        /* light_cache (with far_albedo and runtime_settings): a path that has left ``rt_cache`` rough surfaces ends at the next
           one and takes the lights' light there from a table (light_cache below) instead of tracing on; 0: off, every path
           traced. The camera's flash is not in the table (it moves): its own light sample at that surface with
           rt_cache_flash. cache_fill: the integrator that fills it (each ray's first surface taken as white and diffuse, its own
           emission left out: the result is that surface's irradiance / pi). */
        m_cache = props.get<bool>("light_cache", false);
        m_cache_fill = props.get<bool>("cache_fill", false);
        /* camera_move (with runtime_settings and unpolarized): each ray leaves the camera where it was at a moment of its own
           within the exposure (moved below), so one render has the motion blur that took one render per pose. */
        m_camera_move = props.get<bool>("camera_move", false);
        m_glass_eta = props.get<ScalarFloat>("glass_eta", 1.5f);
        /* portal: at a vertex without a delta lobe, that share of the next directions aimed at the windows instead of
           drawn from the BSDF (one-sample MIS of the two; unbiased). portal_tab (the server's): per window pane a quad,
           9 floats: centre, two orthogonal half edges, world space. A wall indoors is lit by surfaces outside that the
           sun lights (wall -> pane -> outside -> sun): light samples cannot find that light and a BSDF sample finds a
           window by the small solid angle it covers; PH64's near-infrared on its walls came from 4+ bounces alone.
           A pane is picked by its solid angle seen from the vertex, facing the shading side. rt_portal: the share,
           per frame (0: off, as before). */
        m_portal = props.get<ScalarFloat>("portal", 0.f);
        /* phasor_freqs: "f1,f2,..." Hz (at most 4): the path integral's phasor per modulation frequency, as extra AOV
           channels: for each frequency Re and Im of sum c exp(i 2 pi f L / c0) over the light the path brings (c: the
           contribution's near-infrared lane, or the mean of R, G, B; L: the path's whole length, camera to light, by
           way of every vertex and the last segment to the sample on the light), and the sum of c. The pixel's value
           is the mean of the samples', as the radiance is. An indirect time-of-flight sensor's taps follow from them
           (multipath included). Direct hits on a light and light samples; not the 'split' assist mode. */
        {
            std::string pf = props.get<std::string>("phasor_freqs", "");
            std::stringstream ss(pf);
            std::string tok;
            while (std::getline(ss, tok, ','))
                if (!tok.empty())
                    m_phasor_w.push_back((ScalarFloat) (2.0 * 3.14159265358979323846 * std::stod(tok) / 299792458.0));
            m_phasor_lane = props.get<int>("phasor_lane", is_rgbn_v<Spectrum> ? 3 : -1);   // -1: the mean of R, G, B
            if (m_phasor_w.size() > 4)
                Throw("phasor_freqs: at most 4 frequencies");
        }
        m_rt_gate_lo = 0.f;
        m_rt_gate_hi = 1e30f;
        if constexpr (dr::is_jit_v<Float>) {
            m_rt_portal = dr::opaque<Float>(m_portal);
            m_rt_max_depth = dr::opaque<UInt32>(m_max_depth);
            m_rt_rr_depth = dr::opaque<UInt32>(m_rr_depth);
            m_rt_caustics = dr::opaque<UInt32>(m_caustics ? 1u : 0u);
            m_rt_unpolarized = dr::opaque<UInt32>(m_unpolarized ? 1u : 0u);
            m_rt_sky_nir = dr::opaque<Float>(m_sky_nir);
            m_rt_clamp = dr::opaque<Float>(m_clamp_indirect);
            m_rt_split = dr::opaque<Float>(m_glass_split);
            m_rt_ris = dr::opaque<UInt32>(std::max(m_ris, 1u));
            m_rt_glass = dr::opaque<UInt32>(m_glass_nee ? 1u : 0u);
            m_rt_lod = dr::opaque<UInt32>(m_secondary_lod ? 1u : 0u);
            m_rt_far_on = dr::opaque<UInt32>(m_far_albedo ? 1u : 0u);
            m_rt_cache = dr::opaque<UInt32>(0u);
            m_rt_cache_flash = dr::opaque<UInt32>(1u);
            m_rt_move = dr::zeros<Float>(15);
            dr::make_opaque(m_rt_move);
            m_rt_far_near = dr::opaque<Float>(1.f);
            m_rt_far_far = dr::opaque<Float>(10.f);
            m_rt_gate_lo = dr::opaque<Float>(0.f);
            m_rt_gate_hi = dr::opaque<Float>(1e30f);
        }
        m_assist = std::string(props.get<std::string_view>("assist", ""));
        m_hidden = std::string(props.get<std::string_view>("hidden", ""));
        m_hidden_spec = std::string(props.get<std::string_view>("hidden_specular", ""));
        /* Shadow rays as Cycles traces them (Blender's materials: Mix Shader by Light Path "Is Shadow Ray" with a
           Transparent BSDF, alpha cutouts, ray visibility):
           - shadow_pass: shapes (id prefix) that shadow rays go through, seen by every other ray (Infinigen's window
             panes and the street card outside them: a sun that came in nowhere);
           - hidden_shadow: hidden shapes (id prefix) that still cast shadows (camera visibility off, shadow on: the
             leaf card that throws a tree's shadow through the window);
           - shadow_loop: every light sample's shadow ray stepped through those, hidden shapes and alpha cutouts (a
             mask's null transmission: leaves, grilles), up to eight surfaces; glass too with glass_nee.
           hidden_tab bits: 1 hidden, 2 hidden_specular, 4 shadow_pass, 8 hidden_shadow. */
        m_shadow_pass = std::string(props.get<std::string_view>("shadow_pass", ""));
        m_hidden_shadow = std::string(props.get<std::string_view>("hidden_shadow", ""));
        m_shadow_loop = props.get<bool>("shadow_loop", false);
        std::string mode(props.get<std::string_view>("assist_mode", "all"));
        if (mode == "all")
            m_assist_mode = AssistMode::All;
        else if (mode == "only")
            m_assist_mode = AssistMode::Only;
        else if (mode == "exclude")
            m_assist_mode = AssistMode::Exclude;
        else if (mode == "split")
            m_assist_mode = AssistMode::Split;
        else
            Throw("path_nocaustics: 'assist_mode' must be all, only, exclude or split (got \"%s\")", mode);
        if (m_assist_mode != AssistMode::All && m_assist.empty())
            Throw("path_nocaustics: 'assist_mode' %s needs an 'assist' shape id prefix", mode);
    }

    /* Spatial light selection (set by the render server, Resident.light_grid): the scene's box cut into cells of
       ``grid_meta`` [lo x, lo y, lo z, cell, nx, ny, nz, emitters]; each cell an emitter pmf over the scene's
       emitters (``grid_pdf``, cells x emitters) and its alias table (``grid_prob``, ``grid_alias``): a light sample
       at a point picks among the lights that matter there (power over distance squared), as Cycles' light tree
       does, instead of the scene's one pmf for the whole building. ``grid_lut``: an emitter's registry id -> its index
       in scene->emitters_dr(), for the pmf of a light a BSDF sample hits (MIS). Unset (empty arrays): the scene's own
       emitter sampling. Unbiased either way: the pmf is the one sampled. */
    UInt32 grid_cell(const Point3f &p) const {
        Vector3f q = (p - m_grid_lo) / m_grid_cellsize;
        Int32 ix = dr::clip(dr::floor2int<Int32>(q.x()), 0, m_grid_dims.x() - 1),
              iy = dr::clip(dr::floor2int<Int32>(q.y()), 0, m_grid_dims.y() - 1),
              iz = dr::clip(dr::floor2int<Int32>(q.z()), 0, m_grid_dims.z() - 1);
        return UInt32((iz * m_grid_dims.y() + iy) * m_grid_dims.x() + ix);
    }

    Float grid_pmf(const Point3f &p, const EmitterPtr &emitter, Mask active) const {
        if constexpr (!dr::is_jit_v<Float>) {   // scalar variants: no grid (m_grid_on stays false)
            (void) p; (void) emitter; (void) active;
            return 0.f;
        } else {
        UInt32 id = dr::reinterpret_array<UInt32>(emitter);
        UInt32 index = dr::gather<UInt32>(m_grid_lut, id, active && (id < (uint32_t) dr::width(m_grid_lut)));
        return dr::gather<Float>(m_grid_pdf, grid_cell(p) * m_grid_n + index, active);
        }
    }

    /// One light sample from the grid cell's pmf, no visibility test: (direction sample with the pdf of picking that
    /// light times its own, the emitted radiance over that pdf)
    std::pair<DirectionSample3f, Spectrum> grid_candidate(const Scene *scene, const SurfaceInteraction3f &si,
                                                          const Point2f &sample_, Mask active) const {
        if constexpr (!dr::is_jit_v<Float>) {   // scalar variants: the scene's own sampling (no grid)
            return scene->sample_emitter_direction(si, sample_, false, active);
        } else {
        Point2f sample(sample_);
        UInt32 cell = grid_cell(si.p);
        Float u = sample.x() * (ScalarFloat) m_grid_n;
        UInt32 i0 = dr::minimum(dr::floor2int<UInt32>(u), (uint32_t) (m_grid_n - 1));
        Float frac = u - Float(i0);
        UInt32 slot = cell * m_grid_n + i0;
        Float prob = dr::gather<Float>(m_grid_prob, slot, active);
        Mask keep = frac < prob;
        UInt32 index = dr::select(keep, i0, dr::gather<UInt32>(m_grid_alias, slot, active));
        // the sample's first coordinate reused, as Scene::sample_emitter does
        sample.x() = dr::select(keep, frac / prob, (frac - prob) / (1.f - prob));
        sample.x() = dr::clip(sample.x(), 0.f, dr::OneMinusEpsilon<Float>);
        Float pmf = dr::gather<Float>(m_grid_pdf, cell * m_grid_n + index, active);
        EmitterPtr emitter = dr::gather<EmitterPtr>(scene->emitters_dr(), index, active);
        auto [ds, spec] = emitter->sample_direction(si, sample, active);
        ds.pdf *= pmf;
        spec *= dr::select(pmf > 0.f, dr::rcp(pmf), 0.f);
        return { ds, spec };
        }
    }

    std::pair<DirectionSample3f, Spectrum> grid_sample_emitter(const Scene *scene, const SurfaceInteraction3f &si,
                                                               const Point2f &sample_, bool test_visibility,
                                                               Mask active) const {
        if constexpr (!dr::is_jit_v<Float>) {   // scalar variants: the scene's own sampling (m_grid_on stays false)
            return scene->sample_emitter_direction(si, sample_, test_visibility, active);
        } else {
        auto [ds, spec] = grid_candidate(scene, si, sample_, active);
        active &= (ds.pdf != 0.f);
        if (test_visibility && dr::any_or<true>(active)) {
            Mask occluded = scene->ray_test(si.spawn_ray_to(ds.p), active);
            dr::masked(spec, occluded) = 0.f;
            dr::masked(ds.pdf, occluded) = 0.f;
        }
        return { ds, spec };
        }
    }

    /* Resampled importance sampling of the grid's light samples (one frame of ReSTIR's direct light, no state across
       pixels or frames): M candidates drawn as grid_sample_emitter draws one, each weighed by the light it would bring
       before shadowing (target: mean emitted radiance times |cos| at the shading point; no BSDF, as Cycles' light tree
       does not need one), one kept in proportion and the only one shadow-tested. The kept sample's weight is its radiance
       over its target times the candidates' mean weight: unbiased (the target is positive wherever the light gives
       anything). ds.pdf stays the picked light's own pdf, so MIS against BSDF samples keeps weights that sum to one.
       On PH56 (572 lights) nine tenths of a 16 spp frame's noise is direct light: the light picked. */
    std::pair<DirectionSample3f, Spectrum> grid_sample_emitter_ris(const Scene *scene, const SurfaceInteraction3f &si,
                                                                   Sampler *sampler, bool test_visibility,
                                                                   Mask active) const {
        if constexpr (!dr::is_jit_v<Float>) {
            return scene->sample_emitter_direction(si, sampler->next_2d(active), test_visibility, active);
        } else {
            UInt32 count = m_runtime ? UInt32(m_rt_ris) : UInt32(std::max(m_ris, 1u));
            UInt32 i = dr::zeros<UInt32>(dr::width(si.p));
            Float wsum = dr::zeros<Float>(dr::width(si.p)), target = dr::zeros<Float>(dr::width(si.p));
            DirectionSample3f ds = dr::zeros<DirectionSample3f>(dr::width(si.p));
            Spectrum spec = dr::zeros<Spectrum>(dr::width(si.p));
            ref<Sampler> s(sampler);
            std::tie(i, wsum, target, ds, spec, s) = dr::while_loop(
                std::make_tuple(i, wsum, target, ds, spec, s),
                [&](const UInt32 &i, const Float &, const Float &, const DirectionSample3f &, const Spectrum &,
                    const ref<Sampler> &) { return active && (i < count); },
                [&](UInt32 &i, Float &wsum, Float &target, DirectionSample3f &ds, Spectrum &spec, ref<Sampler> &s) {
                    auto [ds_c, spec_c] = grid_candidate(scene, si, s->next_2d(), true);
                    Float cos_c = dr::abs(dr::dot(si.n, ds_c.d));
                    Float level = dr::mean(unpolarized_spectrum(spec_c));   // radiance over pdf, averaged over lanes
                    Float w = dr::select(ds_c.pdf > 0.f, dr::maximum(level, 0.f) * cos_c, 0.f);   // target over pdf
                    wsum += w;
                    Mask take = (w > 0.f) && (s->next_1d() * wsum < w);
                    dr::masked(ds, take) = ds_c;
                    dr::masked(spec, take) = spec_c;
                    dr::masked(target, take) = w * ds_c.pdf;
                    i += 1u;
                },
                "path_nocaustics_ris");
            Mask kept = active && (wsum > 0.f) && (target > 0.f);
            // the kept sample's radiance over its target, times the mean candidate weight
            spec = dr::select(kept, spec * (ds.pdf * wsum / (Float(count) * target)), dr::zeros<Spectrum>());
            dr::masked(ds.pdf, !kept) = 0.f;
            Mask shoot = kept;
            if (test_visibility && dr::any_or<true>(shoot)) {
                Mask occluded = scene->ray_test(si.spawn_ray_to(ds.p), shoot);
                dr::masked(spec, occluded) = 0.f;
                dr::masked(ds.pdf, occluded) = 0.f;
            }
            return { ds, spec };
        }
    }

    void traverse(TraversalCallback *cb) override {
        cb->put("grid_meta", m_grid_meta, ParamFlags::NonDifferentiable);
        cb->put("grid_pdf", m_grid_pdf, ParamFlags::NonDifferentiable);
        cb->put("grid_prob", m_grid_prob, ParamFlags::NonDifferentiable);
        cb->put("grid_alias", m_grid_alias, ParamFlags::NonDifferentiable);
        cb->put("grid_lut", m_grid_lut, ParamFlags::NonDifferentiable);
        cb->put("hidden_tab", m_hidden_tab, ParamFlags::NonDifferentiable);
        cb->put("albedo_tab", m_albedo_tab, ParamFlags::NonDifferentiable);
        cb->put("portal_tab", m_portal_tab, ParamFlags::NonDifferentiable);
        if (m_runtime) {
            cb->put("rt_max_depth", m_rt_max_depth, ParamFlags::NonDifferentiable);
            cb->put("rt_rr_depth", m_rt_rr_depth, ParamFlags::NonDifferentiable);
            cb->put("rt_caustics", m_rt_caustics, ParamFlags::NonDifferentiable);
            cb->put("rt_unpolarized", m_rt_unpolarized, ParamFlags::NonDifferentiable);
            cb->put("rt_sky_nir", m_rt_sky_nir, ParamFlags::NonDifferentiable);
            cb->put("rt_clamp_indirect", m_rt_clamp, ParamFlags::NonDifferentiable);
            cb->put("rt_glass_split", m_rt_split, ParamFlags::NonDifferentiable);
            cb->put("rt_ris", m_rt_ris, ParamFlags::NonDifferentiable);
            cb->put("rt_glass", m_rt_glass, ParamFlags::NonDifferentiable);
            cb->put("rt_lod", m_rt_lod, ParamFlags::NonDifferentiable);
            cb->put("rt_far_on", m_rt_far_on, ParamFlags::NonDifferentiable);
            cb->put("rt_far_near", m_rt_far_near, ParamFlags::NonDifferentiable);
            cb->put("rt_far_far", m_rt_far_far, ParamFlags::NonDifferentiable);
            cb->put("rt_portal", m_rt_portal, ParamFlags::NonDifferentiable);
            if (m_camera_move)
                cb->put("rt_move", m_rt_move, ParamFlags::NonDifferentiable);
            if (m_cache) {
                cb->put("rt_cache", m_rt_cache, ParamFlags::NonDifferentiable);
                cb->put("rt_cache_flash", m_rt_cache_flash, ParamFlags::NonDifferentiable);
                cb->put("cache_meta", m_cache_meta, ParamFlags::NonDifferentiable);
                cb->put("cache_tab", m_cache_tab, ParamFlags::NonDifferentiable);
            }
            if (!m_phasor_w.empty()) {   // a time window on the phasor sums: paths of length [lo, hi) m only (transient bins)
                cb->put("rt_gate_lo", m_rt_gate_lo, ParamFlags::NonDifferentiable);
                cb->put("rt_gate_hi", m_rt_gate_hi, ParamFlags::NonDifferentiable);
            }
        }
    }

    void parameters_changed(const std::vector<std::string> & /*keys*/) override {
        m_grid_on = dr::is_jit_v<Float> && dr::width(m_grid_meta) >= 8 && dr::width(m_grid_pdf) > 0;
        if (m_grid_on) {
            auto meta = [](const Float &a, size_t i) { return (ScalarFloat) dr::slice(a, i); };
            m_grid_lo = ScalarPoint3f(meta(m_grid_meta, 0), meta(m_grid_meta, 1), meta(m_grid_meta, 2));
            m_grid_cellsize = meta(m_grid_meta, 3);
            m_grid_dims = ScalarVector3i((int) meta(m_grid_meta, 4), (int) meta(m_grid_meta, 5), (int) meta(m_grid_meta, 6));
            m_grid_n = (uint32_t) meta(m_grid_meta, 7);
        }
    }

    /* 'unpolarized' (a polarized variant): the path carries the light's intensity alone (UnpolarizedSpectrum: R, G, B
       and the near-infrared lane), each BSDF and emitter value its Mueller matrix's (0, 0) entry, no basis rotations,
       as the unpolarized variant of the same colours would render it. Dr.Jit leaves the outputs of the BSDF and
       emitter calls that nothing reads out of the kernel, so the other fifteen entries are not computed. The result
       is a depolarizer: S0 alone, S1 to S3 zero. One scene in memory renders polarized and unpolarized cameras. */
    std::pair<Spectrum, Bool> sample(const Scene *scene,
                                     Sampler *sampler,
                                     const RayDifferential3f &ray_,
                                     const Medium *medium,
                                     Float *aovs,
                                     Bool active) const override {
        if constexpr (is_polarized_v<Spectrum> && dr::is_jit_v<Float>) {
            if (m_runtime_polarization) {   // both paths in the traced code, the one run chosen by an input
                using Ret = dr::tuple<Spectrum, Bool>;
                Ret rv = dr::if_stmt(dr::make_tuple(ray_, active, ref<Sampler>(sampler)), Bool(m_rt_unpolarized != 0u),
                                     PathFn<true>{ this, scene, medium }, PathFn<false>{ this, scene, medium },
                                     "path_nocaustics_polarization");
                return { dr::get<0>(rv), dr::get<1>(rv) };
            }
        }
        if constexpr (is_polarized_v<Spectrum>) {
            if (m_unpolarized) {
                auto [value, valid] = sample_impl<UnpolarizedSpectrum>(scene, sampler, moved(ray_), medium, aovs, active);
                return { mueller::depolarizer(value), valid };
            }
            if (m_phasor_w.empty() && m_max_radiance <= 0.f) {
                if (m_analyzer) {
                    // the polarizer's row in the film's basis (as the stokes integrator turns it), taken to the ray's own
                    Float c, z;
                    Vector3f axis;
                    if (m_analyzer_width > 0) {
                        UInt32 pixel = dr::arange<UInt32>(dr::width(ray_.d)) / m_analyzer_spp, y = pixel / m_analyzer_width,
                               k = ((y & 1u) << 1) | ((pixel - y * m_analyzer_width) & 1u);
                        c = 0.f; z = 0.f;
                        for (uint32_t i = 0; i < 4; ++i) {
                            ScalarFloat t = 2.f * dr::deg_to_rad(m_mosaic[i]);
                            dr::masked(c, k == i) = dr::cos(t);
                            dr::masked(z, k == i) = dr::sin(t);
                        }
                        axis = ray_.d_x - ray_.d;                       // one pixel to the right: the image's x axis across the ray
                        axis = axis - ray_.d * dr::dot(ray_.d, axis);
                    } else {
                        std::tie(z, c) = dr::sincos(Float(2.f * dr::deg_to_rad(m_analyzer_deg)));
                        axis = dr::cross(ray_.d, Vector3f(m_analyzer_up));
                    }
                    c *= m_analyzer_contrast;
                    z *= m_analyzer_contrast;
                    Spectrum rot = mueller::rotate_stokes_basis(-ray_.d, mueller::stokes_basis(-ray_.d), dr::normalize(axis));
                    Rows<1> a0;
                    for (size_t j = 0; j < 4; ++j)
                        a0[0][j] = .5f * (rot.entry(0, j) + c * rot.entry(1, j) + z * rot.entry(2, j));
                    if (m_analyzer_width > 0 && m_analyzer_common) {
                        ref<Sampler> common = common_numbers(sampler, (uint32_t) dr::width(ray_.d));
                        return sample_rows<1>(scene, common.get(), ray_, medium, aovs, active, a0);
                    }
                    return sample_rows<1>(scene, sampler, ray_, medium, aovs, active, a0);
                }
                if (m_stokes_rows == 3)
                    return sample_rows<3>(scene, sampler, ray_, medium, aovs, active, identity_rows<3>());
                if (m_stokes_rows == 4)
                    return sample_rows<4>(scene, sampler, ray_, medium, aovs, active, identity_rows<4>());
            }
            if (m_polar_first && m_phasor_w.empty() && m_max_radiance <= 0.f) {
                Handover h;
                auto [value, valid] = sample_impl<Spectrum>(scene, sampler, ray_, medium, aovs, active, nullptr, &h);
                auto [rest, valid_rest] =
                    sample_impl<UnpolarizedSpectrum>(scene, sampler, ray_, medium, aovs, h.active, &h, nullptr);
                // (where the path goes on: one that left the scene has throughput 0, which roulette divided by 0: a NaN here lost the sample)
                for (size_t i = 0; i < 4; ++i)
                    value.entry(i, 0) += dr::select(h.active, h.stokes[i] * rest, 0.f);
                return { value, valid || valid_rest };
            }
        }
        return sample_impl<Spectrum>(scene, sampler, ray_, medium, aovs, active);
    }

    /* camera_move: the camera's rigid motion during the exposure, ``rt_move`` [its centre; where that was at the opening, less the
       centre; how far it went until the closing; the turn at the opening (a rotation vector, in the world); the turn since], at a
       moment of the ray's own: a hash of the ray, so the sampler's numbers are the ones of a still frame. A few degrees at most:
       the rotation to third order. All zero: the ray as it was. */
    RayDifferential3f moved(const RayDifferential3f &ray) const {
        RayDifferential3f out(ray);
        if constexpr (dr::is_jit_v<Float>) {
            if (m_camera_move) {
                auto v = [&](uint32_t i) {
                    return Vector3f(dr::gather<Float>(m_rt_move, UInt32(3u * i)), dr::gather<Float>(m_rt_move, UInt32(3u * i + 1u)),
                                    dr::gather<Float>(m_rt_move, UInt32(3u * i + 2u)));
                };
                Float u = sample_tea_32(dr::reinterpret_array<UInt32>(ray.d.x()) ^ (dr::reinterpret_array<UInt32>(ray.d.z()) * 0x9e3779b9u),
                                        dr::reinterpret_array<UInt32>(ray.d.y())).first * dr::rcp(Float(4294967296.f));
                Point3f centre(v(0));
                Vector3f shift = v(1) + u * v(2), w = v(3) + u * v(4);
                Float t2 = dr::dot(w, w), a = 1.f - t2 / 6.f, b = .5f - t2 / 24.f;
                auto turned = [&](const Vector3f &d) {
                    Vector3f c = dr::cross(w, d);
                    return d + a * c + b * dr::cross(w, c);
                };
                out.o = ray.o + shift + (turned(ray.o - centre) - (ray.o - centre));
                out.d = turned(ray.d);
                if (ray.has_differentials) {
                    out.o_x = ray.o_x + (out.o - ray.o);
                    out.o_y = ray.o_y + (out.o - ray.o);
                    out.d_x = turned(ray.d_x);
                    out.d_y = turned(ray.d_y);
                }
            }
        }
        return out;
    }

    /// runtime_settings: one branch of the polarization switch (a named type: dr::if_stmt on lambdas did not compile)
    template <bool Unpolarized> struct PathFn {
        const PathNoCausticsIntegrator *self;
        const Scene *scene;
        const Medium *medium;
        dr::tuple<Spectrum, Bool> operator()(RayDifferential3f &r, Bool &a, ref<Sampler> &s) const {
            if constexpr (Unpolarized) {
                auto [value, valid] = self->template sample_impl<UnpolarizedSpectrum>(scene, s.get(), r, medium, nullptr, a);
                return { mueller::depolarizer(value), valid };
            } else {
                auto [value, valid] = self->template sample_impl<Spectrum>(scene, s.get(), r, medium, nullptr, a);
                return { value, valid };
            }
        }
    };

    /// glass_nee: one interface of thin glass crossed straight along ``d`` (world, from the shading point towards the light):
    /// light arrives along d's reverse. Fresnel transmission as the dielectric BSDF has it (Mueller matrix in the world's
    /// Stokes bases, polarized; the unpolarized share otherwise), times the radiance scale of the crossing.
    template <typename S> S glass_transmission(const SurfaceInteraction3f &hsi, const Vector3f &d) const {
        /* A pane's two faces are parallel: light leaves it at the angle it entered, and by reciprocity the glass-to-air
           face transmits as the air-to-glass one at the air-side angle. Both faces are taken at that angle (the straight
           line's angle inside the glass is the air-side one; used as is, past 41.8 degrees it read as total internal
           reflection and a lit room behind a window came out 1.8% dark). The pair's radiance scales cancel. */
        Vector3f wo_hat = hsi.to_local(d), wi_hat = hsi.wi;   // light arrives along -wo_hat, leaves along wi_hat
        Float cos_air = dr::abs(Frame3f::cos_theta(wo_hat));
        if constexpr (std::is_same_v<S, Spectrum> && is_polarized_v<Spectrum>) {
            Spectrum T = mueller::specular_transmission(UnpolarizedSpectrum(cos_air), UnpolarizedSpectrum(m_glass_eta));
            Vector3f n(0, 0, 1);
            Vector3f s_in = dr::cross(n, -wo_hat), s_out = dr::cross(n, wi_hat);
            Mask collinear = dr::all(s_in == Vector3f(0));
            s_in = dr::select(collinear, Vector3f(1, 0, 0), dr::normalize(s_in));
            s_out = dr::select(collinear, Vector3f(1, 0, 0), dr::normalize(s_out));
            T = mueller::rotate_mueller_basis(T, -wo_hat, s_in, mueller::stokes_basis(-wo_hat),
                                              wi_hat, s_out, mueller::stokes_basis(wi_hat));
            return hsi.to_world_mueller(T, -wo_hat, wi_hat);
        } else {
            auto [r_i, cos_theta_t, eta_it, eta_ti] = fresnel(cos_air, Float(m_glass_eta));
            return S(1.f - r_i);
        }
    }

    /// glass_nee: what an interface's specular_transmittance takes from the light: the dielectric's own transmission sample
    /// straight on, over the Fresnel share and radiance scale it holds besides (known from the direction it bends to)
    UnpolarizedSpectrum glass_tint(const SurfaceInteraction3f &hsi, const BSDFPtr &bsdf, Mask active) const {
        SurfaceInteraction3f si(hsi);
        // 30 degrees off the normal on the air side or the glass side: far from total reflection, and the bend tells eta
        si.wi = Vector3f(.5f, 0.f, dr::copysign(Float(.8660254f), Frame3f::cos_theta(hsi.wi)));
        BSDFContext ctx;
        ctx.type_mask = +BSDFFlags::DeltaTransmission;
        auto [bs, w] = bsdf->sample(ctx, si, Float(.5f), Point2f(.5f), active);
        Float sin_t = dr::norm(Vector2f(bs.wo.x(), bs.wo.y())), eta = .5f / dr::maximum(sin_t, 1e-4f);   // n_t / n_i
        Float ct = dr::safe_sqrt(1.f - sin_t * sin_t), ci = .8660254f;
        Float rs = (ci - eta * ct) / (ci + eta * ct), rp = (eta * ci - ct) / (eta * ci + ct);
        Float rest = (1.f - .5f * (rs * rs + rp * rp)) / (eta * eta);
        UnpolarizedSpectrum tint = unpolarized_spectrum(w) / dr::maximum(rest, 1e-4f);
        return dr::select(active && bs.pdf > 0.f, dr::clamp(tint, 0.f, 1.f), UnpolarizedSpectrum(1.f));
    }

    /// far_albedo: an unpolarized value as a path of type ``S`` carries it (a depolarizer in polarized variants)
    template <typename S> S unpolarized_as(const UnpolarizedSpectrum &v) const {
        if constexpr (is_polarized_v<Spectrum> && std::is_same_v<S, Spectrum>)
            return mueller::depolarizer(v);
        else
            return S(v);
    }

    /// portal: pane k's centre, half edges u and v, unit normal and area (k a host-side index: the panes' loops below
    /// are unrolled, never symbolic loops inside the path loop, which OptiX 7.6's megakernel did not finish)
    void portal_pane(uint32_t k, Mask active, Point3f &c, Vector3f &u, Vector3f &v, Vector3f &n, Float &area) const {
        auto g = [&](uint32_t j) { return dr::gather<Float>(m_portal_tab, UInt32(k * 9u + j), active); };
        c = Point3f(g(0), g(1), g(2));
        u = Vector3f(g(3), g(4), g(5));
        v = Vector3f(g(6), g(7), g(8));
        Vector3f uv = dr::cross(u, v);
        Float len = dr::norm(uv);
        n = uv / dr::maximum(len, 1e-12f);
        area = 4.f * len;
    }

    /// portal: a pane's selection weight from p, shading side ns: its solid angle (area x cosine / distance^2, the
    /// distance at least half its size), 0 behind the shading side
    Float portal_weight(const Point3f &p, const Vector3f &ns, const Point3f &c, const Vector3f &n, Float area) const {
        Vector3f dc = c - p;
        Float d2 = dr::squared_norm(dc);
        Vector3f dh = dc * dr::rsqrt(dr::maximum(d2, 1e-12f));
        Float w = area * dr::abs(dr::dot(dh, n)) / dr::maximum(d2, .25f * area);
        return dr::select(dr::dot(ns, dh) > 0.f, w, 0.f);
    }

    /// portal: every pane's weight from p (the sum, ``total``, is 0 when none faces p)
    std::vector<Float> portal_weights(const Point3f &p, const Vector3f &ns, Mask active, Float &total) const {
        uint32_t n_p = (uint32_t) (dr::width(m_portal_tab) / 9);
        std::vector<Float> w(n_p);
        total = dr::zeros<Float>(dr::width(p));
        for (uint32_t k = 0; k < n_p; ++k) {
            Point3f c; Vector3f u, v, n; Float area;
            portal_pane(k, active, c, u, v, n, area);
            w[k] = dr::select(active, portal_weight(p, ns, c, n, area), 0.f);
            total += w[k];
        }
        return w;
    }

    /// portal: a direction (world) to a point on a pane picked by weight (u1) and drawn uniformly on it (u2)
    Vector3f portal_sample(const Point3f &p, const std::vector<Float> &w, const Float &total, Float u1,
                           const Point2f &u2, Mask active) const {
        uint32_t n_p = (uint32_t) w.size();
        Float target = u1 * total, acc = dr::zeros<Float>(dr::width(p));
        Point3f x = p + Vector3f(0.f, 0.f, 1.f);
        Mask found = !active;
        for (uint32_t k = 0; k < n_p; ++k) {
            Point3f c; Vector3f u, v, n; Float area;
            portal_pane(k, active, c, u, v, n, area);
            acc += w[k];
            Mask pick = !found && (w[k] > 0.f) && ((acc >= target) || (k + 1u == n_p));
            dr::masked(x, pick) = c + u * (2.f * u2.x() - 1.f) + v * (2.f * u2.y() - 1.f);
            found |= pick;
        }
        return dr::normalize(x - p);
    }

    /// portal: the solid-angle pdf of direction d (world, unit) under the pane sampling from p: every pane the ray
    /// p + t d crosses, its pick probability times distance^2 / (area cosine)
    Float portal_pdf(const Point3f &p, const std::vector<Float> &w, const Float &total, const Vector3f &d,
                     Mask active) const {
        Float pdf = dr::zeros<Float>(dr::width(p));
        Float inv_total = dr::select(total > 0.f, dr::rcp(total), 0.f);
        for (uint32_t k = 0; k < (uint32_t) w.size(); ++k) {
            Point3f c; Vector3f u, v, n; Float area;
            portal_pane(k, active, c, u, v, n, area);
            Float cos_n = dr::dot(d, n);
            Float t = dr::dot(c - p, n) / cos_n;
            Vector3f q = p + d * t - c;
            Mask hit = active && (w[k] > 0.f) && (dr::abs(cos_n) > 1e-6f) && (t > 1e-4f) &&
                       (dr::abs(dr::dot(q, u)) <= dr::squared_norm(u)) &&
                       (dr::abs(dr::dot(q, v)) <= dr::squared_norm(v));
            pdf += dr::select(hit, w[k] * inv_total * t * t / (area * dr::abs(cos_n)), 0.f);
        }
        return pdf;
    }

    /* The light cache: the box ``cache_meta`` [lo x, lo y, lo z, cell, nx, ny, nz] in cells, each with six sides (the normal's
       largest axis and its sign), each side the irradiance / pi (R, G, B, N) of the surfaces that face it: ``cache_tab``, x
       fastest. A surface looks half a cell out along its normal, into the room it faces and not into its wall. The second
       value: inside the box (outside nothing is known and the path goes on). */
    std::pair<UnpolarizedSpectrum, Mask> light_cache(const Point3f &p, const Vector3f &n, Mask active) const {
        UnpolarizedSpectrum e(0.f);
        if constexpr (!dr::is_jit_v<Float>) {
            (void) p; (void) n; (void) active;
            return { e, Mask(false) };
        } else {
            auto meta = [&](uint32_t i) { return dr::gather<Float>(m_cache_meta, UInt32(i), active); };
            Float cell = meta(3);
            Vector3f q = (p + n * (.5f * cell) - Point3f(meta(0), meta(1), meta(2))) / cell;
            Vector3f dims(meta(4), meta(5), meta(6));
            Mask in = active && dr::all(q >= 0.f && q < dims);
            Vector3u i(dr::floor2int<UInt32>(dr::clip(q.x(), 0.f, dims.x() - 1.f)), dr::floor2int<UInt32>(dr::clip(q.y(), 0.f, dims.y() - 1.f)),
                       dr::floor2int<UInt32>(dr::clip(q.z(), 0.f, dims.z() - 1.f)));
            Vector3f a = dr::abs(n);
            UInt32 axis = dr::select(a.x() >= a.y() && a.x() >= a.z(), UInt32(0u), dr::select(a.y() >= a.z(), UInt32(1u), UInt32(2u)));
            Float along = dr::select(axis == 0u, n.x(), dr::select(axis == 1u, n.y(), n.z()));
            UInt32 slot = (((i.z() * UInt32(dims.y()) + i.y()) * UInt32(dims.x()) + i.x()) * 6u + axis * 2u + dr::select(along < 0.f, UInt32(1u), UInt32(0u))) * 4u;
            for (size_t c = 0; c < dr::size_v<UnpolarizedSpectrum>; ++c)
                e[c] = dr::gather<Float>(m_cache_tab, slot + (uint32_t) std::min<size_t>(c, 3), in);
            return { e, in };
        }
    }

    /// far_albedo: the hit shape's albedo from albedo_tab (0.5 grey where the table has none)
    UnpolarizedSpectrum shape_albedo(const ShapePtr &shape, Mask active) const {
        if constexpr (!dr::is_jit_v<Float>) {
            (void) shape; (void) active;
            return UnpolarizedSpectrum(.5f);
        } else {
            UInt32 id = dr::reinterpret_array<UInt32>(shape);
            Mask ok = active && (id != 0u) && (id * 4u + 3u < (uint32_t) dr::width(m_albedo_tab));
            UnpolarizedSpectrum a;
            for (size_t c = 0; c < dr::size_v<UnpolarizedSpectrum>; ++c)
                a[c] = dr::gather<Float>(m_albedo_tab, id * 4u + (uint32_t) std::min<size_t>(c, 3), ok);
            return dr::select(ok, a, UnpolarizedSpectrum(.5f));
        }
    }

    /// The value of a BSDF or an emitter as a path of type ``S`` carries it (the whole Mueller matrix, or its (0, 0) entry)
    template <typename S> S lift(const Spectrum &x) const {
        if constexpr (std::is_same_v<S, Spectrum>)
            return x;
        else
            return unpolarized_spectrum(x);
    }

    /// A BSDF value in the world frame, for a path of type ``S`` (a Mueller matrix rotated to the world's Stokes basis)
    template <typename S> S world_bsdf(const SurfaceInteraction3f &si, const Spectrum &x, const Vector3f &wo_local) const {
        if constexpr (std::is_same_v<S, Spectrum>)
            return si.to_world_mueller(x, wo_local, si.wi);
        else
            return unpolarized_spectrum(x);
    }

    /// analyzer_common: a copy of the sampler whose rays draw what the same sample of their 2 x 2 block's top left pixel draws
    ref<Sampler> common_numbers(Sampler *sampler, uint32_t rays) const {
        ref<Sampler> copy = sampler->clone();
        if constexpr (dr::is_jit_v<Float>) {
            UInt32 i = dr::arange<UInt32>(rays), pixel = i / m_analyzer_spp, y = pixel / m_analyzer_width, x = pixel - y * m_analyzer_width,
                   from = ((y & ~1u) * m_analyzer_width + (x & ~1u)) * m_analyzer_spp + (i - pixel * m_analyzer_spp);
            struct Payload { uint32_t from, mask, rays; std::vector<uint32_t> made; };
            Mask all = true;
            Payload payload{ from.index(), all.index(), rays, {} };
            copy->traverse_1_cb_rw(&payload, [](void *p, uint64_t index, const char *, const char *) -> uint64_t {
                Payload &q = *(Payload *) p;
                if (jit_var_size((uint32_t) index) != q.rays)   // (a number for all rays: kept)
                    return index;
                q.made.push_back(jit_var_gather((uint32_t) index, q.from, q.mask));
                return q.made.back();
            });
            for (uint32_t index : payload.made)   // (the sampler has taken references of its own)
                jit_var_dec_ref(index);
        }
        return copy;
    }

    /// stokes_rows: N rows of a Mueller matrix, each entry R, G, B (and near-infrared), and what light gives each of them
    template <size_t N> using Rows = dr::Array<dr::Array<UnpolarizedSpectrum, 4>, N>;
    template <size_t N> using Seen = dr::Array<UnpolarizedSpectrum, N>;
    template <typename T> static constexpr bool is_rows_v = !std::is_same_v<T, Spectrum> && !std::is_same_v<T, UnpolarizedSpectrum>;

    template <size_t N> Rows<N> identity_rows() const {
        Rows<N> t;
        for (size_t i = 0; i < N; ++i)
            for (size_t j = 0; j < 4; ++j)
                t[i][j] = UnpolarizedSpectrum(i == j ? 1.f : 0.f);
        return t;
    }

    template <size_t N>
    std::pair<Spectrum, Bool> sample_rows(const Scene *scene, Sampler *sampler, const RayDifferential3f &ray, const Medium *medium,
                                          Float *aovs, Bool active, const Rows<N> &first) const {
        Spectrum value = 0.f;
        Bool valid;
        Seen<N> seen;
        if (m_polar_first) {
            Handover h;
            std::tie(seen, valid) = sample_impl<Spectrum, Rows<N>, Seen<N>>(scene, sampler, ray, medium, aovs, active, nullptr, &h, &first);
            auto [rest, valid_rest] = sample_impl<UnpolarizedSpectrum>(scene, sampler, ray, medium, aovs, h.active, &h, nullptr);
            for (size_t i = 0; i < N; ++i)
                seen[i] += dr::select(h.active, h.stokes[i] * rest, 0.f);
            valid |= valid_rest;
        } else {
            std::tie(seen, valid) = sample_impl<Spectrum, Rows<N>, Seen<N>>(scene, sampler, ray, medium, aovs, active, nullptr, nullptr, &first);
        }
        for (size_t i = 0; i < N; ++i)
            value.entry(i, 0) = seen[i];
        return { value, valid };
    }

    /// A path's throughput ``t`` through one more surface
    template <typename T, typename S> T through(const T &t, const S &m) const {
        if constexpr (is_rows_v<T>) {
            T out;
            for (size_t i = 0; i < dr::size_v<T>; ++i)
                for (size_t j = 0; j < 4; ++j)
                    out[i][j] = t[i][0] * m.entry(0, j) + t[i][1] * m.entry(1, j) + t[i][2] * m.entry(2, j) + t[i][3] * m.entry(3, j);
            return out;
        } else
            return t * m;
    }

    /// ``c`` plus the light ``light`` (unpolarized at its source: the first column) seen through ``t``
    template <typename R, typename T, typename S> R seen_light(const T &t, const S &light, const R &c) const {
        if constexpr (is_rows_v<T>) {
            R out = c;
            for (size_t i = 0; i < dr::size_v<T>; ++i)
                out[i] += t[i][0] * light.entry(0, 0) + t[i][1] * light.entry(1, 0) + t[i][2] * light.entry(2, 0) + t[i][3] * light.entry(3, 0);
            return out;
        } else
            return spec_fma(t, light, c);
    }

    /// The throughput's intensity: what roulette goes by. A polarizer's row is half of it
    template <typename T> UnpolarizedSpectrum intensity(const T &t) const {
        if constexpr (is_rows_v<T>)
            return dr::size_v<T> == 1 ? UnpolarizedSpectrum(2.f * t[0][0]) : t[0][0];
        else
            return unpolarized_spectrum(t);
    }

    /// polar_first: a path after its first rough vertex, its next surface found. ``stokes``: what unpolarized light of intensity 1 at the
    /// end of the path becomes at the camera (the first column of its Mueller matrix), over ``throughput``, that matrix's (0, 0) entry
    struct Handover {
        Ray3f ray;
        PreliminaryIntersection3f pi;
        UnpolarizedSpectrum throughput;
        dr::Array<UnpolarizedSpectrum, 4> stokes;
        Float eta, prev_bsdf_pdf, primary_dist, fair;
        UInt32 depth;
        Interaction3f prev_si;
        Bool valid_ray, prev_bsdf_delta, prev_nondiffuse, rough_seen, prev_caustic, glass_chain, active;
    };

    /// ``from``: go on with this path (polar_first); ``to``: stop after the first rough vertex and leave the path there
    /// ``Carried``: what a path carries, ``Gathered``: what it has seen (stokes_rows: rows, starting as ``first``); otherwise ``S`` both
    template <typename S, typename Carried = S, typename Gathered = S>
    std::pair<Gathered, Bool> sample_impl(const Scene *scene,
                                   Sampler *sampler,
                                   const RayDifferential3f &ray_,
                                   const Medium * /* medium */,
                                   Float *aovs,
                                   Bool active,
                                   const Handover *from = nullptr,
                                   Handover *to = nullptr,
                                   const Carried *first = nullptr) const {
        MI_MASKED_FUNCTION(ProfilerPhase::SamplingIntegratorSample, active);

        if (unlikely(!m_runtime && m_max_depth == 0))
            return { dr::zeros<Gathered>(), false };

        // --------------------- Configure loop state ----------------------

        Ray3f ray                     = Ray3f(ray_);
        Carried throughput                  = dr::zeros<Carried>();
        if constexpr (is_rows_v<Carried>)
            throughput = *first;
        else
            throughput = Carried(1.f);
        Gathered result                      = dr::zeros<Gathered>();
        Float eta                     = 1.f;
        PreliminaryIntersection3f pi  = dr::zeros<PreliminaryIntersection3f>();
        UInt32 depth                  = 0;

        // Camera-assist shapes (see 'assist'): a few scalar compares per call
        std::vector<const Shape *> assist_shapes;
        const Emitter *assist_emitter = nullptr;
        if (m_assist_mode != AssistMode::All) {
            for (const auto &shape : scene->shapes()) {
                if (!string::starts_with(shape->id(), m_assist))
                    continue;
                assist_shapes.push_back(shape.get());
                if (shape->emitter())
                    assist_emitter = shape->emitter();
            }
            if ((m_assist_mode == AssistMode::Only || m_assist_mode == AssistMode::Split) && !assist_emitter)
                Throw("path_nocaustics: no emitter on a shape whose id starts with \"%s\"", m_assist);
        }

        auto is_assist = [&assist_shapes](const ShapePtr &shape) {
            Mask hit = false;
            for (const Shape *s : assist_shapes)
                hit |= (shape == ShapePtr(s));
            return hit;
        };

        // 'exclude': continue the ray through assist shapes as if they were absent (no bounce is counted).
        // Each one is flat, so a ray crosses it at most once.
        auto skip_assist = [&](Ray3f &ray, PreliminaryIntersection3f &pi, Mask active) {
            for (size_t i = 0; i < assist_shapes.size(); ++i) {
                Mask hit = active && pi.is_valid() && is_assist(pi.shape);
                if (dr::none_or<false>(hit))
                    break;
                SurfaceInteraction3f si = pi.compute_surface_interaction(ray, +RayFlags::Minimal, hit);
                Ray3f next = si.spawn_ray(ray.d);
                PreliminaryIntersection3f pi_next =
                    scene->ray_intersect_preliminary(next, false, false, 0, 0, hit);
                dr::masked(ray, hit) = next;
                dr::masked(pi, hit) = pi_next;
            }
        };

        /* 'split': light from the assist emitter reached by a ray (a BSDF sample, or a camera-side specular chain:
           the flash seen in a mirror), as 'only' counts it (its own pdf for MIS; dropped through a near-specular
           bounce after a rough one, whatever 'caustics' says), then the ray goes on through the shape as
           'exclude' has it. Called right after each intersection, before the loop state moves on. */
        auto assist_hits = [&](Ray3f &ray, PreliminaryIntersection3f &pi, Gathered &result, const Carried &throughput,
                               const Interaction3f &prev_si, Float prev_bsdf_pdf, Bool prev_bsdf_delta,
                               Bool prev_caustic, Mask active) {
            for (size_t i = 0; i < assist_shapes.size(); ++i) {
                Mask hit = active && pi.is_valid() && is_assist(pi.shape);
                if (dr::none_or<false>(hit))
                    break;
                SurfaceInteraction3f si = pi.compute_surface_interaction(ray, +RayFlags::All, hit);
                DirectionSample3f ds(scene, si, prev_si);
                Float em_pdf = dr::select(prev_bsdf_delta, 0.f,
                                          assist_emitter->pdf_direction(prev_si, ds, hit && !prev_bsdf_delta));
                Mask counted = hit && (si.emitter(scene) == EmitterPtr(assist_emitter)) &&
                               (prev_bsdf_pdf > 0.f) && !prev_caustic;
                S light = lift<S>(assist_emitter->eval(si, counted)) * mis_weight(prev_bsdf_pdf, em_pdf);
                dr::masked(result, counted) = seen_light<Gathered>(throughput, light, result);
                Ray3f next = si.spawn_ray(ray.d);
                PreliminaryIntersection3f pi_next =
                    scene->ray_intersect_preliminary(next, false, false, 0, 0, hit);
                dr::masked(ray, hit) = next;
                dr::masked(pi, hit) = pi_next;
            }
        };

        /* 'hidden': a light that is only a light, as Blender's camera visibility off, and not an object in the
           room. Camera rays go on through these shapes (at most two along a ray: a megakernel takes every step).
           A later ray (a bounce) goes on through the back of one: its emission is one-sided and the shape stays
           out of the way of what lies behind it (a ceiling patch above a softbox kept in its shadow: a dark blob).
           Shadow rays ignore them as well (``shadow_blocked``). Hitting the front still counts the emission. */
        std::vector<const Shape *> hidden_shapes, spec_shapes;  // spec_shapes (hidden_specular) are in both
        std::vector<const Shape *> pass_shapes, gobo_shapes;    // shadow_pass; hidden_shadow (hidden as well)
        for (const auto &shape : scene->shapes()) {
            bool spec = !m_hidden_spec.empty() && string::starts_with(shape->id(), m_hidden_spec);
            if (spec || (!m_hidden.empty() && string::starts_with(shape->id(), m_hidden)))
                hidden_shapes.push_back(shape.get());
            if (spec)
                spec_shapes.push_back(shape.get());
            if (!m_shadow_pass.empty() && string::starts_with(shape->id(), m_shadow_pass))
                pass_shapes.push_back(shape.get());
            if (!m_hidden_shadow.empty() && string::starts_with(shape->id(), m_hidden_shadow))
                gobo_shapes.push_back(shape.get());
        }
        /* With ``hidden_tab`` (the server's: shape registry id -> 1 hidden, 2 hidden_specular too) the test is a lookup;
           the comparisons below wrote every hidden shape's registry id into the kernel, and those ids follow the order
           the scene's shapes were created in (a parallel load): the kernel's code, so its hash, changed from run to run
           and the compiled-kernel caches never hit (PH33: 6 s, with procedural textures 16 s, every first frame). */
        bool use_tab = dr::is_jit_v<Float> && dr::width(m_hidden_tab) > 0;
        auto tab_bits = [this](const ShapePtr &shape) -> UInt32 {
            if constexpr (dr::is_jit_v<Float>) {
                UInt32 id = dr::reinterpret_array<UInt32>(shape);
                return dr::gather<UInt32>(m_hidden_tab, id, (id != 0u) && (id < (uint32_t) dr::width(m_hidden_tab)));
            } else {
                (void) shape;
                return UInt32(0);
            }
        };
        auto is_spec_hidden = [&spec_shapes, use_tab, &tab_bits](const ShapePtr &shape) {
            if (use_tab)
                return Mask((tab_bits(shape) & 2u) != 0u);
            Mask hit = false;
            for (const Shape *s : spec_shapes)
                hit |= (shape == ShapePtr(s));
            return hit;
        };
        auto is_hidden = [&hidden_shapes, use_tab, &tab_bits](const ShapePtr &shape) {
            if (use_tab)
                return Mask((tab_bits(shape) & 1u) != 0u);
            Mask hit = false;
            for (const Shape *s : hidden_shapes)
                hit |= (shape == ShapePtr(s));
            return hit;
        };
        /* What a shadow ray goes through: hidden shapes but those that cast shadows (hidden_shadow), and shadow_pass ones */
        auto is_shadow_skip = [&hidden_shapes, &pass_shapes, &gobo_shapes, use_tab, &tab_bits](const ShapePtr &shape) {
            if (use_tab) {
                UInt32 b = tab_bits(shape);
                return Mask(((b & 1u) != 0u && (b & 8u) == 0u) || (b & 4u) != 0u);
            }
            Mask hid = false, gobo = false, pass = false;
            for (const Shape *s : hidden_shapes)
                hid |= (shape == ShapePtr(s));
            for (const Shape *s : gobo_shapes)
                gobo |= (shape == ShapePtr(s));
            for (const Shape *s : pass_shapes)
                pass |= (shape == ShapePtr(s));
            return (hid && !gobo) || pass;
        };
        /* ``nondiffuse``: lanes whose last bounce was not diffuse; hidden_specular shapes are skipped there from the
           front as well (a ray from the camera is such a lane too: it has no bounce). */
        auto skip_hidden = [&](Ray3f &ray, PreliminaryIntersection3f &pi, Mask active, bool back_only,
                               Mask nondiffuse) {
            for (size_t i = 0; i < std::min(hidden_shapes.size(), (size_t) 2); ++i) {
                Mask hit = active && pi.is_valid() && is_hidden(pi.shape);
                if (dr::none_or<false>(hit))
                    break;
                SurfaceInteraction3f si = pi.compute_surface_interaction(ray, +RayFlags::Minimal, hit);
                if (back_only) {
                    Mask spec_front = nondiffuse && !spec_shapes.empty() && is_spec_hidden(pi.shape);
                    hit &= (dr::dot(si.n, ray.d) > 0.f) || spec_front;
                }
                if (dr::none_or<false>(hit))
                    break;
                Ray3f next = si.spawn_ray(ray.d);
                PreliminaryIntersection3f pi_next =
                    scene->ray_intersect_preliminary(next, false, false, 0, 0, hit);
                dr::masked(ray, hit) = next;
                dr::masked(pi, hit) = pi_next;
            }
        };
        /* A shadow ray's blockers other than hidden shapes: the segment from ``si`` to the emitter sample, stepped
           through the hidden shapes it meets (three at most; one still in the way then blocks). */
        auto shadow_blocked = [&](const SurfaceInteraction3f &si, const DirectionSample3f &ds, Mask active) {
            Ray3f sray = si.spawn_ray_to(ds.p);
            Mask blocked = scene->ray_test(sray, active);
            Mask pending = blocked && active;
            for (int k = 0; k < 3 && dr::any_or<true>(pending); ++k) {
                PreliminaryIntersection3f pi = scene->ray_intersect_preliminary(sray, false, false, 0, 0, pending);
                Mask hid = pending && pi.is_valid() && is_shadow_skip(pi.shape);
                if (dr::none_or<false>(hid))
                    break;
                SurfaceInteraction3f hsi = pi.compute_surface_interaction(sray, +RayFlags::Minimal, hid);
                Ray3f next = hsi.spawn_ray_to(ds.p);
                dr::masked(sray, hid) = next;
                Mask still = scene->ray_test(sray, hid);
                dr::masked(blocked, hid) = still;
                pending = hid && still;
            }
            return blocked;
        };
        /* glass_nee: a light sample's shadow ray stepped through thin glass and hidden shapes (six surfaces at most):
           (blocked, transmission from the light to the shading point, went through glass). A symbolic loop: traced once. */
        auto glass_shadow = [&](const SurfaceInteraction3f &si, const DirectionSample3f &ds, Mask active) {
            Mask glass_on = !m_glass_nee ? Mask(false) : m_runtime ? Mask(m_rt_glass != 0u) : Mask(true);
            // a directional light keeps being stopped by glass: no BSDF sample finds it there either, so letting it in would
            // add light (sunlight behind panes), where the lamps' light only changes hands
            glass_on &= !ds.delta;
            Ray3f sray = si.spawn_ray_to(ds.p);
            S T(1.f);
            Mask blocked = false, through = false, done = !active;
            UInt32 k = dr::zeros<UInt32>(dr::width(si.p));
            std::tie(sray, T, blocked, through, done, k) = dr::while_loop(
                std::make_tuple(sray, T, blocked, through, done, k),
                [](const Ray3f &, const S &, const Mask &, const Mask &, const Mask &done, const UInt32 &k) {
                    return !done && (k < 8u);
                },
                [&](Ray3f &sray, S &T, Mask &blocked, Mask &through, Mask &done, UInt32 &k) {
                    PreliminaryIntersection3f pi = scene->ray_intersect_preliminary(sray, false, false, 0, 0, true);
                    Mask hit = pi.is_valid();
                    SurfaceInteraction3f hsi = pi.compute_surface_interaction(sray, +RayFlags::All, hit);
                    Mask hid = hit && is_shadow_skip(pi.shape);
                    BSDFPtr hb = hsi.bsdf(RayDifferential3f(sray));
                    UInt32 fl = hb->flags(hit && !hid);
                    // an alpha cutout: its null transmission (0 where opaque: stopped)
                    Mask nul = hit && !hid && has_flag(fl, BSDFFlags::Null);
                    UnpolarizedSpectrum tn = 0.f;
                    if (dr::any_or<true>(nul))
                        tn = unpolarized_spectrum(hb->eval_null_transmission(hsi, nul));
                    Mask opaque = nul && dr::all(tn <= 0.f);
                    dr::masked(T, nul && !opaque) = T * unpolarized_as<S>(tn);
                    Mask glass = hit && !hid && !nul && glass_on && has_flag(fl, BSDFFlags::DeltaTransmission) &&
                                 !has_flag(fl, BSDFFlags::Smooth);
                    Mask stop = hit && !hid && !glass && (!nul || opaque);
                    if (m_glass_nee)
                        dr::masked(T, glass) = T * glass_transmission<S>(hsi, sray.d) * unpolarized_as<S>(glass_tint(hsi, hb, glass));
                    through |= glass;
                    blocked |= stop;
                    done |= !hit || stop;
                    dr::masked(sray, hit && !stop) = hsi.spawn_ray_to(ds.p);
                    k += 1u;
                },
                "path_nocaustics_glass_shadow");
            blocked |= !done;   // still surfaces in the way after eight: blocked
            return std::make_tuple(blocked, T, through);
        };

        // If m_hide_emitters == false, the environment emitter will be visible
        // ('only' ignores every emitter but the assist one, the environment included)
        Mask valid_ray = !m_hide_emitters && (scene->environment() != nullptr) &&
                         (m_assist_mode != AssistMode::Only);

        // Variables caching information from the previous bounce
        Interaction3f prev_si         = dr::zeros<Interaction3f>();
        Float         prev_bsdf_pdf   = 1.f;
        Bool          prev_bsdf_delta = true;
        BSDFContext   bsdf_ctx;

        /* Set up a Dr.Jit loop. This optimizes away to a normal loop in scalar
           mode, and it generates either a megakernel (default) or
           wavefront-style renderer in JIT variants. This can be controlled by
           passing the '-W' command line flag to the mitsuba binary or
           enabling/disabling the JitFlag.LoopRecord bit in Dr.Jit.
        */
        struct LoopState {
            Ray3f ray;
            PreliminaryIntersection3f pi;
            Carried throughput;
            Gathered result;
            Float eta;
            UInt32 depth;
            Mask valid_ray;
            Interaction3f prev_si;
            Float prev_bsdf_pdf;
            Bool prev_bsdf_delta;
            Bool prev_nondiffuse;
            Bool rough_seen;
            UInt32 rough_n;     // light_cache: the rough surfaces left so far
            Bool prev_caustic;
            Bool glass_chain;   // glass_nee: glass transmissions only since the last rough bounce
            Bool settled;       // polar_first: a vertex that takes polarization away has been passed
            Float primary_dist; // far_albedo: the path's length to its first rough vertex
            Float fair;         // glass_split: the weight its choices have put on the path
            Float dist;         // phasor_freqs: the path's length to its last vertex
            Point3f pos;        // phasor_freqs: that vertex (the ray's origin at first)
            dr::Array<Float, 9> ph;   // phasor_freqs: Re, Im per frequency, and the total
            Bool active;
            Sampler* sampler;

            DRJIT_STRUCT(LoopState, ray, pi, throughput, result, eta, depth, \
                valid_ray, prev_si, prev_bsdf_pdf, prev_bsdf_delta,
                prev_nondiffuse, rough_seen, rough_n, prev_caustic, glass_chain, settled, primary_dist, fair, dist, pos, ph, active, sampler)
        } ls = {
            ray,
            pi,
            throughput,
            result,
            eta,
            depth,
            valid_ray,
            prev_si,
            prev_bsdf_pdf,
            prev_bsdf_delta,
            /* prev_nondiffuse = */ Bool(false),
            /* rough_seen   = */ Bool(false),
            /* rough_n      = */ UInt32(0u),
            /* prev_caustic = */ Bool(false),
            /* glass_chain  = */ Bool(false),
            /* settled      = */ Bool(false),
            /* primary_dist = */ Float(0.f),
            /* fair = */ Float(1.f),
            /* dist = */ Float(0.f),
            /* pos = */ ray.o,
            /* ph = */ dr::zeros<dr::Array<Float, 9>>(),
            active,
            sampler
        };

        if constexpr (std::is_same_v<S, UnpolarizedSpectrum>) {
            if (from) {
                ls.ray = from->ray;                          ls.pi = from->pi;
                ls.throughput = from->throughput;            ls.eta = from->eta;
                ls.depth = from->depth;                      ls.valid_ray = from->valid_ray;
                ls.prev_si = from->prev_si;                  ls.prev_bsdf_pdf = from->prev_bsdf_pdf;
                ls.prev_bsdf_delta = from->prev_bsdf_delta;  ls.prev_nondiffuse = from->prev_nondiffuse;
                ls.rough_seen = from->rough_seen;            ls.prev_caustic = from->prev_caustic;
                ls.glass_chain = from->glass_chain;          ls.primary_dist = from->primary_dist;
                ls.fair = from->fair;
                ls.rough_n = dr::select(from->rough_seen, UInt32(1u), UInt32(0u));
            }
        }

        // First bounce is usually coherent - don't reorder threads
        if (!from)
            ls.pi = scene->ray_intersect_preliminary(ls.ray,
                                                     /* coherent = */ true,
                                                     /* reorder = */ false,
                                                     /* reorder_hint = */ 0,
                                                     /* reorder_hint_bits = */ 0,
                                                     ls.active);
        if (from)
            ;   // its surface is found, the shapes before it are dealt with
        else if (!hidden_shapes.empty())
            skip_hidden(ls.ray, ls.pi, ls.active, false, Mask(true));
        if (from)
            ;
        else if (m_assist_mode == AssistMode::Exclude)
            skip_assist(ls.ray, ls.pi, ls.active);
        else if (m_assist_mode == AssistMode::Split)
            assist_hits(ls.ray, ls.pi, ls.result, ls.throughput, ls.prev_si, ls.prev_bsdf_pdf, ls.prev_bsdf_delta,
                        ls.prev_caustic, ls.active);

        // ---------------------- Hide area emitters ----------------------

        /* dr::any_or() checks for active entries in the provided boolean
           array. JIT/Megakernel modes can't do this test efficiently as
           each Monte Carlo sample runs independently. In this case,
           dr::any_or<..>() returns the template argument (true) which means
           that the 'if' statement is always conservatively taken. */

        if (!from && m_hide_emitters && dr::any_or<true>(ls.depth == 0u)) {
            // Did we hit an area emitter? If so, skip all area emitters along this ray
            Mask skip_emitters = ls.pi.is_valid() &&
                                 (ls.pi.shape->emitter() != nullptr) &&
                                 ls.active;

            if (dr::any_or<true>(skip_emitters)) {
                SurfaceInteraction3f si = ls.pi.compute_surface_interaction(
                    ls.ray, +RayFlags::Minimal, skip_emitters);
                Ray3f ray = si.spawn_ray(ls.ray.d);
                PreliminaryIntersection3f pi_after_skip =
                    Base::skip_area_emitters(scene, ray, true, skip_emitters);
                dr::masked(ls.pi, skip_emitters) = pi_after_skip;
            }
        }

        dr::tie(ls) = dr::while_loop(dr::make_tuple(ls),
            [stop = to != nullptr](const LoopState& ls) { return stop ? Bool(ls.active && !ls.settled) : ls.active; },
            [this, scene, bsdf_ctx, assist_emitter, to, &hidden_shapes, &shadow_blocked, &glass_shadow, &pass_shapes,
             &is_hidden, &is_assist, &is_spec_hidden, &spec_shapes, &assist_shapes](LoopState& ls) {

            /* dr::while_loop implicitly masks all code in the loop using the
               'active' flag, so there is no need to pass it to every function */

            // Fill out all information of the interaction
            SurfaceInteraction3f si =
                ls.pi.compute_surface_interaction(ls.ray, +RayFlags::All);

            if (!m_phasor_w.empty()) {
                Mask on = si.is_valid();
                ls.dist += dr::select(on, dr::norm(si.p - ls.pos), 0.f);
                dr::masked(ls.pos, on) = si.p;
            }

            // ---------------------- Direct emission ----------------------

            if (dr::any_or<true>(si.emitter(scene) != nullptr)) {
                DirectionSample3f ds(scene, si, ls.prev_si);
                Float em_pdf = 0.f;

                // 'only': the assist emitter alone counts, with its own pdf (no emitter-selection pmf)
                Mask counted = true;
                if (m_assist_mode == AssistMode::Only)
                    counted = ds.emitter == EmitterPtr(assist_emitter);

                if (dr::any_or<true>(!ls.prev_bsdf_delta)) {
                    if (m_assist_mode == AssistMode::Only)
                        em_pdf = assist_emitter->pdf_direction(ls.prev_si, ds,
                                                               !ls.prev_bsdf_delta && counted);
                    else if (m_grid_on)
                        em_pdf = ds.emitter->pdf_direction(ls.prev_si, ds, !ls.prev_bsdf_delta) *
                                 grid_pmf(ls.prev_si.p, ds.emitter, !ls.prev_bsdf_delta);
                    else
                        em_pdf = scene->pdf_emitter_direction(ls.prev_si, ds,
                                                              !ls.prev_bsdf_delta);
                }

                // Compute MIS weight for emitter sample from previous bounce
                Float mis_bsdf = mis_weight(ls.prev_bsdf_pdf, em_pdf);

                // Accumulate, being careful with polarization (see spec_fma)
                // Reached through a near-specular bounce after a rough one: a caustic.
                Mask hit_active = (ls.prev_bsdf_pdf > 0.f) && counted;
                if (m_runtime)
                    hit_active &= (m_rt_caustics != 0u) || !ls.prev_caustic;
                else if (!m_caustics)
                    hit_active &= !ls.prev_caustic;
                // glass_nee: light reached through glass alone after a rough bounce is the light samples' now
                if (m_glass_nee)
                    hit_active &= !(ls.glass_chain && (m_runtime ? Mask(m_rt_glass != 0u) : Mask(true)));
                // the environment: daylight's near-infrared share in the near-infrared lane (RGBN) or slot
                if (m_cache_fill)
                    hit_active &= ls.depth > 0u;
                Float ph0 = m_phasor_w.empty() ? Float(0.f) : phasor_scalar(ls.result);
                ls.result += clamp_indirect(seen_light<Gathered>(
                    ls.throughput,
                    sky_nir(lift<S>(ds.emitter->eval(si, hit_active)) * mis_bsdf, !si.is_valid(), ls.ray.time),
                    dr::zeros<Gathered>()), ls.depth > 0u);
                if (!m_phasor_w.empty())
                    phasor_add(ls.ph, phasor_scalar(ls.result) - ph0, ls.dist, si.is_valid());
            }

            // Continue tracing the path at this point?
            Bool active_next = (m_runtime ? Bool(ls.depth + 1 < m_rt_max_depth) : Bool(ls.depth + 1 < m_max_depth))
                               && si.is_valid();

            if (dr::none_or<false>(active_next)) {
                ls.active = active_next;
                ls.valid_ray |= (si.emitter(scene) != nullptr) && !m_hide_emitters;
                return; // early exit for scalar mode
            }

            BSDFPtr bsdf = si.bsdf(ls.ray);

            // far_albedo: this vertex's BSDF left out (a diffuse bounce with the shape's albedo) for a far pixel's later
            // vertices; its lanes call no BSDF (a null pointer)
            Mask approx = false;
            UnpolarizedSpectrum albedo(0.f);
            Mask cached = false;   // light_cache: the path ends here, the lights' light taken from the table
            if (m_far_albedo) {
                // the path's first rough vertex is what the pixel shows (through glass or a mirror too): its distance
                // along the path (summed over the glass and mirror segments before it) chooses, and it is exact
                dr::masked(ls.primary_dist, !ls.rough_seen) = ls.primary_dist + si.t;
                Float u_far = ls.sampler->next_1d();
                Mask on = ls.rough_seen && si.is_valid() && (m_runtime ? Mask(m_rt_far_on != 0u) : Mask(true));
                Float near = m_runtime ? m_rt_far_near : Float(1.f), far = m_runtime ? m_rt_far_far : Float(10.f);
                Float p_exact = dr::clip((far - ls.primary_dist) / dr::maximum(far - near, 1e-4f), 0.f, 1.f);
                approx = on && (u_far >= p_exact);
                // only materials with a diffuse part and no transmission or delta lobe: glass stays glass (a shop
                // window turned into a grey wall), metal stays metal (flags only: no texture evaluated)
                UInt32 fl = bsdf->flags(approx);
                approx &= has_flag(fl, BSDFFlags::DiffuseReflection) && !has_flag(fl, BSDFFlags::Transmission) &&
                          !has_flag(fl, BSDFFlags::Delta) && !has_flag(fl, BSDFFlags::Null);   // Null: a cut-out (grating)
                if (m_cache_fill)
                    approx |= ls.depth == 0u && si.is_valid();
                UnpolarizedSpectrum cache_e(0.f);
                bool cache_on = dr::is_jit_v<Float> && m_cache && !m_cache_fill && dr::width(m_cache_tab) >= 24;
                if (cache_on) {
                    // any surface with a rough lobe; glass and cut-outs are gone through (what is behind them counts anew)
                    cached = active_next && (m_rt_cache != 0u) && (ls.rough_n >= m_rt_cache);
                    UInt32 fc = bsdf->flags(cached);
                    cached &= has_flag(fc, BSDFFlags::Smooth) && !has_flag(fc, BSDFFlags::DeltaTransmission) && !has_flag(fc, BSDFFlags::Null);
                    auto [e, in] = light_cache(si.p, Vector3f(si.sh_frame.n) * dr::mulsign(Float(1.f), Frame3f::cos_theta(si.wi)), cached);
                    cached &= in;
                    approx |= cached;
                    cache_e = e;
                }
                albedo = shape_albedo(si.shape, approx);
                if (cache_on)
                    ls.result[cached] = ls.result + clamp_indirect(seen_light<Gathered>(
                        ls.throughput, unpolarized_as<S>(albedo * cache_e), dr::zeros<Gathered>()), Mask(true));
                if (m_cache_fill)
                    dr::masked(albedo, ls.depth == 0u) = UnpolarizedSpectrum(1.f);
                bsdf = dr::select(approx, BSDFPtr(nullptr), bsdf);
            }

            // ---------------------- Emitter sampling ----------------------

            // Perform emitter sampling?
            Mask active_em = active_next && !cached && (approx || has_flag(bsdf->flags(), BSDFFlags::Smooth));

            DirectionSample3f ds = dr::zeros<DirectionSample3f>();
            S em_weight = dr::zeros<S>();
            Vector3f wo = dr::zeros<Vector3f>();
            Mask glass_through = false;   // glass_nee: this light sample went through glass (no BSDF sample competes)

            if (dr::any_or<true>(active_em)) {
                // Sample the emitter
                if (m_assist_mode == AssistMode::Only) {
                    // as Scene::sample_emitter_direction would with the assist emitter as its only one
                    auto [ds_a, w_a] = assist_emitter->sample_direction(si, ls.sampler->next_2d(), active_em);
                    ds = ds_a;
                    em_weight = lift<S>(w_a);
                    active_em &= (ds.pdf != 0.f);
                    if (dr::any_or<true>(active_em)) {
                        // hidden shapes (a .blend's lights with camera visibility off) do not block the flash either: a plain
                        // ray_test drew their shadow into the flash's picture (PH64: a tilted window-daylight panel)
                        Mask occluded = (hidden_shapes.empty() && pass_shapes.empty())
                            ? scene->ray_test(si.spawn_ray_to(ds.p), active_em) : shadow_blocked(si, ds, active_em);
                        dr::masked(em_weight, occluded) = 0.f;
                        dr::masked(ds.pdf, occluded) = 0.f;
                    }
                } else {
                    // with hidden shapes in the scene the visibility test is ours (shadow_blocked)
                    bool shadow_loop = m_glass_nee || m_shadow_loop;
                    bool own_test = hidden_shapes.empty() && pass_shapes.empty() && !shadow_loop;   // else below
                    auto [ds_s, w_s] = !m_grid_on
                        ? scene->sample_emitter_direction(si, ls.sampler->next_2d(), own_test, active_em)
                        : m_ris ? grid_sample_emitter_ris(scene, si, ls.sampler, own_test, active_em)
                                : grid_sample_emitter(scene, si, ls.sampler->next_2d(), own_test, active_em);
                    ds = ds_s;
                    em_weight = lift<S>(w_s);
                    if (m_assist_mode == AssistMode::Exclude || m_assist_mode == AssistMode::Split)
                        active_em &= ds.emitter != EmitterPtr(assist_emitter);
                    if (shadow_loop) {
                        Mask sampled = active_em && (ds.pdf != 0.f);
                        if (dr::any_or<true>(sampled)) {
                            auto [occluded, T, through] = glass_shadow(si, ds, sampled);
                            dr::masked(em_weight, sampled) = T * em_weight;
                            dr::masked(em_weight, occluded) = 0.f;
                            dr::masked(ds.pdf, occluded) = 0.f;
                            glass_through = sampled && through && !occluded;
                        }
                    } else if (!hidden_shapes.empty() || !pass_shapes.empty()) {
                        Mask sampled = active_em && (ds.pdf != 0.f);
                        if (dr::any_or<true>(sampled)) {
                            Mask occluded = shadow_blocked(si, ds, sampled);
                            dr::masked(em_weight, occluded) = 0.f;
                            dr::masked(ds.pdf, occluded) = 0.f;
                        }
                    }
                    if ((m_runtime || m_sky_nir != 1.f) && scene->environment() != nullptr)
                        em_weight = sky_nir(em_weight, ds.emitter == EmitterPtr(scene->environment()), si.time);
                }
                active_em &= (ds.pdf != 0.f);

                /* Given the detached emitter sample, recompute its contribution
                   with AD to enable light source optimization. */
                if (dr::grad_enabled(si.p)) {
                    ds.d = dr::normalize(ds.p - si.p);
                    S em_val = lift<S>(scene->eval_emitter_direction(si, ds, active_em));
                    em_weight = dr::select(ds.pdf != 0, em_val / ds.pdf, 0);
                }

                wo = si.to_local(ds.d);
            }

            // ------ Evaluate BSDF * cos(theta) and sample direction -------

            Float sample_1 = ls.sampler->next_1d();
            Point2f sample_2 = ls.sampler->next_2d();

            // glass_split: the branch chosen here, the BSDF told so by a sample at either end of its range
            Float split = m_runtime ? m_rt_split : Float(m_glass_split);
            Mask pane = false, mirrored = false;
            if (m_runtime || m_glass_split > 0.f) {
                UInt32 fl = bsdf->flags();
                pane = (split > 0.f) && !ls.rough_seen && (ls.depth < 2u) && has_flag(fl, BSDFFlags::DeltaTransmission) &&
                       has_flag(fl, BSDFFlags::DeltaReflection) && !has_flag(fl, BSDFFlags::Smooth) && !has_flag(fl, BSDFFlags::Null);
                mirrored = sample_1 < split;
                dr::masked(sample_1, pane) = dr::select(mirrored, 0.f, dr::OneMinusEpsilon<Float>);
            }

            // secondary_lod: after the path's first vertex the BSDF sees a marked copy (cyclestex: fewer noise octaves)
            SurfaceInteraction3f si_b = si;
            if (m_secondary_lod) {
                Mask lod = (ls.depth > 0u) && (m_runtime ? Mask(m_rt_lod != 0u) : Mask(true));
                dr::masked(si_b.time, lod) = si.time + 1e4f;
            }
            auto [bsdf_val_m, bsdf_pdf, bsdf_sample, bsdf_weight_m]
                = bsdf->eval_pdf_sample(bsdf_ctx, si_b, wo, sample_1, sample_2);
            if (m_runtime || m_glass_split > 0.f) {
                // (its pdf is the branch's Fresnel share; 1: total reflection, taken either way)
                Float chance = dr::select(bsdf_sample.pdf > 1.f - 1e-6f, 1.f, dr::select(mirrored, split, 1.f - split)),
                      scale = bsdf_sample.pdf / chance;
                dr::masked(bsdf_weight_m, pane) = bsdf_weight_m * scale;
                dr::masked(bsdf_sample.pdf, pane) = chance;
                dr::masked(ls.fair, pane) = ls.fair * scale;
            }
            Float cos_far = 0.f;   // far_albedo: the light sample's cosine on the shading side
            if (m_far_albedo) {
                Float side = dr::mulsign(Float(1.f), Frame3f::cos_theta(si.wi));
                Vector3f wo_d = warp::square_to_cosine_hemisphere(sample_2);
                wo_d.z() *= side;
                dr::masked(bsdf_sample.wo, approx) = wo_d;
                dr::masked(bsdf_sample.pdf, approx) = dr::abs(wo_d.z()) * dr::InvPi<Float>;
                dr::masked(bsdf_sample.eta, approx) = 1.f;
                dr::masked(bsdf_sample.sampled_type, approx) = UInt32(+BSDFFlags::DiffuseReflection);
                dr::masked(bsdf_sample.sampled_component, approx) = UInt32(0);
                cos_far = dr::maximum(Frame3f::cos_theta(wo) * side, 0.f);
                dr::masked(bsdf_pdf, approx) = cos_far * dr::InvPi<Float>;
            }

            // ------ portal: some of the next directions aimed at the windows (one-sample MIS with the BSDF) ------
            Float pdf_class = bsdf_sample.pdf;   // the BSDF's own pdf: what tells a near-specular bounce (below)
            Float bsdf_pdf_mis = bsdf_pdf;       // the light sample's MIS: the pdf of the mixture
            if constexpr (dr::is_jit_v<Float>) if (dr::width(m_portal_tab) >= 9) {
                Float frac = m_runtime ? m_rt_portal : Float(m_portal);
                Mask portal_on = active_next && (frac > 0.f) && !has_flag(bsdf->flags(), BSDFFlags::Delta);
                if (m_far_albedo)
                    portal_on &= !approx;
                Vector3f ns = si.sh_frame.n * dr::mulsign(Float(1.f), Frame3f::cos_theta(si.wi));
                Float total;
                std::vector<Float> pw = portal_weights(si.p, ns, portal_on, total);
                portal_on &= total > 0.f;
                Float p_port = dr::select(portal_on, frac, 0.f);
                Float u_choice = ls.sampler->next_1d(portal_on), u_pick = ls.sampler->next_1d(portal_on);
                Point2f u_pt = ls.sampler->next_2d(portal_on);
                Mask use = portal_on && (u_choice < p_port);
                Vector3f d_p = portal_sample(si.p, pw, total, u_pick, u_pt, use);
                Vector3f wo_p = si.to_local(d_p);
                auto [val_p, pdf_p] = bsdf->eval_pdf(bsdf_ctx, si_b, wo_p, use);
                Vector3f d_sel = dr::select(use, d_p, si.to_world(bsdf_sample.wo));
                Float pdf_b = dr::select(use, pdf_p, bsdf_sample.pdf);
                Float pdf_mix = (1.f - p_port) * pdf_b + p_port * portal_pdf(si.p, pw, total, d_sel, portal_on);
                Float inv_mix = dr::select(pdf_mix > 0.f, dr::rcp(pdf_mix), 0.f);
                dr::masked(bsdf_weight_m, portal_on && !use) = bsdf_weight_m * (bsdf_sample.pdf * inv_mix);
                dr::masked(bsdf_weight_m, use) = val_p * inv_mix;
                dr::masked(bsdf_sample.wo, use) = wo_p;
                dr::masked(bsdf_sample.eta, use) = 1.f;
                dr::masked(bsdf_sample.sampled_component, use) = UInt32(0);
                dr::masked(bsdf_sample.sampled_type, use) =
                    dr::select(Frame3f::cos_theta(wo_p) * Frame3f::cos_theta(si.wi) > 0.f,
                               UInt32(+BSDFFlags::DiffuseReflection), UInt32(+BSDFFlags::DiffuseTransmission));
                dr::masked(pdf_class, use) = pdf_p;
                dr::masked(bsdf_sample.pdf, portal_on) = pdf_mix;
                if (dr::any_or<true>(active_em && portal_on))
                    dr::masked(bsdf_pdf_mis, portal_on) =
                        (1.f - p_port) * bsdf_pdf + p_port * portal_pdf(si.p, pw, total, ds.d, active_em && portal_on);
            }

            // --------------- Emitter sampling contribution ----------------

            // Emitter sample through a near-specular lobe after a rough bounce.
            if (m_runtime)
                active_em &= (m_rt_caustics != 0u) || !(ls.rough_seen && (bsdf_pdf > m_specular_pdf_threshold));
            else if (!m_caustics)
                active_em &= !(ls.rough_seen && (bsdf_pdf > m_specular_pdf_threshold));

            if (dr::any_or<true>(active_em)) {
                S bsdf_val = world_bsdf<S>(si, bsdf_val_m, -wo);
                if (m_far_albedo)
                    dr::masked(bsdf_val, approx) = unpolarized_as<S>(albedo * (cos_far * dr::InvPi<Float>));

                // Compute the MIS weight
                Float mis_em =
                    dr::select(ds.delta || glass_through, 1.f, mis_weight(ds.pdf, bsdf_pdf_mis));

                // Accumulate, being careful with polarization (see spec_fma)
                Float ph1 = m_phasor_w.empty() ? Float(0.f) : phasor_scalar(ls.result);
                ls.result[active_em] = ls.result + clamp_indirect(seen_light<Gathered>(
                    through(ls.throughput, bsdf_val), em_weight * mis_em, dr::zeros<Gathered>()), ls.depth > 0u);
                if (!m_phasor_w.empty())
                    phasor_add(ls.ph, phasor_scalar(ls.result) - ph1, ls.dist + dr::norm(ds.p - si.p), active_em);
            }

            // ------------- 'split': the assist emitter's own sample -------------

            if (m_assist_mode == AssistMode::Split) {
                // as 'only' samples it: the assist emitter alone, its own pdf, its shadow ray, and the flash rule
                // (no light through a near-specular lobe after a rough bounce, whatever 'caustics' says)
                // (far_albedo's vertices have no BSDF: left out here, the flash lost nine tenths of its light on the second surface)
                Mask active_f = active_next && (approx || has_flag(bsdf->flags(), BSDFFlags::Smooth)) &&
                                (!cached || (m_cache ? Mask(m_rt_cache_flash != 0u) : Mask(true)));
                auto [ds_f, em_f_m] = assist_emitter->sample_direction(si, ls.sampler->next_2d(), active_f);
                S em_f = lift<S>(em_f_m);
                active_f &= (ds_f.pdf != 0.f);
                if (dr::any_or<true>(active_f)) {
                    // hidden shapes do not block the flash (as in 'only')
                    Mask occluded;
                    /* The lamps' light sample went through the shadow loop: the flash's goes through it too. With
                       shadow_blocked's own traces after that loop a polarized path whose lamp sample was traced lost its
                       flash (OptiX; GYEONGGI14_02 dim, near-infrared median 0.003 instead of 0.062; unpolarized fine) */
                    if (m_glass_nee || m_shadow_loop) {
                        auto [blocked_f, T_f, through_f] = glass_shadow(si, ds_f, active_f);
                        occluded = blocked_f;
                        em_f = T_f * em_f;
                    } else
                        occluded = (hidden_shapes.empty() && pass_shapes.empty())
                            ? scene->ray_test(si.spawn_ray_to(ds_f.p), active_f) : shadow_blocked(si, ds_f, active_f);
                    active_f &= !occluded;
                    Vector3f wo_f = si.to_local(ds_f.d);
                    auto [val_f_m, pdf_f] = bsdf->eval_pdf(bsdf_ctx, si_b, wo_f, active_f);
                    S val_f = world_bsdf<S>(si, val_f_m, -wo_f);
                    if (m_far_albedo) {
                        Float cos_f = dr::maximum(dr::mulsign(Frame3f::cos_theta(wo_f), Frame3f::cos_theta(si.wi)), 0.f);
                        dr::masked(pdf_f, approx) = cos_f * dr::InvPi<Float>;
                        dr::masked(val_f, approx) = unpolarized_as<S>(albedo * (cos_f * dr::InvPi<Float>));
                    }
                    active_f &= !(ls.rough_seen && (pdf_f > m_specular_pdf_threshold));
                    Float mis_f = dr::select(ds_f.delta || cached, 1.f,   // (cached: no bounce goes on to meet the flash)
                                             mis_weight(ds_f.pdf, pdf_f));
                    ls.result[active_f] = seen_light<Gathered>(through(ls.throughput, val_f), em_f * mis_f, ls.result);
                }
            }

            // ---------------------- BSDF sampling ----------------------

            S bsdf_weight = world_bsdf<S>(si, bsdf_weight_m, -bsdf_sample.wo);
            if (m_far_albedo)
                dr::masked(bsdf_weight, approx) = unpolarized_as<S>(albedo);

            ls.ray = si.spawn_ray(si.to_world(bsdf_sample.wo));

            /* When the path tracer is differentiated, we must be careful that
               the generated Monte Carlo samples are detached (i.e. don't track
               derivatives) to avoid bias resulting from the combination of moving
               samples and discontinuous visibility. We need to re-evaluate the
               BSDF differentiably with the detached sample in that case. */
            if (dr::grad_enabled(ls.ray)) {
                ls.ray = dr::detach<true>(ls.ray);

                // Recompute 'wo' to propagate derivatives to cosine term
                Vector3f wo_2 = si.to_local(ls.ray.d);
                auto [bsdf_val_2, bsdf_pdf_2] = bsdf->eval_pdf(bsdf_ctx, si, wo_2, ls.active);
                bsdf_weight[bsdf_pdf_2 > 0.f] = lift<S>(bsdf_val_2) / dr::detach(bsdf_pdf_2);
            }

            // ------ Update loop variables based on current interaction ------

            ls.throughput = through(ls.throughput, bsdf_weight);
            ls.eta *= bsdf_sample.eta;
            ls.valid_ray |= ls.active && si.is_valid() &&
                         !has_flag(bsdf_sample.sampled_type, BSDFFlags::Null);

            /* A ray going straight on through a surface (a mask's or cutout's null transmission) is still the ray of
               the vertex before it when the light samples go through such surfaces too: that vertex's pdf and state
               stand. Taken as a delta bounce, the light behind came twice (its light sample and, at full weight, this
               path: 1.13 to 1.43 times too bright), or not at all with caustics off. */
            Mask passed = (m_glass_nee || m_shadow_loop) && has_flag(bsdf_sample.sampled_type, BSDFFlags::Null);
            Mask moved = !passed;

            if (m_glass_nee) {   // before prev_bsdf_delta moves on: was the vertex before this one rough?
                UInt32 fl = bsdf->flags();
                Mask glass_t = has_flag(bsdf_sample.sampled_type, BSDFFlags::DeltaTransmission) &&
                               has_flag(fl, BSDFFlags::DeltaTransmission) && !has_flag(fl, BSDFFlags::Smooth);
                dr::masked(ls.glass_chain, moved) = glass_t && (ls.glass_chain || !ls.prev_bsdf_delta);
            }

            // Information about the current vertex needed by the next iteration
            dr::masked(ls.prev_si, moved) = Interaction3f(si);
            dr::masked(ls.prev_bsdf_pdf, moved) = bsdf_sample.pdf;
            dr::masked(ls.prev_bsdf_delta, moved) = has_flag(bsdf_sample.sampled_type, BSDFFlags::Delta);
            /* hidden_specular lights pass a ray whose bounce was a delta (mirror, smooth glass) only: after a rough glossy one
               the light sample there (weighed by MIS) needs this hit, else the light came short by the hit's share, which
               changes with the light pmf (r092's 18 lamps: the light grid +8-10 %) */
            dr::masked(ls.prev_nondiffuse, moved) = has_flag(bsdf_sample.sampled_type, BSDFFlags::Delta);

            Mask near_specular =
                has_flag(bsdf_sample.sampled_type, BSDFFlags::Delta) ||
                has_flag(bsdf_sample.sampled_type, BSDFFlags::Null) ||
                (pdf_class > m_specular_pdf_threshold);
            dr::masked(ls.prev_caustic, moved) = near_specular && ls.rough_seen;
            ls.rough_seen |= moved && !near_specular;
            dr::masked(ls.rough_n, moved && !near_specular) = ls.rough_n + 1u;
            if constexpr (is_polarized_v<S>) {
                if (to) {   // polar_first: how much of the polarization that comes in goes on to the camera
                    Float passed = 0.f;
                    for (size_t l = 0; l < dr::size_v<UnpolarizedSpectrum>; ++l) {
                        Float sum = 0.f;
                        for (size_t i = 0; i < 4; ++i)
                            for (size_t j = 1; j < 4; ++j)
                                sum = dr::fmadd(bsdf_weight.entry(i, j)[l], bsdf_weight.entry(i, j)[l], sum);
                        passed = dr::maximum(passed, sum - dr::square(m_polar_keep * bsdf_weight.entry(0, 0)[l]));
                    }
                    ls.settled |= moved && !near_specular && passed <= 0.f;
                }
            }

            // -------------------- Stopping criterion ---------------------

            dr::masked(ls.depth, si.is_valid()) += 1;

            Float throughput_max = dr::max(intensity(ls.throughput)) / ls.fair;

            Float rr_prob = dr::minimum(throughput_max * dr::square(ls.eta), .95f);
            Mask rr_active = m_runtime ? Mask(ls.depth >= m_rt_rr_depth) : Mask(ls.depth >= m_rr_depth),
                 rr_continue = ls.sampler->next_1d() < rr_prob;

            /* Differentiable variants of the renderer require the russian
               roulette sampling weight to be detached to avoid bias. This is a
               no-op in non-differentiable variants. */
            dr::masked(ls.throughput, rr_active) = ls.throughput * dr::rcp(dr::detach(rr_prob));

            ls.active = active_next && !cached && (!rr_active || rr_continue) &&
                        (throughput_max != 0.f);

            bool merged = (!hidden_shapes.empty() || m_assist_mode != AssistMode::All);
            // Reorder threads based on the shape they hit (the plain path; with hidden or assist shapes, below)
            if (!merged)
                ls.pi = scene->ray_intersect_preliminary(ls.ray,
                                                         /* coherent = */ false,
                                                         /* reorder = */ jit_flag(JitFlag::LoopRecord),
                                                         /* reorder_hint = */ 0,
                                                         /* reorder_hint_bits = */ 0,
                                                         ls.active);
            if (merged) {
                /* The hidden and assist shapes a bounce's ray meets, stepped through by one traced call in a loop: a
                   second closest-hit trace in the path loop never finishes on OptiX 7.6 (J0). Same rules as
                   skip_hidden(back_only) / skip_assist / assist_hits, in the order the ray meets the shapes. */
                Ray3f ray = ls.ray;
                PreliminaryIntersection3f pi = dr::zeros<PreliminaryIntersection3f>(dr::width(ls.active));
                Gathered result = ls.result;
                UInt32 nh = dr::zeros<UInt32>(dr::width(ls.active)), na = nh;
                Mask pending = ls.active;
                const Mask nondiffuse = ls.prev_nondiffuse;
                size_t max_h = std::min(hidden_shapes.size(), (size_t) 2), max_a = assist_shapes.size();
                std::tie(ray, pi, result, nh, na, pending) = dr::while_loop(
                    std::make_tuple(ray, pi, result, nh, na, pending),
                    [](const Ray3f &, const PreliminaryIntersection3f &, const Gathered &, const UInt32 &, const UInt32 &,
                       const Mask &pending) { return pending; },
                    [&](Ray3f &ray, PreliminaryIntersection3f &pi, Gathered &result, UInt32 &nh, UInt32 &na, Mask &pending) {
                        PreliminaryIntersection3f pn = scene->ray_intersect_preliminary(ray, false, false, 0, 0, pending);
                        dr::masked(pi, pending) = pn;
                        Mask hit_h = false, hit_a = false;
                        if (max_h > 0) {
                            hit_h = pending && pi.is_valid() && is_hidden(pi.shape) && (nh < (uint32_t) max_h);
                            SurfaceInteraction3f hs = pi.compute_surface_interaction(ray, +RayFlags::Minimal, hit_h);
                            Mask spec_front = nondiffuse && !spec_shapes.empty() && is_spec_hidden(pi.shape);
                            hit_h &= (dr::dot(hs.n, ray.d) > 0.f) || spec_front;
                        }
                        if (m_assist_mode == AssistMode::Exclude || m_assist_mode == AssistMode::Split)
                            hit_a = pending && !hit_h && pi.is_valid() && is_assist(pi.shape) && (na < (uint32_t) max_a);
                        Mask step = hit_h || hit_a;
                        SurfaceInteraction3f si = pi.compute_surface_interaction(ray, +RayFlags::All, step);
                        if (m_assist_mode == AssistMode::Split) {
                            DirectionSample3f ds(scene, si, ls.prev_si);
                            Float em_pdf = dr::select(ls.prev_bsdf_delta, 0.f,
                                                      assist_emitter->pdf_direction(ls.prev_si, ds, hit_a && !ls.prev_bsdf_delta));
                            Mask counted = hit_a && (si.emitter(scene) == EmitterPtr(assist_emitter)) &&
                                           (ls.prev_bsdf_pdf > 0.f) && !ls.prev_caustic;
                            S light = lift<S>(assist_emitter->eval(si, counted)) * mis_weight(ls.prev_bsdf_pdf, em_pdf);
                            dr::masked(result, counted) = seen_light<Gathered>(ls.throughput, light, result);
                        }
                        dr::masked(ray, step) = si.spawn_ray(ray.d);
                        nh += dr::select(hit_h, 1u, 0u);
                        na += dr::select(hit_a, 1u, 0u);
                        pending = step;
                    },
                    "path_nocaustics_skip");
                ls.ray = ray; ls.pi = pi; ls.result = result;
            }
        });

        if (!m_phasor_w.empty())
            for (size_t i = 0; i < 2 * m_phasor_w.size() + 1; ++i)
                *aovs++ = dr::select(ls.valid_ray, ls.ph[i], 0.f);

        if constexpr (is_polarized_v<S>) {
            if (to) {
                UnpolarizedSpectrum t = intensity(ls.throughput), inv = dr::select(t > 0.f, dr::rcp(t), 0.f);
                *to = { ls.ray, ls.pi, t, {}, ls.eta, ls.prev_bsdf_pdf, ls.primary_dist, ls.fair, ls.depth, ls.prev_si, ls.valid_ray,
                        ls.prev_bsdf_delta, ls.prev_nondiffuse, ls.rough_seen, ls.prev_caustic, ls.glass_chain, ls.active };
                for (size_t i = 0; i < 4; ++i) {
                    if constexpr (is_rows_v<Carried>)
                        to->stokes[i] = i < dr::size_v<Carried> ? UnpolarizedSpectrum(ls.throughput[std::min(i, dr::size_v<Carried> - 1)][0] * inv) : UnpolarizedSpectrum(0.f);
                    else
                        to->stokes[i] = ls.throughput.entry(i, 0) * inv;
                }
                return { ls.result, ls.valid_ray };
            }
        }

        if constexpr (is_rows_v<Carried>)
            return { dr::select(ls.valid_ray, ls.result, dr::zeros<Gathered>()), ls.valid_ray };
        else {
        S out = dr::select(ls.valid_ray, ls.result, 0.f);
        if (m_max_radiance > 0.f) {
            // per-sample clamp (fireflies; biased, darker): the whole sample scaled so its brightest channel is at
            // most max_radiance, its polarization state kept
            Float peak = dr::max(unpolarized_spectrum(out));
            out *= dr::minimum(1.f, m_max_radiance / dr::maximum(peak, 1e-8f));
        }
        return {
            /* spec  = */ out,
            /* valid = */ ls.valid_ray
        };
        }
    }

    //! @}
    // =============================================================

    std::string to_string() const override {
        return tfm::format("PathNoCausticsIntegrator[\n"
            "  max_depth = %u,\n"
            "  rr_depth = %u,\n"
            "  specular_pdf_threshold = %f,\n"
            "  caustics = %s,\n"
            "  assist = \"%s\" (%s),\n"
            "  hidden = \"%s\",\n"
            "  unpolarized = %s\n"
            "]", m_max_depth, m_rr_depth, m_specular_pdf_threshold, m_caustics,
            m_assist, m_assist_mode == AssistMode::Only ? "only"
                      : m_assist_mode == AssistMode::Exclude ? "exclude"
                      : m_assist_mode == AssistMode::Split ? "split" : "all", m_hidden, m_unpolarized);
    }

    /**
     * \brief Light from the environment (where ``sky``) at daylight's near-infrared share: in RGBN
     * variants on the near-infrared lane, otherwise on rays of a dual render's near-infrared slot (time
     * 0.5 or more).
     */
    template <typename S> S sky_nir(const S &value, Mask sky, Float time) const {
        if (!m_runtime && m_sky_nir == 1.f)
            return value;
        Float share = m_runtime ? m_rt_sky_nir : Float(m_sky_nir);
        if constexpr (is_rgbn_v<Spectrum>) {
            UnpolarizedSpectrum f(1.f, 1.f, 1.f, dr::select(sky, share, 1.f));
            S out = value;
            if constexpr (is_polarized_v<S>) {
                for (size_t i = 0; i < 4; ++i)
                    for (size_t j = 0; j < 4; ++j)
                        out.entry(i, j) *= f;
            } else {
                out *= f;
            }
            return out;
        } else {
            return value * dr::select(sky && (time > .5f), share, 1.f);
        }
    }

    /// ``c`` (one contribution) clamped as clamp_indirect says where ``indirect``: its visible lanes scaled together
    template <typename S> S clamp_indirect(const S &c, Mask indirect) const {
        if (!m_runtime && m_clamp_indirect <= 0.f)
            return c;
        Float limit = m_runtime ? m_rt_clamp : Float(m_clamp_indirect);
        UnpolarizedSpectrum u;
        if constexpr (is_rows_v<S>)
            u = dr::size_v<S> == 1 ? UnpolarizedSpectrum(2.f * c[0]) : c[0];   // (stokes_rows: what each row has seen)
        else
            u = unpolarized_spectrum(c);
        Float peak = u[0];
        for (size_t i = 1; i < 3; ++i)
            peak = dr::maximum(peak, u[i]);
        Float k = dr::select(indirect && (limit > 0.f) && (peak > limit), limit / peak, 1.f);
        UnpolarizedSpectrum f(k);
        if constexpr (is_rgbn_v<Spectrum>)
            f[3] = 1.f;
        S out = c;
        if constexpr (is_rows_v<S>) {
            for (size_t i = 0; i < dr::size_v<S>; ++i)
                out[i] *= f;
        } else if constexpr (is_polarized_v<S>) {
            for (size_t i = 0; i < 4; ++i)
                for (size_t j = 0; j < 4; ++j)
                    out.entry(i, j) *= f;
        } else {
            out *= f;
        }
        return out;
    }

    /// Compute a multiple importance sampling weight using the power heuristic
    Float mis_weight(Float pdf_a, Float pdf_b) const {
        pdf_a *= pdf_a;
        pdf_b *= pdf_b;
        Float w = pdf_a / (pdf_a + pdf_b);
        return dr::detach<true>(dr::select(dr::isfinite(w), w, 0.f));
    }

    /**
     * \brief Perform a Mueller matrix multiplication in polarized modes, and a
     * fused multiply-add otherwise.
     */
    template <typename S> S spec_fma(const S &a, const S &b, const S &c) const {
        if constexpr (is_polarized_v<S>)
            return a * b + c;
        else
            return dr::fmadd(a, b, c);
    }

    ScalarFloat m_specular_pdf_threshold;
    bool m_caustics;
    ScalarFloat m_sky_nir;
    ScalarFloat m_max_radiance;
    bool m_unpolarized;
    bool m_polar_first = false;
    ScalarFloat m_polar_keep = .5f;
    int m_stokes_rows = 0;
    bool m_analyzer = false;
    ScalarFloat m_analyzer_deg = 0.f;
    ScalarVector3f m_analyzer_up;
    ScalarFloat m_mosaic[4] = { 0.f, 0.f, 0.f, 0.f };
    ScalarFloat m_analyzer_contrast = 1.f;
    uint32_t m_analyzer_width = 0, m_analyzer_spp = 0;
    bool m_analyzer_common = true;
    bool m_runtime = false;
    bool m_runtime_polarization = false;
    uint32_t m_ris = 0;
    UInt32 m_rt_ris;
    bool m_glass_nee = false;
    ScalarFloat m_glass_eta = 1.5f;
    UInt32 m_rt_glass;
    bool m_secondary_lod = false;
    UInt32 m_rt_lod;
    bool m_far_albedo = false;
    bool m_cache = false, m_cache_fill = false, m_camera_move = false;
    Float m_rt_move;
    UInt32 m_rt_cache, m_rt_cache_flash;
    Float m_cache_meta, m_cache_tab;
    UInt32 m_rt_far_on;
    Float m_rt_far_near, m_rt_far_far;
    ScalarFloat m_portal = 0.f;
    int m_phasor_lane = -1;
    std::vector<ScalarFloat> m_phasor_w;   // phasor_freqs: 2 pi f / c0 (1/m) each
    Float m_rt_portal;
    Float m_rt_gate_lo, m_rt_gate_hi;
    Float m_portal_tab;   // portal: 9 floats a window pane (centre, half edge u, half edge v)
    Float m_albedo_tab;   // far_albedo: shape registry id -> 4 floats (R, G, B, N), the server's
    UInt32 m_rt_max_depth, m_rt_rr_depth, m_rt_caustics, m_rt_unpolarized;   // runtime_settings: the inputs
    Float m_rt_sky_nir;
    ScalarFloat m_clamp_indirect = 0.f;
    Float m_rt_clamp;
    ScalarFloat m_glass_split = 0.f;
    Float m_rt_split;
    std::string m_assist;
    std::string m_hidden;
    std::string m_hidden_spec;
    std::string m_shadow_pass, m_hidden_shadow;   // shadow rays: through / stopped by (see the constructor)
    bool m_shadow_loop = false;
    // spatial light selection (grid_sample_emitter); m_grid_on once the server set the tables
    Float m_grid_meta, m_grid_pdf, m_grid_prob;
    UInt32 m_grid_alias, m_grid_lut;
    UInt32 m_hidden_tab;   // shape registry id -> 1 hidden, 3 hidden_specular (the server's; empty: compare the shapes)
    bool m_grid_on = false;
    ScalarPoint3f m_grid_lo = ScalarPoint3f(0.f);
    ScalarFloat m_grid_cellsize = 1.f;
    ScalarVector3i m_grid_dims = ScalarVector3i(1);
    uint32_t m_grid_n = 1;
    AssistMode m_assist_mode;

    std::vector<std::string> aov_names() const override {
        std::vector<std::string> names;
        for (size_t k = 0; k < m_phasor_w.size(); ++k) {
            names.push_back("phasor" + std::to_string(k) + ".re");
            names.push_back("phasor" + std::to_string(k) + ".im");
        }
        if (!m_phasor_w.empty())
            names.push_back("phasor.total");
        return names;
    }

    /// phasor_freqs: a contribution's scalar (the near-infrared lane in RGBN variants, else the mean of R, G, B)
    template <typename S> Float phasor_scalar(const S &x) const {
        auto u = [&] {
            if constexpr (is_rows_v<S>)
                return UnpolarizedSpectrum(x[0]);   // (never with phasors: sample())
            else
                return unpolarized_spectrum(x);
        }();
        if constexpr (is_rgbn_v<Spectrum>) {
            if (m_phasor_lane >= 0)
                return u[std::min(m_phasor_lane, 3)];
            return (u[0] + u[1] + u[2]) * (1.f / 3.f);
        } else {
            return dr::mean(u);
        }
    }

    /// phasor_freqs: add a contribution ``c`` (scalar) that has travelled ``L`` to the sums ``ph`` (Re, Im per frequency, total)
    template <typename A> void phasor_add(A &ph, const Float &c, const Float &L, const Mask &m) const {
        if (m_phasor_w.empty())
            return;
        Float cm = dr::select(m && L >= m_rt_gate_lo && L < m_rt_gate_hi, c, 0.f);
        for (size_t k = 0; k < m_phasor_w.size(); ++k) {
            auto [sn, cs] = dr::sincos(m_phasor_w[k] * L);
            ph[2 * k] += cm * cs;
            ph[2 * k + 1] += cm * sn;
        }
        ph[2 * m_phasor_w.size()] += cm;
    }

    MI_DECLARE_CLASS(PathNoCausticsIntegrator)
    MI_TRAVERSE_CB(Base, m_grid_meta, m_grid_pdf, m_grid_prob, m_grid_alias, m_grid_lut, m_hidden_tab, m_rt_max_depth,
                   m_rt_rr_depth, m_rt_caustics, m_rt_unpolarized, m_rt_sky_nir, m_rt_clamp, m_rt_split, m_rt_ris, m_rt_glass, m_rt_lod,
                   m_rt_far_on, m_rt_far_near, m_rt_far_far, m_albedo_tab, m_rt_portal, m_portal_tab, m_rt_gate_lo, m_rt_gate_hi,
                   m_rt_cache, m_rt_cache_flash, m_cache_meta, m_cache_tab, m_rt_move)
};

MI_EXPORT_PLUGIN(PathNoCausticsIntegrator)
NAMESPACE_END(mitsuba)
