#include <mitsuba/render/texture.h>
#include <mitsuba/render/interaction.h>
#include <mitsuba/core/properties.h>
#include <sstream>
#include <vector>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _texture-bandscale:

Per-band scale (:monosp:`bandscale`)
------------------------------------

.. pluginparameters::

 * - nested
   - |spectrum| or |texture|
   - The value it scales, an emitter's radiance (read as an emissive spectrum unless ``emissive`` is
     false, when it is a reflectance).
 * - rgb, nir
   - |float| or |texture|
   - Factors for the visible and the near-infrared band. Shared ``uniform`` textures let one parameter
     set a whole class of lights (LED, incandescent) at once. (Default: 1 and 0)
 * - band
   - |float| or |texture|
   - Above 0.5: every lookup is near-infrared (as :monosp:`rgb2nir`'s ``band``). (Default: 0)
 * - sample_uniform
   - |bool|
   - Report the texture as not spatially varying, so an area emitter samples its shape by area and
     looks the image up only where a sample lands, instead of sampling the image's own distribution
     and mapping it to the surface (Mesh::eval_parameterization, a UV-space scene built lazily and
     dropped whenever the mesh's vertices change: rebuilt inside a frozen replay it crashed). Unbiased,
     noisier on a very uneven image. (Default: false)
 * - beam
   - |string|
   - An emitter's light against the angle: 18 numbers, the limits of u and of w and the 14 coefficients
     c_ij (i 0..4, j 0..4-i, without 0, 0) of exp(sum c_ij u^i w^j), with u = x / z and w = y / z of the
     direction the light leaves in, in the surface's shading frame (the camera flash's: right and down). (Default: none, the same everywhere)
 * - beam_on
   - |float| or |texture|
   - Above 0.5 the ``beam`` applies. (Default: 1)

A lookup is near-infrared when ``band`` is set or the ray's time is 0.5 or more (a ``batch`` sensor
with ``slot_time``: its second slot), so one render holds both bands side by side, each light at its
own level in each band, without changing any parameter between them. In RGBN variants
(``cuda_rgbn_polarized``) a lookup scales R, G and B by ``rgb`` and the near-infrared lane by ``nir``.
 */
template <typename Float, typename Spectrum>
class BandScale final : public Texture<Float, Spectrum> {
public:
    MI_IMPORT_TYPES(Texture)

    BandScale(const Properties &props) : Texture(props) {
        // an emitter's radiance: colours above 1 are allowed (an emissive spectrum, not a reflectance)
        m_nested = props.get<bool>("emissive", true) ? props.get_emissive_texture<Texture>("nested")
                                                     : props.get_texture<Texture>("nested");
        m_rgb = props.get_texture<Texture>("rgb", 1.f);
        m_nir = props.get_texture<Texture>("nir", 0.f);
        m_band = props.get_texture<Texture>("band", 0.f);
        m_sample_uniform = props.get<bool>("sample_uniform", false);
        m_beam_on = props.get_texture<Texture>("beam_on", 1.f);
        if (props.has_property("beam")) {
            std::istringstream in{ std::string(props.get<std::string_view>("beam")) };
            double v;
            while (in >> v)
                m_beam.push_back((ScalarFloat) v);
            if (m_beam.size() != 18)
                Throw("bandscale: \"beam\" is 18 numbers (u limits, w limits, 14 coefficients), not %u", (uint32_t) m_beam.size());
        }
    }

    void traverse(TraversalCallback *cb) override {
        cb->put("nested", m_nested, ParamFlags::Differentiable);
        cb->put("rgb", m_rgb, ParamFlags::NonDifferentiable);
        cb->put("nir", m_nir, ParamFlags::NonDifferentiable);
        cb->put("band", m_band, ParamFlags::NonDifferentiable);
        cb->put("beam_on", m_beam_on, ParamFlags::NonDifferentiable);
    }

    /// The light in the direction si.wi against the emitter's axis (1 without a beam)
    Float beam(const SurfaceInteraction3f &si, Mask active) const {
        if (m_beam.empty())
            return 1.f;
        Float inv = dr::rcp(dr::maximum(si.wi.z(), .1f)),
              u = dr::clip(si.wi.x() * inv, m_beam[0], m_beam[1]),
              w = dr::clip(si.wi.y() * inv, m_beam[2], m_beam[3]),
              sum = 0.f, ui = 1.f;
        size_t k = 4;
        for (int i = 0; i <= 4; ++i, ui *= u) {
            Float t = ui;
            for (int j = 0; j <= 4 - i; ++j, t *= w)
                if (i + j > 0)
                    sum += m_beam[k++] * t;
        }
        return dr::select(m_beam_on->eval_1(si, active) > .5f, dr::exp(sum), 1.f);
    }

    Float factor(const SurfaceInteraction3f &si, Mask active) const {
        Mask nir = (m_band->eval_1(si, active) > .5f) || (si.time > .5f);
        return dr::select(nir, m_nir->eval_1(si, active), m_rgb->eval_1(si, active)) * beam(si, active);
    }

    UnpolarizedSpectrum eval(const SurfaceInteraction3f &si, Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::TextureEvaluate, active);
        if constexpr (is_rgbn_v<Spectrum>) {  // both bands at once: each lane at its band's level
            Float b = beam(si, active), f_rgb = m_rgb->eval_1(si, active) * b;
            return m_nested->eval(si, active) *
                   UnpolarizedSpectrum(f_rgb, f_rgb, f_rgb, m_nir->eval_1(si, active) * b);
        } else {
            return m_nested->eval(si, active) * factor(si, active);
        }
    }

    Color3f eval_3(const SurfaceInteraction3f &si, Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::TextureEvaluate, active);
        return m_nested->eval_3(si, active) * factor(si, active);
    }

    Float eval_1(const SurfaceInteraction3f &si, Mask active) const override {
        MI_MASKED_FUNCTION(ProfilerPhase::TextureEvaluate, active);
        return m_nested->eval_1(si, active) * factor(si, active);
    }

    Float mean() const override { return m_nested->mean(); }
    ScalarVector2i resolution() const override { return m_nested->resolution(); }
    bool is_spatially_varying() const override { return !m_sample_uniform && m_nested->is_spatially_varying(); }

    std::string to_string() const override {
        std::ostringstream oss;
        oss << "BandScale[" << std::endl
            << "  nested = " << string::indent(m_nested) << "," << std::endl
            << "  rgb = " << string::indent(m_rgb) << "," << std::endl
            << "  nir = " << string::indent(m_nir) << std::endl
            << "]";
        return oss.str();
    }

    MI_DECLARE_CLASS(BandScale)
protected:
    ref<Texture> m_nested;
    ref<Texture> m_rgb;
    ref<Texture> m_nir;
    ref<Texture> m_band;
    ref<Texture> m_beam_on;
    std::vector<ScalarFloat> m_beam;
    bool m_sample_uniform;

    MI_TRAVERSE_CB(Texture, m_nested, m_rgb, m_nir, m_band, m_beam_on)
};

MI_EXPORT_PLUGIN(BandScale)
NAMESPACE_END(mitsuba)
