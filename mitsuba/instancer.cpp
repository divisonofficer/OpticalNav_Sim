#include <mitsuba/core/fwd.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/filesystem.h>
#include <mitsuba/core/fresolver.h>
#include <mitsuba/render/fwd.h>
#include <mitsuba/render/shape.h>
#include <mitsuba/render/scene_ir.h>
#include <mitsuba/core/transform.h>
#include <mitsuba/render/interaction.h>
#include <mitsuba/render/bsdf.h>
#include <mitsuba/render/shapegroup.h>
#include <drjit/call.h>
#include <drjit/extra.h>
#include <fstream>
#include <sstream>
#include <utility>

NAMESPACE_BEGIN(mitsuba)

/**!

.. _shape-instancer:

Instancer (:monosp:`instancer`)
-------------------------------------------------

.. pluginparameters::

 * - (Nested plugin)
   - :paramtype:`shapegroup`
   - A reference to the shape group that is replicated.

 * - transforms
   - |string|
   - The instances' object-to-world transforms: 12 numbers each, the rows of a 3x4 affine matrix.

 * - filename
   - |string|
   - Instead of ``transforms``: a file of little-endian float32 values, 12 per instance (the same rows).

One shape standing for many instances of a shape group (OpticalNav: a forest of 10,000 copies of six tree
meshes). Each instance is its own OptiX instance in the acceleration structure, as with ``instance``, but
the shape is one object: a virtual call over shapes traces it once, where 10,000 ``instance`` shapes were
traced 10,000 times (10 s per render call at 1,000 instances, more than 20 GB of host memory at 10,000).
OptiX reports which instance was hit (the high 16 bits of the instance id, in ``pi.shape_index``); the
transform is read from this shape's arrays. CUDA (OptiX) variants only.
 */

/// ``func(k, args...)`` for the k-th of ``count`` callables, chosen per lane by ``index`` (Dr.Jit's ``switch``): only these
/// ``count`` bodies are traced. A call through a shape pointer traces every shape of the scene, once per instancer.
template <typename Ret, typename UInt32, typename Func, typename... Args, size_t... Is>
Ret switch_call_impl(std::index_sequence<Is...>, const UInt32 &index, size_t count, const char *name,
                     const Func &func, const Args &...args) {
    using Mask = dr::mask_t<UInt32>;
    using CallStateT = dr::detail::CallState<Ret, Func, Args...>;
    ad_call_func callback = [](void *state_p, void *self, const dr::vector<uint64_t> &args_i,
                               dr::vector<uint64_t> &rv_i) {
        CallStateT *state = (CallStateT *) state_p;
        state->update_args(args_i);
        const Func &f = dr::get<0>(state->args);
        state->rv = f((size_t) (uintptr_t) self, dr::get<1 + Is>(state->args)...);
        state->collect_rv(rv_i);
    };
    CallStateT *state = new CallStateT(func, args...);
    Mask mask = dr::detail::extract_mask<Mask>(state->args);
    dr::detail::index64_vector args_i, rv_i;
    dr::detail::collect_indices<true>(state->args, args_i);
    bool done = ad_call(UInt32::Backend, nullptr, nullptr, -1, count, name, false, index.index(), mask.index(),
                        args_i, rv_i, state, callback, &CallStateT::cleanup, true);
    Ret result(std::move(state->rv));
    if (!rv_i.empty())
        dr::detail::update_indices(result, rv_i);
    else
        result = dr::zeros<Ret>();
    if (done)
        CallStateT::cleanup(state);
    return result;
}

template <typename Ret, typename UInt32, typename Func, typename... Args>
Ret switch_call(const UInt32 &index, size_t count, const char *name, const Func &func, const Args &...args) {
    return switch_call_impl<Ret>(std::index_sequence_for<Args...>{}, index, count, name, func, args...);
}

template <typename Float, typename Spectrum>
class Instancer final: public Shape<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Shape, m_shape_type, mark_dirty)
    MI_IMPORT_TYPES(BSDF)

    using typename Base::ScalarSize;
    using typename Base::ScalarIndex;
    using ShapeGroup_ = ShapeGroup<Float, Spectrum>;
    using FloatStorage = DynamicBuffer<Float>;
    using UInt32Storage = DynamicBuffer<UInt32>;

    Instancer(const Properties &props) : Base(props) {
        for (auto &prop : props.objects()) {
            ShapeGroup_ *shapegroup = prop.try_get<ShapeGroup_>();
            if (!shapegroup)
                Throw("Only a shapegroup can be specified in an instancer.");
            if (m_shapegroup)
                Throw("Only a single shapegroup can be specified per instancer.");
            m_shapegroup = shapegroup;
        }
        if (!m_shapegroup)
            Throw("A reference to a 'shapegroup' must be specified!");

        std::vector<float> rows;
        if (props.has_property("filename")) {
            auto fs = file_resolver();
            fs::path path = fs->resolve(props.get<std::string_view>("filename"));
            std::ifstream in(path.string(), std::ios::binary | std::ios::ate);
            if (!in)
                Throw("instancer: cannot read \"%s\"", path.string());
            size_t bytes = (size_t) in.tellg();
            in.seekg(0);
            rows.resize(bytes / sizeof(float));
            in.read((char *) rows.data(), (std::streamsize) (rows.size() * sizeof(float)));
        } else {
            std::istringstream is(std::string(props.get<std::string_view>("transforms")));
            float v;
            while (is >> v) {
                rows.push_back(v);
                if (is.peek() == ',')
                    is.ignore();
            }
        }
        if (rows.empty() || rows.size() % 12 != 0)
            Throw("instancer: the transforms must be 12 numbers per instance (got %zu)", rows.size());
        m_count = rows.size() / 12;
        if (m_count > 65536)
            Throw("instancer: at most 65536 instances per instancer (got %zu): split it", m_count);

        // host copies: column-major 3x4 for describe(), the matrices for the bounding box
        m_host_cm.resize(m_count * 12);
        std::vector<float> fwd(m_count * 12), inv(m_count * 12);
        m_host.reserve(m_count);
        for (size_t i = 0; i < m_count; ++i) {
            const float *r = rows.data() + 12 * i;
            ScalarMatrix4f M(r[0], r[1], r[2], r[3],
                             r[4], r[5], r[6], r[7],
                             r[8], r[9], r[10], r[11],
                             0.f, 0.f, 0.f, 1.f);
            ScalarAffineTransform4f T(M);
            m_host.push_back(T);
            ScalarMatrix4f Mi = dr::transpose(T.inverse_transpose);   // the inverse
            for (size_t col = 0; col < 4; ++col)
                for (size_t row = 0; row < 3; ++row)
                    m_host_cm[i * 12 + col * 3 + row] = r[row * 4 + col];
            for (size_t k = 0; k < 12; ++k) {
                fwd[i * 12 + k] = M(k / 4, k % 4);
                inv[i * 12 + k] = Mi(k / 4, k % 4);
            }
        }
        m_fwd = dr::load<FloatStorage>(fwd.data(), fwd.size());
        m_inv = dr::load<FloatStorage>(inv.data(), inv.size());

        // the group's children by registry id: which of them a hit is (the switch in compute_surface_interaction)
        if constexpr (dr::is_jit_v<Float>) {
            uint32_t top = 0;
            for (const auto &c : m_shapegroup->shapes())
                top = std::max(top, jit_registry_id(c.get()));
            std::vector<uint32_t> map(top + 1, 0u);
            uint32_t k = 0;
            for (const auto &c : m_shapegroup->shapes())
                map[jit_registry_id(c.get())] = k++;
            m_child_of = dr::load<UInt32Storage>(map.data(), map.size());
        }

        m_shape_type = ShapeType::Instance;
    }

    void traverse(TraversalCallback *cb) override {
        cb->put("to_world_rows", m_fwd, ParamFlags::NonDifferentiable | ParamFlags::ReadOnly);
        cb->put("to_object_rows", m_inv, ParamFlags::NonDifferentiable | ParamFlags::ReadOnly);
    }

    ScalarBoundingBox3f bbox() const override {
        const ScalarBoundingBox3f &bbox = m_shapegroup->bbox();
        if (!bbox.valid())
            return bbox;
        ScalarBoundingBox3f result;
        for (const auto &T : m_host)
            for (int i = 0; i < 8; ++i)
                result.expand(T * bbox.corner(i));
        return result;
    }

    ScalarSize primitive_count() const override { return 1; }

    ScalarSize effective_primitive_count() const override {
        return m_shapegroup->primitive_count() * (ScalarSize) m_count;
    }

    template <typename FloatP, typename Ray3fP>
    std::tuple<dr::mask_t<FloatP>, FloatP, Point<FloatP, 2>,
               dr::uint32_array_t<FloatP>, dr::uint32_array_t<FloatP>>
    ray_intersect_preliminary_impl(const Ray3fP & /*ray*/, ScalarIndex /*prim_index*/,
                                   dr::mask_t<FloatP> /*active*/) const {
        Throw("instancer: only the OptiX (CUDA) variants are supported");
    }

    template <typename FloatP, typename Ray3fP>
    dr::mask_t<FloatP> ray_test_impl(const Ray3fP & /*ray*/, ScalarIndex /*prim_index*/,
                                     dr::mask_t<FloatP> /*active*/) const {
        Throw("instancer: only the OptiX (CUDA) variants are supported");
    }

    MI_SHAPE_DEFINE_RAY_INTERSECT_METHODS()

    /// The ``slot``-th instance's 3x4 rows from ``rows`` (12 per instance) as a 4x4 matrix.
    Matrix4f gather_matrix(const FloatStorage &rows, const UInt32 &slot, Mask active) const {
        Matrix4f M = dr::identity<Matrix4f>();
        UInt32 base = slot * 12u;
        for (uint32_t k = 0; k < 12; ++k)
            M(k / 4, k % 4) = dr::gather<Float>(rows, base + k, active);
        return M;
    }

    SurfaceInteraction3f compute_surface_interaction(const Ray3f & /*ray*/,
                                                     const PreliminaryIntersection3f & /*pi*/,
                                                     uint32_t /*ray_flags*/,
                                                     uint32_t /*recursion_depth*/,
                                                     Mask /*active*/) const override {
        // never called: a hit on a copy names the child mesh and the copy's id (OptixAccel inst_flat), and
        // PreliminaryIntersection::compute_surface_interaction transforms it (Shape::instance_rows). Kept trivial: every
        // call over shapes traces this body, and a dispatch to the group's children here, traced once per instancer,
        // took a frozen recording of PH56's 28 instancers past the GPU's 32 GB
        return dr::zeros<SurfaceInteraction3f>();
    }

    std::string to_string() const override {
        std::ostringstream oss;
        oss << "Instancer[" << std::endl
            << "  shapegroup = " << string::indent(m_shapegroup) << "," << std::endl
            << "  instances = " << m_count << std::endl
            << "]";
        return oss.str();
    }

    bool parameters_grad_enabled() const override { return false; }

    void describe(ShapeIR &g) const override {
        g.kind = ShapeIR::Kind::Instance;
        g.type = m_shape_type;
        g.ctx = this;
        g.group_id = (const void *) m_shapegroup.get();
        g.to_worlds = m_host_cm.data();
        g.instance_count = m_count;
        for (size_t k = 0; k < 12; ++k)
            g.to_world[k] = m_host_cm[k];
    }

    MI_DECLARE_CLASS(Instancer)
private:
    ref<ShapeGroup_> m_shapegroup;
    size_t m_count = 0;
    std::vector<float> m_host_cm;                   // column-major 3x4 per instance (describe)
    std::vector<ScalarAffineTransform4f> m_host;    // for the bounding box
    FloatStorage m_fwd, m_inv;                      // row-major 3x4 per instance: to_world, to_object
    UInt32Storage m_child_of;                       // registry id -> index among the group's children

    // not the shapegroup: the scene traverses it already, and a frozen function's inputs reached again by another path
    // are copied (each copy of a group's textures, per instancer: past 20 GB of GPU memory for PH56's 28 instancers)
    MI_TRAVERSE_CB(Base, m_fwd, m_inv, m_child_of)
};

MI_EXPORT_PLUGIN(Instancer)
NAMESPACE_END(mitsuba)
