add_plugin(OpticalNavPT)

target_sources(OpticalNavPT PRIVATE
    OpticalNavPT.cpp
    OpticalNavPT.h
    OpticalNavPT.rt.slang
    CyclesNodes.slang
    CtGen.slang
)

target_copy_shaders(OpticalNavPT RenderPasses/OpticalNavPT)

target_source_group(OpticalNavPT "RenderPasses")
