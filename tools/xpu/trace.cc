// Derived from the B70 launch tracer. See lib/hal/xpu/LICENSE.
// Nontimed Level Zero launch diagnostics. Capture the loaded kernel's metadata.
#include <cstdio>
#include <level_zero/layers/zel_tracing_api.h>
#include <level_zero/layers/zel_tracing_register_cb.h>
#include <vector>

namespace {
zel_tracer_handle_t tracer = nullptr;
template <typename Params>
void ZE_APICALL launched(Params *args, ze_result_t status, void *, void **) {
    if (status != ZE_RESULT_SUCCESS)
        return;
    const auto kernel = *args->phKernel;
    ze_kernel_properties_t props{ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES};
    size_t size = 0;
    if (zeKernelGetProperties(kernel, &props) != ZE_RESULT_SUCCESS ||
        zeKernelGetName(kernel, &size, nullptr) != ZE_RESULT_SUCCESS) {
        std::fprintf(stderr, "ZE_METADATA unavailable\n");
        return;
    }
    std::vector<char> name(size);
    if (zeKernelGetName(kernel, &size, name.data()) != ZE_RESULT_SUCCESS)
        return;
    std::fprintf(stderr,
                 "ZE_METADATA spill=%u private=%u local=%u simd=%u name=%s\n",
                 props.spillMemSize, props.privateMemSize, props.localMemSize,
                 props.maxSubgroupSize, name.data());
}
} // namespace

extern "C" unsigned start() {
    const zel_tracer_desc_t desc{ZEL_STRUCTURE_TYPE_TRACER_DESC, nullptr,
                                 &tracer};
    if (auto r = zelTracerCreate(&desc, &tracer))
        return r;
    if (auto r = zelTracerCommandListAppendLaunchKernelRegisterCallback(
            tracer, ZEL_REGISTER_EPILOGUE, launched))
        return r;
    if (auto r =
            zelTracerCommandListAppendLaunchKernelWithParametersRegisterCallback(
                tracer, ZEL_REGISTER_EPILOGUE, launched))
        return r;
    if (auto r =
            zelTracerCommandListAppendLaunchKernelWithArgumentsRegisterCallback(
                tracer, ZEL_REGISTER_EPILOGUE, launched))
        return r;
    return zelTracerSetEnabled(tracer, true);
}
extern "C" unsigned stop() {
    if (auto r = zelTracerSetEnabled(tracer, false))
        return r;
    return zelTracerDestroy(tracer);
}
