#include "hal/device.h"
#include <sycl/sycl.hpp>

namespace causalflow::petit::hal {
namespace {
template <typename F> absl::Status Checked(F fn) {
    try {
        fn();
        return absl::OkStatus();
    } catch (const sycl::exception &e) {
        return absl::InternalError(e.what());
    }
}

class XpuDevice final : public Device {
    sycl::queue queue_;

  public:
    explicit XpuDevice(const sycl::device &device)
        : queue_(device, sycl::property::queue::in_order{}) {}
    absl::Status Malloc(void **ptr, size_t size) override {
        if (!ptr)
            return absl::InvalidArgumentError("null output pointer");
        auto status = Checked(
            [&] { *ptr = sycl::aligned_alloc_device(64, size, queue_); });
        if (status.ok() && !*ptr)
            return absl::ResourceExhaustedError("USM allocation failed");
        return status;
    }
    absl::Status Free(void *ptr) override {
        return Checked([&] {
            queue_.wait_and_throw();
            sycl::free(ptr, queue_);
        });
    }
    absl::Status Memset(void *ptr, int value, size_t size) override {
        return Checked(
            [&] { queue_.memset(ptr, value, size).wait_and_throw(); });
    }
    absl::Status CopyToDevice(void *dst, const void *src,
                              size_t size) override {
        return Checked([&] { queue_.memcpy(dst, src, size).wait_and_throw(); });
    }
    absl::Status CopyToHost(void *dst, const void *src, size_t size) override {
        return CopyToDevice(dst, src, size);
    }
    absl::Status Synchronize() override {
        return Checked([&] { queue_.wait_and_throw(); });
    }
};

class XpuPlatform final : public Platform {
  public:
    absl::Status GetDevice(int id, std::unique_ptr<Device> *result) override {
        if (!result || id < 0)
            return absl::InvalidArgumentError("invalid device");
        return Checked([&] {
            auto devices =
                sycl::device::get_devices(sycl::info::device_type::gpu);
            if (size_t(id) >= devices.size())
                throw sycl::exception(sycl::errc::invalid, "invalid XPU index");
            *result = std::make_unique<XpuDevice>(devices[id]);
        });
    }
};
} // namespace

Platform *GetXpuPlatform() {
    static XpuPlatform platform;
    return &platform;
}
} // namespace causalflow::petit::hal
