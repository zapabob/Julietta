// Julietta - device.hpp : compatibility aliases over common.hpp
#pragma once
#include "julietta/common.hpp"

namespace jt {
using DeviceType = Device;
inline Device device_cpu() { return Device::CPU; }
inline Device device_cuda() { return Device::CUDA; }
inline bool device_is_cuda(Device d) { return d == Device::CUDA; }
}  // namespace jt
