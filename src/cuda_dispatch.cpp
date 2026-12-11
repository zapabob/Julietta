// Julietta - cuda_dispatch.cpp : dispatch table storage (registered by kernels.cu)
#include "julietta/common.hpp"

namespace jt {
CudaOps g_cuda;  // zero-initialized; kernels.cu fills it when JULIETTA_CUDA is built
}  // namespace jt

#ifdef JULIETTA_CUDA
namespace {
// Register CUDA kernel entry points as soon as the module is loaded so every
// JT_CUDA_CALL site can assume g_cuda is populated.
struct JtCudaRegisterInit {
  JtCudaRegisterInit() { jt::jt_cuda_register(&jt::g_cuda); }
};
static JtCudaRegisterInit g_jt_cuda_register_init;
}  // namespace
#endif
