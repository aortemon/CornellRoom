/**
 * @file CudaInterop.cpp
 * @brief Implementation of POSIX file-descriptor export/import for Vulkan-CUDA memory and semaphore sharing.
 */
#include "render/CudaInterop.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>

/**
 * @brief Exports a Vulkan device memory allocation as an opaque POSIX file descriptor and maps it into CUDA address space.
 * @param device Logical Vulkan device owning the memory.
 * @param aov AovImage descriptor whose memory is exported and extMem handle is populated.
 * @param height Image height in pixels (unused directly, allocation size is taken from aov.allocSize).
 * @param is_depth True if the AOV stores 32-bit float depth rather than 8-bit RGBA color.
 * @return Mapped CUDA device pointer to the shared image buffer.
 * @throws std::runtime_error If FD export, CUDA external memory import, or buffer mapping fails.
 */
static void* ImportAov(VkDevice device, AovImage& aov, uint32_t height, bool is_depth) {
  VkMemoryGetFdInfoKHR get_fd_info{};
  get_fd_info.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
  get_fd_info.memory = aov.memory;
  get_fd_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

  auto vk_get_memory_fd_khr = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(device, "vkGetMemoryFdKHR"));

  int fd = -1;
  if (vk_get_memory_fd_khr(device, &get_fd_info, &fd) != VK_SUCCESS) {
    throw std::runtime_error("vkGetMemoryFdKHR failed");
  }

  cudaExternalMemoryHandleDesc mem_desc{};
  mem_desc.type = cudaExternalMemoryHandleTypeOpaqueFd;
  mem_desc.handle.fd = fd;
  mem_desc.size = aov.allocSize;
  mem_desc.flags = 0;

  if (cudaImportExternalMemory(&aov.extMem, &mem_desc) != cudaSuccess) {
    throw std::runtime_error("cudaImportExternalMemory failed");
  }

  cudaExternalMemoryBufferDesc buf_desc{};
  buf_desc.offset = 0;
  buf_desc.size = aov.allocSize;
  buf_desc.flags = 0;

  void* dev_ptr = nullptr;
  if (cudaExternalMemoryGetMappedBuffer(&dev_ptr, aov.extMem, &buf_desc) != cudaSuccess) {
    throw std::runtime_error("cudaExternalMemoryGetMappedBuffer failed");
  }

  return dev_ptr;
}

CudaInterop::CudaInterop(VkDevice device, VkPhysicalDevice physical_device, AovImage color, AovImage normals,
                         AovImage albedo, AovImage depth, VkSemaphore semaphore, uint32_t width, uint32_t height) {
  (void)physical_device;
  auto link = [&](AovImage& aov, bool is_depth) -> void* { return ImportAov(device, aov, height, is_depth); };

  void* c_ptr = link(color, false);
  void* n_ptr = link(normals, false);
  void* a_ptr = link(albedo, false);
  void* d_ptr = link(depth, true);

  outputs_.color = reinterpret_cast<uchar4*>(c_ptr);
  outputs_.normals = reinterpret_cast<uchar4*>(n_ptr);
  outputs_.albedo = reinterpret_cast<uchar4*>(a_ptr);
  outputs_.depth = reinterpret_cast<float*>(d_ptr);

  VkSemaphoreGetFdInfoKHR sem_fd_info{};
  sem_fd_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
  sem_fd_info.semaphore = semaphore;
  sem_fd_info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

  auto vk_get_semaphore_fd_khr =
      reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(vkGetDeviceProcAddr(device, "vkGetSemaphoreFdKHR"));

  int sem_fd = -1;
  if (vk_get_semaphore_fd_khr(device, &sem_fd_info, &sem_fd) != VK_SUCCESS) {
    throw std::runtime_error("vkGetSemaphoreFdKHR failed");
  }

  cudaExternalSemaphoreHandleDesc sem_desc{};
  sem_desc.type = cudaExternalSemaphoreHandleTypeOpaqueFd;
  sem_desc.handle.fd = sem_fd;
  sem_desc.flags = 0;

  if (cudaImportExternalSemaphore(&extSemaphore_, &sem_desc) != cudaSuccess) {
    throw std::runtime_error("cudaImportExternalSemaphore failed");
  }
}

CudaInterop::~CudaInterop() {
  if (extSemaphore_) {
    cudaDestroyExternalSemaphore(extSemaphore_);
  }
}

void CudaInterop::waitForVulkan(cudaStream_t stream) {
    cudaExternalSemaphoreWaitParams p{}; p.flags = 0;
    cudaWaitExternalSemaphoresAsync(&extSemaphore_, &p, 1, stream);
}
void CudaInterop::signalVulkan(cudaStream_t stream) {
    cudaExternalSemaphoreSignalParams p{}; p.flags = 0;
    cudaSignalExternalSemaphoresAsync(&extSemaphore_, &p, 1, stream);
}
