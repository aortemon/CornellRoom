@page page_libraries Libraries & Dependencies

## Dependency & Linking Overview

**CornellRoom** combines two distinct GPU ecosystems (**NVIDIA CUDA/OptiX** and **Khronos Vulkan**) alongside lightweight C++ windowing, mathematics, and JSON serialization libraries. The diagram below illustrates how compile-time headers, static/shared libraries, and runtime driver modules link into the final `CornellRoom` executable:

```mermaid
flowchart TB
    subgraph BuildTime["Compile-Time & Static Linkage (CMake)"]
        CU["CUDA Kernels<br/>(RayTracer.cu, AovKernels.cu)"] --> NVCC["nvcc (sm_86)"]
        NVCC --> StaticLib["cornell_cuda (Static Lib)"]

        GLSL["GLSL Shaders<br/>(fullscreen.vert, .frag)"] --> GLSLC["glslc (Vulkan SDK)"]
        GLSLC --> SPV["SPIR-V Bytecode (*.spv)"]

        CPP["C++17 Sources<br/>(Renderer, VulkanContext, OptixDenoiser, ...)"] --> CXX["GCC / Clang (C++17)"]
    end

    subgraph LinkedLibs["Linked System & 3rd-Party Libraries"]
        CUDART["CUDA::cudart & CUDA::cuda_driver"]
        VK["Vulkan::Vulkan (libvulkan.so)"]
        GLFW["glfw (libglfw.so)"]
        GLM["glm::glm (Header-Only)"]
        JSON["nlohmann_json (Header-Only)"]
        DL["dl (libdl.so)"]
    end

    subgraph RuntimeDriver["Runtime NVIDIA GPU Driver (595.84)"]
        NVOPTIX["libnvoptix.so<br/>(Loaded via optixInit / dlopen)"]
        NVVK["NVIDIA Vulkan ICD<br/>(libGLX_nvidia.so)"]
        NVCUDA["NVIDIA CUDA Driver<br/>(libcuda.so)"]
    end

    StaticLib --> EXE["CornellRoom Executable"]
    CXX --> EXE
    CUDART --> EXE
    VK --> EXE
    GLFW --> EXE
    GLM --> EXE
    JSON --> EXE
    DL --> EXE

    EXE -. "Runtime dlopen()" .-> NVOPTIX
    VK -. "ICD Dispatch" .-> NVVK
    CUDART -. "Driver API" .-> NVCUDA
    SPV -. "Loaded from Disk" .-> EXE
```

---

## 1. Core GPU Compute & Graphics SDKs

### NVIDIA CUDA Toolkit (`CUDA::cudart`, `CUDA::cuda_driver`)
* **Tested Version:** CUDA `12.0` (`nvcc V12.0.140`), targeting Ampere architecture (`CMAKE_CUDA_ARCHITECTURES = 86` for NVIDIA GeForce RTX 3050 Laptop GPU).
* **Role in CornellRoom:**
  * **Path-Tracing Execution:** Compiles device kernels (`pathTraceKernel` in `RayTracer.cu`) and buffer conversion kernels (`AovKernels.cu`) into the `cornell_cuda` static library.
  * **Device Memory & Stream Management:** Allocates and manages device-local VRAM buffers for scene geometry (`GpuPrimitive[]`), materials (`GpuMaterial[]`), progressive HDR accumulation (`accum_` as `float4[]`), and temporary `float4` denoising buffers (`d_denoiseColor_`, `d_denoiseAlbedo_`, `d_denoiseNormal_`, `d_denoiseOutput_`), executing asynchronously on a dedicated `cudaStream_t`.
  * **External Memory & Semaphore Import (`CudaInterop`):** Uses the CUDA Runtime External Resource Interoperability API (`cudaImportExternalMemory`, `cudaExternalMemoryGetMappedBuffer`, `cudaImportExternalSemaphore`, `cudaWaitExternalSemaphoresAsync`, `cudaSignalExternalSemaphoresAsync`) to map POSIX file descriptors exported by Vulkan directly into CUDA device pointers without host-memory copies.
  * **CUDA Driver API (`CUDA::cuda_driver`):** Provides `cuCtxGetCurrent()` in `Renderer.cpp` to retrieve the active `CUcontext` handle required during OptiX device context initialization.

### Khronos Vulkan SDK (`Vulkan::Vulkan`, `glslc`)
* **Tested Version:** Vulkan SDK `1.4.363.0` (targeting `VK_API_VERSION_1_2` in `VkApplicationInfo`).
* **Role in CornellRoom:**
  * **Window Presentation & Swapchain (`VulkanContext`):** Manages `VkInstance`, `VkSurfaceKHR`, `VkSwapchainKHR`, `VkRenderPass`, `VkFramebuffer`, command pools/buffers, and frame-in-flight synchronization primitives (`VkFence`, `VkSemaphore`).
  * **Zero-Copy Linear AOV Allocation:** Allocates four shared textures (`colorAov_`, `normalsAov_`, `albedoAov_`, `depthAov_`) with `VK_IMAGE_TILING_LINEAR` and `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`, exporting their underlying `VkDeviceMemory` via `vkGetMemoryFdKHR` so CUDA can write pixels directly into VRAM.
  * **Cross-API Semaphore Export:** Exports `cudaSemaphore_` via `vkGetSemaphoreFdKHR` (`VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`) to synchronize CUDA kernel completion with Vulkan fragment shader sampling.
  * **Build-Time Shader Compilation (`glslc`):** CMake invokes `glslc` during the build to compile `shaders/fullscreen.vert` and `shaders/fullscreen.frag` into SPIR-V binaries (`fullscreen.vert.spv` and `fullscreen.frag.spv`).

### NVIDIA OptiX SDK (`/opt/OptiXSDK/include` + `dl`)
* **Tested Version:** OptiX `7.4+ / 8.x` header-only SDK paired with NVIDIA Driver `595.84` (`libnvoptix.so`).
* **Role in CornellRoom:**
  * **AI-Accelerated Monte Carlo Denoising (`OptixDenoiserWrapper`):** Removes high-frequency Monte Carlo path-tracing noise at low sample counts (1–20 SPP) using the pre-trained `OPTIX_DENOISER_MODEL_KIND_HDR` neural network guided by primary-hit albedo (`guideAlbedo = 1`) and world-space surface normals (`guideNormal = 1`).
  * **Header-Only Driver Stub Architecture:** OptiX does not ship a link-time `.so` library in the SDK. Instead, `OptixDenoiser.cpp` includes `<optix_function_table_definition.h>` and links against the POSIX dynamic linker library (`dl` / `libdl`). At runtime, `optixInit()` dynamically loads `libnvoptix.so` from the installed NVIDIA display driver, ensuring forward compatibility across driver updates.

---

## 2. Third-Party C++ Libraries

### GLFW 3 (`glfw`)
* **Purpose:** Cross-platform window creation, Vulkan surface abstraction, and low-latency user input handling.
* **Specific Responsibilities in CornellRoom:**
  * Initializes an API-agnostic window (`glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API)`) at `1280×720` resolution (`main.cpp`).
  * Queries platform-specific Vulkan instance extensions (`glfwGetRequiredInstanceExtensions()`) and creates the presentation surface (`glfwCreateWindowSurface()`).
  * Handles keyboard press/release events (`keyCallback`), cursor capture toggling (`mouseButtonCallback` with `GLFW_CURSOR_DISABLED`), and relative mouse delta tracking (`cursorCallback`) inside `Input`.
  * Queries current framebuffer dimensions (`glfwGetFramebufferSize()`) to trigger swapchain and CUDA interop recreation on window resize, and updates the window title bar (`glfwSetWindowTitle()`) with real-time FPS and sample telemetry.

### GLM — OpenGL Mathematics (`glm::glm`)
* **Purpose:** Header-only C++ mathematics library modeled after GLSL conventions.
* **Specific Responsibilities in CornellRoom:**
  * **Host-Side Vector Types:** Represents 3D coordinates, colors, and directions (`glm::vec3`) in `Scene`, `Camera`, `Input`, and `SceneParser`.
  * **Camera Basis & Trigonometry:** Computes orthonormal camera `forward()`, `right()`, and `up()` basis vectors from Euler `yaw` and `pitch` angles (`glm::radians`, `glm::normalize`, `glm::cross`) and evaluates `tan(fov / 2)` for primary ray generation.
  * **Spatial Clamping:** Constrains camera movement within room boundaries (`glm::clamp`) and clamps Euler pitch to `[-89.0F, 89.0F]` to prevent gimbal lock.

### nlohmann/json (`nlohmann_json::nlohmann_json`)
* **Purpose:** Modern, header-only JSON parsing library for C++.
* **Specific Responsibilities in CornellRoom:**
  * Used exclusively in `SceneParser::load()` to parse declarative scene files (`scenes/cornell_room.json`, `scenes/prism.json`).
  * Deserializes `roomBounds`, initial `camera` parameters (`position`, `yaw`, `pitch`, `fov`), named `materials` (`diffuse`, `mirror`, `glass`, `emissive`, plus `albedo` and `ior`), geometric `primitives` (`sphere`, `aabb`, `plane`, `triangle`), and the rectangular `light` definition.

---

## 3. Required Vulkan Extensions

### Instance Extensions
Queried dynamically from GLFW via `glfwGetRequiredInstanceExtensions()`:
* `VK_KHR_surface` — Core platform-independent presentation surface abstraction.
* `VK_KHR_xcb_surface` / `VK_KHR_xlib_surface` — Linux X11 window system integration.

### Device Extensions
Explicitly validated during GPU selection in `VulkanContext::pickPhysicalDevice()`:

| Extension Name | Purpose |
| :--- | :--- |
| `VK_KHR_swapchain` | Enables creation and presentation of swapchain images to the window surface. |
| `VK_KHR_external_memory` | Core capability allowing Vulkan device memory allocations to be exported outside the Vulkan API. |
| `VK_KHR_external_memory_fd` | Enables exporting `VkDeviceMemory` as a Linux POSIX file descriptor (`vkGetMemoryFdKHR`) for `cudaImportExternalMemory`. |
| `VK_KHR_external_semaphore` | Core capability allowing Vulkan semaphores to be shared with external APIs. |
| `VK_KHR_external_semaphore_fd` | Enables exporting `VkSemaphore` as a Linux POSIX file descriptor (`vkGetSemaphoreFdKHR`) for `cudaImportExternalSemaphore`. |
