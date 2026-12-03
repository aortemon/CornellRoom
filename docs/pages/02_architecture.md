@page page_architecture System Architecture

## 1. Architectural Philosophy & Subsystem Decomposition

**CornellRoom** is designed around a **zero-copy heterogeneous GPU pipeline**. Rather than treating rendering as a CPU-orchestrated sequence of `cudaMemcpy` transfers and texture uploads, the engine splits responsibilities strictly between two GPU engines—**CUDA Compute** and **Vulkan Graphics**—that operate directly on the same physical VRAM allocations:

* **Vulkan** acts purely as an **allocation and display engine**: it creates the swapchain, allocates four linear-tiled device-local AOV images (`Color`, `Normals`, `Albedo`, `Depth`), exports their memory and synchronization handles via Linux POSIX file descriptors (`OPAQUE_FD`), and executes a minimal fullscreen triangle pass to sample the active AOV onto the screen.
* **CUDA** acts as the **simulation and post-processing engine**: it imports Vulkan's memory pointers directly into its virtual address space, traces Monte Carlo light paths, accumulates linear HDR radiance across frames, runs the NVIDIA OptiX AI Denoiser when requested, and writes final tone-mapped pixels straight into Vulkan's shared image memory.

---

## 2. Module Ownership & Class Relationships

The diagram below illustrates the ownership hierarchy (`main.cpp` -> `VulkanContext` & `Renderer`) and how host-side controllers interact with GPU resources:

```mermaid
flowchart TB
    Main["main.cpp<br/>(GLFW Window & Main Loop)"]

    Main --> VK["VulkanContext<br/>(Vulkan 1.2 Backend)"]
    Main --> Rend["Renderer<br/>(Frame Orchestrator)"]

    subgraph VulkanOwned["Owned by VulkanContext"]
        VKDev["VkInstance / VkPhysicalDevice / VkDevice"]
        VKSwap["VkSwapchainKHR + Framebuffers<br/>(kMaxFramesInFlight = 2)"]
        VKPipe["Fullscreen Graphics Pipeline<br/>(fullscreen.vert.spv + fullscreen.frag.spv)"]
        VKAovs["4x Linear AovImage Allocations<br/>(colorAov_, normalsAov_, albedoAov_, depthAov_)"]
        VKSem["cudaSemaphore_ (VkSemaphore)<br/>Exportable External Semaphore"]
    end

    subgraph RendererOwned["Owned by Renderer"]
        SceneObj["Scene (Host Geometry, Materials, Light)"]
        Cam["Camera (Euler Angles, Bounds, dirty_ flag)"]
        Inp["Input (GLFW Key/Mouse Callbacks)"]
        Stream["cudaStream_t (stream_)"]
        Interop["CudaInterop<br/>(Mapped AovOutputs + cudaExternalSemaphore_t)"]
        Optix["OptixDenoiserWrapper<br/>(OptixDeviceContext + OptixDenoiser)"]
        GpuMem["CUDA Device Buffers<br/>(dPrimitives_, dMaterials_, accum_, d_denoise*)"]
    end

    VK --> VKDev
    VK --> VKSwap
    VK --> VKPipe
    VK --> VKAovs
    VK --> VKSem

    Rend --> SceneObj
    Rend --> Cam
    Rend --> Inp
    Rend --> Stream
    Rend --> Interop
    Rend --> Optix
    Rend --> GpuMem

    VKAovs -. "vkGetMemoryFdKHR()<br/>-> cudaImportExternalMemory()" .-> Interop
    VKSem -. "vkGetSemaphoreFdKHR()<br/>-> cudaImportExternalSemaphore()" .-> Interop
```

---

## 3. Startup & Zero-Copy Interop Initialization Flow

Before the first frame is rendered, `VulkanContext` and `Renderer` establish the cross-API memory and synchronization bridge in a deterministic sequence:

```mermaid
sequenceDiagram
    autonumber
    participant Main as main.cpp
    participant VK as VulkanContext
    participant Ren as Renderer
    participant CI as CudaInterop
    participant Opx as OptixDenoiserWrapper

    Main->>VK: VulkanContext(window)
    VK->>VK: createInstance() & createSurface()
    VK->>VK: pickPhysicalDevice() (Verify EXTERNAL_MEMORY_FD & SEMAPHORE_FD)
    VK->>VK: createLogicalDevice(), createSwapchain(), createRenderPass()
    VK->>VK: createSyncObjects() (Create exportable cudaSemaphore_)
    VK->>VK: createAllAovs() (Allocate 4x VK_IMAGE_TILING_LINEAR images in VRAM)
    VK->>VK: Transition all AOVs: UNDEFINED -> VK_IMAGE_LAYOUT_GENERAL
    VK->>VK: createQuadPipeline() & selectAov(DisplayMode::Color)

    Main->>Ren: Renderer(ctx, window)
    Ren->>Ren: cudaStreamCreate(&stream_)
    Ren->>Ren: SceneParser::load("scenes/cornell_room.json")
    Ren->>Ren: uploadScene() (Copy GpuPrimitive[] & GpuMaterial[] to VRAM)
    Ren->>Ren: cudaMalloc(accum_) & cudaMalloc(d_denoise*)
    Ren->>Ren: cudaFree(nullptr) -> Force primary CUDA context creation
    Ren->>Opx: initialize(cu_ctx, width, height, stream_)
    Opx->>Opx: optixInit() -> dlopen("libnvoptix.so") from NVIDIA Driver
    Opx->>Opx: optixDeviceContextCreate() & optixDenoiserCreate(HDR + Albedo + Normal)

    Ren->>CI: CudaInterop(device, colorAov, normalsAov, albedoAov, depthAov, cudaSemaphore)
    loop For each of the 4 AOV images
        CI->>VK: vkGetMemoryFdKHR(aov.memory) -> POSIX fd
        CI->>CI: cudaImportExternalMemory(fd) -> cudaExternalMemory_t
        CI->>CI: cudaExternalMemoryGetMappedBuffer() -> Device pointer (uchar4* / float*)
    end
    CI->>VK: vkGetSemaphoreFdKHR(cudaSemaphore_) -> POSIX sem_fd
    CI->>CI: cudaImportExternalSemaphore(sem_fd) -> extSemaphore_
```

---

## 4. End-to-End Per-Frame Execution & Synchronization Pipeline

The sequence diagram below traces **one complete frame** (`Renderer::drawFrame()` -> `VulkanContext::drawFrame()`), showing exact GPU-to-GPU semaphore handshakes, image layout transitions, and conditional OptiX execution:

```mermaid
sequenceDiagram
    autonumber
    participant CPU as Host CPU
    participant Stream as CUDA Stream
    participant Sem as Shared Semaphore
    participant VRAM as Shared AOV VRAM
    participant VKGfx as Vulkan Queue
    participant WSI as X11 Swapchain

    CPU->>CPU: Check resize & poll input
    alt Camera moved or Scene reloaded
        CPU->>Stream: Reset accum_ & clear aux AOVs
    end
    alt Not firstFrame_
        CPU->>Stream: waitForVulkan(stream_)
        Sem-->>Stream: Wait for Vulkan read completion
    end
    CPU->>Stream: launchPathTrace()
    Note over Stream,VRAM: Trace 1 ray per pixel, accumulate HDR, write AOVs
    Stream->>VRAM: Write BGRA8 & Depth (pitched)
    alt OptiX enabled & Color mode
        CPU->>Stream: Extract HDR & unpack Albedo/Normals
        CPU->>Stream: optixDenoiserInvoke()
        CPU->>Stream: Tone-map & pack to BGRA8
        Stream->>VRAM: Overwrite colorAov_
    end
    CPU->>Stream: signalVulkan(stream_)
    Stream-->>Sem: Signal CUDA completion
    CPU->>VKGfx: ctx_.drawFrame()
    VKGfx->>WSI: vkAcquireNextImageKHR()
    VKGfx->>VRAM: Barrier GENERAL to SHADER_READ_ONLY
    VKGfx->>VKGfx: Draw fullscreen triangle
    VKGfx->>VRAM: Barrier SHADER_READ_ONLY to GENERAL
    Sem-->>VKGfx: Submit waits on cudaSemaphore_
    VKGfx-->>Sem: Submit signals cudaSemaphore_
    VKGfx->>WSI: vkQueuePresentKHR()
```

---

## 5. Detailed Breakdown of Architectural Blocks

### Block A: Scene & Input Management (`SceneParser`, `Scene`, `Camera`, `Input`)
* **Declarative Scene Loading (`SceneParser::load`):** Reads JSON scene descriptions (`scenes/cornell_room.json`, `scenes/prism.json`). Converts named materials (`diffuse`, `mirror`, `glass`, `emissive`) into an indexed `std::vector<Material>` and parses `sphere`, `aabb`, `plane`, and `triangle` primitives. Automatically tessellates the rectangular `AreaLight` into two emissive triangles so specular/primary rays can intersect the light source directly.
* **Dirty-Flag Camera State (`Camera` & `Input`):** `Input` captures mouse movement when left-clicked (`GLFW_CURSOR_DISABLED`) and integrates `WASD` + `Space`/`Left Shift` movement scaled by frame delta time `dt`. Any change to `position_`, `yaw_`, or `pitch_` sets `Camera::dirty_ = true`, which triggers a full accumulation buffer wipe on the next frame so stale samples never smear across camera motion.

### Block B: Vulkan Presentation & External Memory (`VulkanContext`)
* **Swapchain & Frames-in-Flight:** Uses double buffering (`kMaxFramesInFlight = 2`) with per-frame `VkFence`, `imageAvailableSemaphore`, and `renderFinishedSemaphore` objects. Prefers `VK_PRESENT_MODE_MAILBOX_KHR` for low-latency presentation, falling back to `VK_PRESENT_MODE_FIFO_KHR` under X11 VSync constraints.
* **Linear AOV Memory Ownership:** Creates four `VkImage` objects (`colorAov_`, `normalsAov_`, `albedoAov_`, `depthAov_`) with `VK_IMAGE_TILING_LINEAR` and `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`. Queries `vkGetImageSubresourceLayout()` to extract hardware row padding (`rowPitch`), ensuring CUDA threads write to exact scanline offsets.
* **Descriptor Switching (`selectAov`):** Dynamically rewrites binding `0` (`VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER`) of `quadDescSet_` when the user presses keys `1`–`4`, allowing instant visual inspection of any AOV without recompiling pipelines.

### Block C: Zero-Copy Interop Bridge (`CudaInterop`)
* **Memory Mapping (`ImportAov`):** Calls `vkGetMemoryFdKHR()` to obtain a Linux file descriptor for each AOV's `VkDeviceMemory`, imports it via `cudaImportExternalMemory()`, and maps it to a raw device pointer (`uchar4*` or `float*`) via `cudaExternalMemoryGetMappedBuffer()`.
* **Semaphore Bridging:** Imports `cudaSemaphore_` via `vkGetSemaphoreFdKHR()` and `cudaImportExternalSemaphore()`, exposing `waitForVulkan(stream)` and `signalVulkan(stream)` to enforce strict GPU-side mutual exclusion on the shared AOV buffers.

### Block D: CUDA Path Tracer & AOV Converters (`source/cuda/`)
* **Progressive Monte Carlo Integration (`RayTracer.cu`, `PathIntegrator.cuh`):** Dispatches a 2D grid of `16x16` thread blocks. Each thread traces one sub-pixel jittered ray up to 10 bounces using Next Event Estimation (NEE), Multiple Importance Sampling (MIS), Schlick Fresnel glass refraction/reflection, Beer-Lambert absorption, and Russian Roulette termination.
* **Layout & Color Space Translation (`AovKernels.cu`):** Converts `accum_` (`float4` sum) and row-pitched `BGRA8` Vulkan images into contiguous `RGBA` `float4` buffers expected by OptiX, and packs denoised `float4` output back into tone-mapped sRGB `BGRA8`.

### Block E: Runtime AI Denoising (`OptixDenoiserWrapper`)
* **Driver-Level Neural Inference:** Dynamically loads `libnvoptix.so` at runtime via `optixInit()`. Configures `OPTIX_DENOISER_MODEL_KIND_HDR` with `guideAlbedo` and `guideNormal` inputs, computes per-frame scene HDR intensity (`optixDenoiserComputeIntensity`), and runs neural denoising (`optixDenoiserInvoke`) directly on device pointers in VRAM.

### Block F: Frame Orchestrator (`Renderer`)
* **Lifecycle & Resize Handling:** Coordinates scene uploads (`uploadScene()`), swapchain resize recovery (`onSwapchainRecreated()`—tearing down and re-importing `CudaInterop` and `OptixDenoiserWrapper` when window dimensions change), and periodic window title telemetry (`updateTitle()` every `0.5s`).
