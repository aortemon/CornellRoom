@page page_optix NVIDIA OptiX AI Denoiser Integration

## 1. Header-Only Driver Stub Architecture (`optix_function_table_definition.h`)

A defining architectural feature of NVIDIA OptiX 7/8 is that the OptiX SDK **does not distribute any compiled `.so` or `.a` binaries** to link against at build time. Instead, the neural network weights and Tensor Core inference engine live inside **`libnvoptix.so`**, which is shipped directly with the proprietary NVIDIA GPU display driver (`Driver 595.84` on our system).

**CornellRoom** integrates OptiX through its header-only function-table stub mechanism:

```mermaid
flowchart LR
    subgraph CompileTime["Compile Time (CornellRoom Executable)"]
        StubHdr["optix.h & optix_stubs.h<br/>Inline Wrapper Functions"]
        FuncDef["optix_function_table_definition.h<br/>(Included in OptixDenoiser.cpp)<br/>Instantiates g_optixFunctionTable"]
        LibDL["libdl (-ldl)<br/>POSIX Dynamic Linker"]
    end

    subgraph Runtime["Runtime (optixInit() Call)"]
        Loader["optixInit() Stub Loader"]
        DriverSO["/usr/lib/x86_64-linux-gnu/libnvoptix.so.1<br/>(NVIDIA Display Driver 595.84)"]
        TensorCores["RTX 3050 Tensor Cores<br/>(U-Net AI Denoiser Inference)"]
    end

    StubHdr --> FuncDef
    FuncDef --> Loader
    LibDL -. "dlopen() / dlsym()" .-> Loader
    Loader -- "Populates Function Pointers" --> DriverSO
    DriverSO -- "Executes on Stream" --> TensorCores
```

### How Dynamic Resolution Works
1. **Function Table Instantiation:** `source/render/OptixDenoiser.cpp` includes `<optix_function_table_definition.h>` exactly once in the binary. This defines the global symbol `OptixFunctionTable g_optixFunctionTable = {}`, a struct of null function pointers corresponding to every OptiX API entry point.
2. **Runtime Driver Binding (`optixInit`):** During `OptixDenoiserWrapper::initialize()`, calling `optixInit()` invokes `dlopen()` (via linked `libdl`) to locate `libnvoptix.so` inside the active NVIDIA driver installation, queries `optixQueryFunctionTable()`, and fills every pointer inside `g_optixFunctionTable`.
3. **Zero-Overhead Dispatch:** Every subsequent API call (`optixDeviceContextCreate`, `optixDenoiserCreate`, `optixDenoiserSetup`, `optixDenoiserComputeIntensity`, `optixDenoiserInvoke`) compiles to an indirect call through `g_optixFunctionTable` directly into driver-managed GPU code, automatically benefiting from driver-level neural model updates without recompiling `CornellRoom`.

---

## 2. Denoiser Initialization & VRAM Allocation (`OptixDenoiserWrapper::initialize`)

When `Renderer` starts up (or after a window resize triggers `Renderer::onSwapchainRecreated()`), `OptixDenoiserWrapper::initialize()` prepares the AI denoiser for the exact swapchain resolution `(width, height)`:

1. **Primary CUDA Context Acquisition:** Because OptiX binds its device context to an active CUDA Driver API `CUcontext`, `Renderer` first calls `cudaFree(nullptr)` to force lazy initialization of the CUDA Runtime primary context, then retrieves it with `cuCtxGetCurrent(&cu_ctx)` and passes it to `optixDeviceContextCreate()`.
2. **HDR Model with AOV Guide Layers:** Calls `optixDenoiserCreate()` with `OPTIX_DENOISER_MODEL_KIND_HDR` and configures `OptixDenoiserOptions`:
   * `denoiser_options.guideAlbedo = 1;` — Supplies primary-hit surface reflectance so the neural network distinguishes high-frequency surface texture/color boundaries from Monte Carlo illumination noise.
   * `denoiser_options.guideNormal = 1;` — Supplies primary-hit world-space surface normals so sharp geometric edges, corners, and curved sphere silhouettes remain crisp without spatial blurring.
3. **State & Scratch Buffer Sizing:** Queries `optixDenoiserComputeMemoryResources(m_denoiser, width, height, &sizes)` and allocates three device buffers via `cudaMalloc`:
   * `m_denoiserState` (`sizes.stateSizeInBytes`): Persistent internal neural network state for the current resolution.
   * `m_scratch` (`sizes.withoutOverlapScratchSizeInBytes`): Temporary workspace memory used for intermediate U-Net feature maps during inference.
   * `m_intensity` (`sizeof(float)`): Single device float storing the scene's auto-computed average log luminance.
4. **Setup:** Calls `optixDenoiserSetup()` on `stream_` to precompute internal tiling/plan metadata for `(width, height)`.

---

## 3. Per-Frame AI Denoising Data Flow (`OptixDenoiserWrapper::denoise`)

When the user enables denoising (`Key N`, `denoiseEnabled_ == true`) while viewing the primary color output (`DisplayMode::Color`), `Renderer::drawFrame()` executes a four-stage GPU pipeline on `stream_` without touching host memory:

```mermaid
flowchart LR
    subgraph SharedVulkan["Shared Vulkan–CUDA Interop VRAM (Row-Pitched BGRA8)"]
        AlbedoAOV["out.albedo<br/>(uchar4, rowPitch)"]
        NormalAOV["out.normals<br/>(uchar4, rowPitch)"]
        ColorAOV["out.color<br/>(uchar4, rowPitch)"]
    end

    subgraph CudaLinear["Contiguous Linear CUDA Buffers (OPTIX_PIXEL_FORMAT_FLOAT4)"]
        AccumBuf["accum_ (float4)<br/>Summed HDR Radiance"]
        InColor["d_denoiseColor_ (float4)<br/>Linear HDR Beauty"]
        InAlbedo["d_denoiseAlbedo_ (float4)<br/>Linear Albedo [0, 1]"]
        InNormal["d_denoiseNormal_ (float4)<br/>World Normals [-1, 1]"]
        OutColor["d_denoiseOutput_ (float4)<br/>Denoised Linear HDR"]
    end

    AccumBuf -- "launchExtractAccum()<br/>accum.rgb / accum.w" --> InColor
    AlbedoAOV -- "launchConvertToFloat4()<br/>BGRA8 -> RGBA float4" --> InAlbedo
    NormalAOV -- "launchConvertNormalsToFloat4()<br/>[0,255] BGRA -> [-1,1] XYZ" --> InNormal

    InColor --> Intensity["optixDenoiserComputeIntensity()<br/>-> m_intensity"]
    InColor --> Invoke["optixDenoiserInvoke()<br/>(libnvoptix.so AI Inference)"]
    InAlbedo --> Invoke
    InNormal --> Invoke
    Intensity --> Invoke

    Invoke --> OutColor
    OutColor -- "launchConvertToUchar4()<br/>Reinhard + sRGB -> BGRA8" --> ColorAOV
```

### Why Separate Format-Conversion Kernels Are Necessary
1. **Un-Tonemapped Linear HDR Input:** `out.color` already has Reinhard tone mapping and sRGB gamma compression applied so Vulkan can display it directly. Feeding tone-mapped sRGB values into an HDR denoiser crushes highlights and distorts energy conservation. `launchExtractAccum()` instead divides raw `accum_.xyz` by `accum_.w` to feed true linear HDR radiance into OptiX.
2. **Contiguous Stride vs. Vulkan `rowPitch`:** Vulkan's `VK_IMAGE_TILING_LINEAR` images pad each scanline to hardware alignment boundaries (`rowPitch`). The conversion kernels (`AovKernels.cu`) read pitched memory (`base + y * rowPitch + x * 4`) and write tightly packed arrays (`width * sizeof(float) * 4`) expected by `OptixImage2D`.
3. **Channel Swizzling & Range Unpacking:** Unpacks `BGRA` byte order into `RGBA` (`float4.x = R, .y = G, .z = B`) and maps quantized `[0, 255]` normals back into signed `[-1.0F, 1.0F]` unit vectors.
4. **Automatic HDR Exposure Scaling:** Before invoking the denoiser, `optixDenoiserComputeIntensity()` analyzes `d_denoiseColor_` on the GPU and writes the scene's log-average luminance into `m_intensity`, allowing the neural network to handle both dim interior corners and bright emissive sources without manual exposure tuning.
