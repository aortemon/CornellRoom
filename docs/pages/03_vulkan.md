@page page_vulkan Vulkan Subsystem

## 1. Role of Vulkan in CornellRoom

In **CornellRoom**, Vulkan is used strictly as a low-overhead **GPU memory allocator and presentation backend**. Rather than rasterizing 3D scene meshes, Vulkan allocates four linear-tiled Arbitrary Output Variable (AOV) textures in device-local VRAM, exports their memory and synchronization handles to CUDA via Linux POSIX file descriptors, and renders a single fullscreen triangle (`vkCmdDraw(cmd, 3, 1, 0, 0)`) that samples whichever AOV texture is currently active.

---

## 2. Vulkan Initialization & Resource Graph

The diagram below illustrates how `VulkanContext` constructs the device, swapchain, synchronization primitives, linear AOV images, and fullscreen graphics pipeline:

```mermaid
flowchart TB
    Init["VulkanContext::VulkanContext(window)"] --> Inst["createInstance()<br/>VK_API_VERSION_1_2 + GLFW Exts"]
    Inst --> Surf["createSurface()<br/>glfwCreateWindowSurface()"]
    Surf --> Phys["pickPhysicalDevice()<br/>Prioritize DISCRETE_GPU + Verify FD Exts"]
    Phys --> Log["createLogicalDevice()<br/>Graphics & Present Queues + 5 Device Exts"]

    Log --> Swap["createSwapchain()<br/>B8G8R8A8_UNORM + MAILBOX / FIFO"]
    Swap --> Views["createImageViews()"]
    Views --> RP["createRenderPass()<br/>1 Color Attachment -> PRESENT_SRC_KHR"]
    RP --> FB["createFramebuffers()"]

    Log --> Cmd["createCommandPool() & createCommandBuffers()<br/>(kMaxFramesInFlight = 2)"]
    Log --> Sync["createSyncObjects()<br/>Per-Frame Fences/Semaphores + Exportable cudaSemaphore_"]
    Log --> AOV["createAllAovs()<br/>colorAov_, normalsAov_, albedoAov_, depthAov_"]
    Log --> Pipe["createQuadPipeline()<br/>fullscreen.vert.spv + fullscreen.frag.spv"]
```

---

## 3. Physical Device Selection & Required Extensions

`VulkanContext::pickPhysicalDevice()` enumerates all Vulkan-capable GPUs on the system, prioritizing discrete GPUs (`VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU`, such as the NVIDIA GeForce RTX 3050 Laptop GPU) and falling back to any suitable device if none is discrete. A physical device is accepted only if it provides:

1. **Queue Families:** A graphics-capable queue family (`VK_QUEUE_GRAPHICS_BIT`) and a presentation-capable queue family (`vkGetPhysicalDeviceSurfaceSupportKHR`).
2. **Device Extensions:**
   * `VK_KHR_swapchain` — Swapchain creation and image presentation.
   * `VK_KHR_external_memory` & `VK_KHR_external_memory_fd` — Exporting `VkDeviceMemory` allocations as Linux opaque file descriptors (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`).
   * `VK_KHR_external_semaphore` & `VK_KHR_external_semaphore_fd` — Exporting `VkSemaphore` objects as Linux opaque file descriptors (`VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`).

---

## 4. Linear AOV Image Allocation (`createAovImage`)

Standard Vulkan textures use `VK_IMAGE_TILING_OPTIMAL` (vendor-specific block-swizzled layouts) which cannot be indexed via raw pointer arithmetic in CUDA kernels. To enable zero-copy direct writes from CUDA threads (`base + y * rowPitch + x * 4`), `VulkanContext::createAovImage()` creates each AOV with linear row-major memory layout:

| AOV Member | Vulkan Format | Bytes/Pixel | Usage Flags | Tiling |
| :--- | :--- | :--- | :--- | :--- |
| `colorAov_` | `VK_FORMAT_B8G8R8A8_UNORM` | 4 | `STORAGE_BIT \| SAMPLED_BIT` | `VK_IMAGE_TILING_LINEAR` |
| `normalsAov_` | `VK_FORMAT_B8G8R8A8_UNORM` | 4 | `STORAGE_BIT \| SAMPLED_BIT` | `VK_IMAGE_TILING_LINEAR` |
| `albedoAov_` | `VK_FORMAT_B8G8R8A8_UNORM` | 4 | `STORAGE_BIT \| SAMPLED_BIT` | `VK_IMAGE_TILING_LINEAR` |
| `depthAov_` | `VK_FORMAT_R32_SFLOAT` | 4 | `STORAGE_BIT \| SAMPLED_BIT` | `VK_IMAGE_TILING_LINEAR` |

### Allocation & Pitch Query Steps
1. **External Image Creation:** Attaches `VkExternalMemoryImageCreateInfo` (`handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`) to `VkImageCreateInfo`.
2. **Device-Local VRAM Allocation:** Selects a memory heap with `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` and chains `VkExportMemoryAllocateInfo` onto `VkMemoryAllocateInfo` so `CudaInterop` can later call `vkGetMemoryFdKHR()`.
3. **Subresource Row Pitch Query:** Calls `vkGetImageSubresourceLayout()` on `VK_IMAGE_ASPECT_COLOR_BIT` to retrieve `layout.rowPitch` in bytes. Even for a 1280-pixel-wide image, hardware alignment constraints may pad `rowPitch` beyond `1280 * 4` bytes; passing `aov.rowPitch` to CUDA prevents horizontal scanline skewing.
4. **Initial Layout Transition:** Submits a one-time command buffer transitioning the image from `VK_IMAGE_LAYOUT_UNDEFINED` to `VK_IMAGE_LAYOUT_GENERAL` so CUDA can write to it immediately on frame 0.

---

## 5. Fullscreen Presentation Pipeline & Image Layout Transitions

`VulkanContext::createQuadPipeline()` builds a minimal graphics pipeline without vertex buffers (`VkPipelineVertexInputStateCreateInfo` has zero bindings). The vertex shader (`fullscreen.vert`) generates an oversized screen-covering triangle procedurally from `gl_VertexIndex` (`0, 1, 2`), and the fragment shader (`fullscreen.frag`) samples `layout(binding = 0) uniform sampler2D uTex`.

When the user switches visualization modes (`1`–`4`), `VulkanContext::selectAov(DisplayMode)` updates `quadDescSet_` via `vkUpdateDescriptorSets()` to bind the chosen AOV's `VkImageView` and nearest-neighbor `VkSampler`.

### Per-Frame Barrier & Semaphore Sequence (`VulkanContext::drawFrame`)

```mermaid
sequenceDiagram
    autonumber
    participant CPU as VulkanContext::drawFrame()
    participant Cmd as Command Buffer
    participant AOV as Active AovImage
    participant Queue as graphicsQueue_
    participant WSI as presentQueue_

    CPU->>CPU: vkWaitForFences(inFlightFences_[currentFrame_])
    CPU->>WSI: vkAcquireNextImageKHR() -> image_index
    CPU->>Cmd: vkBeginCommandBuffer()
    Cmd->>AOV: Barrier: GENERAL -> SHADER_READ_ONLY_OPTIMAL<br/>(ACCESS_MEMORY_WRITE -> ACCESS_SHADER_READ)
    Cmd->>Cmd: vkCmdBeginRenderPass() -> vkCmdBindPipeline(quadPipeline_)
    Cmd->>Cmd: vkCmdBindDescriptorSets(quadDescSet_) -> vkCmdDraw(3, 1, 0, 0)
    Cmd->>Cmd: vkCmdEndRenderPass()
    Cmd->>AOV: Barrier: SHADER_READ_ONLY_OPTIMAL -> GENERAL<br/>(ACCESS_SHADER_READ -> ACCESS_MEMORY_WRITE)
    Cmd->>Cmd: vkEndCommandBuffer()

    CPU->>Queue: vkQueueSubmit()<br/>Wait: [imageAvailableSemaphore, cudaSemaphore_]<br/>Signal: [renderFinishedSemaphore, cudaSemaphore_]
    CPU->>WSI: vkQueuePresentKHR(image_index)<br/>Wait: [renderFinishedSemaphore]
```

---

## 6. Window Resize & Swapchain Recreation (`recreateSwapchain`)

When the GLFW framebuffer size changes or `vkAcquireNextImageKHR` / `vkQueuePresentKHR` returns `VK_ERROR_OUT_OF_DATE_KHR` or `VK_SUBOPTIMAL_KHR`:
1. If the window is minimized (`w == 0 || h == 0`), `recreateSwapchain()` blocks in `glfwWaitEvents()` until a non-zero extent is restored.
2. Calls `vkDeviceWaitIdle(device_)`, destroys all four AOV images/memories/views/samplers, and cleans up old framebuffers, image views, and swapchain.
3. Rebuilds the swapchain, framebuffers, and all four linear AOVs at the new resolution, re-binds the active AOV descriptor, and sets `swapchainRecreated_ = true` so `Renderer::onSwapchainRecreated()` re-imports the new POSIX memory file descriptors into CUDA and resizes OptiX buffers.


@page page_vulkan Vulkan Subsystem

## 1. Role of Vulkan in CornellRoom

In **CornellRoom**, Vulkan is used strictly as a low-overhead **GPU memory allocator and presentation backend**. Rather than rasterizing 3D scene meshes, Vulkan allocates four linear-tiled Arbitrary Output Variable (AOV) textures in device-local VRAM, exports their memory and synchronization handles to CUDA via Linux POSIX file descriptors, and renders a single fullscreen triangle (`vkCmdDraw(cmd, 3, 1, 0, 0)`) that samples whichever AOV texture is currently active.

---

## 2. Vulkan Initialization & Resource Graph

The diagram below illustrates how `VulkanContext` constructs the device, swapchain, synchronization primitives, linear AOV images, and fullscreen graphics pipeline:

```mermaid
flowchart TB
    Init["VulkanContext::VulkanContext(window)"] --> Inst["createInstance()<br/>VK_API_VERSION_1_2 + GLFW Exts"]
    Inst --> Surf["createSurface()<br/>glfwCreateWindowSurface()"]
    Surf --> Phys["pickPhysicalDevice()<br/>Prioritize DISCRETE_GPU + Verify FD Exts"]
    Phys --> Log["createLogicalDevice()<br/>Graphics & Present Queues + 5 Device Exts"]

    Log --> Swap["createSwapchain()<br/>B8G8R8A8_UNORM + MAILBOX / FIFO"]
    Swap --> Views["createImageViews()"]
    Views --> RP["createRenderPass()<br/>1 Color Attachment -> PRESENT_SRC_KHR"]
    RP --> FB["createFramebuffers()"]

    Log --> Cmd["createCommandPool() & createCommandBuffers()<br/>(kMaxFramesInFlight = 2)"]
    Log --> Sync["createSyncObjects()<br/>Per-Frame Fences/Semaphores + Exportable cudaSemaphore_"]
    Log --> AOV["createAllAovs()<br/>colorAov_, normalsAov_, albedoAov_, depthAov_"]
    Log --> Pipe["createQuadPipeline()<br/>fullscreen.vert.spv + fullscreen.frag.spv"]
```

---

## 3. Physical Device Selection & Required Extensions

`VulkanContext::pickPhysicalDevice()` enumerates all Vulkan-capable GPUs on the system, prioritizing discrete GPUs (`VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU`, such as the NVIDIA GeForce RTX 3050 Laptop GPU) and falling back to any suitable device if none is discrete. A physical device is accepted only if it provides:

1. **Queue Families:** A graphics-capable queue family (`VK_QUEUE_GRAPHICS_BIT`) and a presentation-capable queue family (`vkGetPhysicalDeviceSurfaceSupportKHR`).
2. **Device Extensions:**
   * `VK_KHR_swapchain` — Swapchain creation and image presentation.
   * `VK_KHR_external_memory` & `VK_KHR_external_memory_fd` — Exporting `VkDeviceMemory` allocations as Linux opaque file descriptors (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`).
   * `VK_KHR_external_semaphore` & `VK_KHR_external_semaphore_fd` — Exporting `VkSemaphore` objects as Linux opaque file descriptors (`VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`).

---

## 4. Linear AOV Image Allocation (`createAovImage`)

Standard Vulkan textures use `VK_IMAGE_TILING_OPTIMAL` (vendor-specific block-swizzled layouts) which cannot be indexed via raw pointer arithmetic in CUDA kernels. To enable zero-copy direct writes from CUDA threads (`base + y * rowPitch + x * 4`), `VulkanContext::createAovImage()` creates each AOV with linear row-major memory layout:

| AOV Member | Vulkan Format | Bytes/Pixel | Usage Flags | Tiling |
| :--- | :--- | :--- | :--- | :--- |
| `colorAov_` | `VK_FORMAT_B8G8R8A8_UNORM` | 4 | `STORAGE_BIT \| SAMPLED_BIT` | `VK_IMAGE_TILING_LINEAR` |
| `normalsAov_` | `VK_FORMAT_B8G8R8A8_UNORM` | 4 | `STORAGE_BIT \| SAMPLED_BIT` | `VK_IMAGE_TILING_LINEAR` |
| `albedoAov_` | `VK_FORMAT_B8G8R8A8_UNORM` | 4 | `STORAGE_BIT \| SAMPLED_BIT` | `VK_IMAGE_TILING_LINEAR` |
| `depthAov_` | `VK_FORMAT_R32_SFLOAT` | 4 | `STORAGE_BIT \| SAMPLED_BIT` | `VK_IMAGE_TILING_LINEAR` |

### Allocation & Pitch Query Steps
1. **External Image Creation:** Attaches `VkExternalMemoryImageCreateInfo` (`handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`) to `VkImageCreateInfo`.
2. **Device-Local VRAM Allocation:** Selects a memory heap with `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` and chains `VkExportMemoryAllocateInfo` onto `VkMemoryAllocateInfo` so `CudaInterop` can later call `vkGetMemoryFdKHR()`.
3. **Subresource Row Pitch Query:** Calls `vkGetImageSubresourceLayout()` on `VK_IMAGE_ASPECT_COLOR_BIT` to retrieve `layout.rowPitch` in bytes. Even for a 1280-pixel-wide image, hardware alignment constraints may pad `rowPitch` beyond `1280 * 4` bytes; passing `aov.rowPitch` to CUDA prevents horizontal scanline skewing.
4. **Initial Layout Transition:** Submits a one-time command buffer transitioning the image from `VK_IMAGE_LAYOUT_UNDEFINED` to `VK_IMAGE_LAYOUT_GENERAL` so CUDA can write to it immediately on frame 0.

---

## 5. Why Vertex & Fragment Shaders Are Needed (`fullscreen.vert` / `fullscreen.frag`)

Because **CUDA** is purely a compute API (GPGPU), it can trace rays and write pixel buffers in VRAM, but it has **no direct access to the operating system's windowing system (X11/Wayland)** or display swapchain. Presenting rendered pixels to the screen is the responsibility of **Vulkan**, and modern Vulkan requires a programmable graphics pipeline with both a vertex stage and a fragment stage to rasterize an image into a swapchain attachment.

### Responsibilities of Each Shader
1. **`shaders/fullscreen.vert` (Bufferless Fullscreen Triangle Generator):**
   * `VulkanContext::createQuadPipeline()` configures `VkPipelineVertexInputStateCreateInfo` with **zero vertex bindings**—no vertex buffer (`VkBuffer`) is allocated or uploaded from the CPU.
   * During `drawFrame()`, a single draw call `vkCmdDraw(cmd, 3, 1, 0, 0)` invokes the vertex shader 3 times (`gl_VertexIndex` = `0, 1, 2`).
   * The vertex shader procedurally computes oversized Normalized Device Coordinates (`[-1, 3]`) and UV texture coordinates (`[0, 2]`), forming a single giant triangle that completely covers the viewport without diagonal seam artifacts.
2. **`shaders/fullscreen.frag` (Active AOV Sampler & Format Adapter):**
   * Binds `layout(binding = 0) uniform sampler2D uTex` pointing to whichever AOV (`colorAov_`, `normalsAov_`, `albedoAov_`, or `depthAov_`) is currently active.
   * Samples the texture at interpolated `vUV` coordinates and outputs the final pixel color to the swapchain framebuffer.

### Why a Shader Pipeline Is Preferred Over `vkCmdCopyImage` / `vkCmdBlitImage`
* **Cross-Format Compatibility:** `depthAov_` uses single-channel 32-bit floating-point storage (`VK_FORMAT_R32_SFLOAT`), whereas the window swapchain uses 8-bit BGRA (`VK_FORMAT_B8G8R8A8_UNORM`). The Vulkan specification prohibits direct `vkCmdCopyImage` between incompatible formats, whereas a fragment shader reads `R32_SFLOAT` seamlessly and maps/visualizes depth values on the fly.
* **Zero-Cost AOV Switching (`1`–`4`):** Switching between Color, Normals, Albedo, and Depth requires only a lightweight `vkUpdateDescriptorSets()` call (`selectAov()`) without re-recording copy commands or adding layout-transfer dependencies.

---

## 6. Fullscreen Presentation Pipeline & Image Layout Transitions

When the user switches visualization modes (`1`–`4`), `VulkanContext::selectAov(DisplayMode)` updates `quadDescSet_` via `vkUpdateDescriptorSets()` to bind the chosen AOV's `VkImageView` and nearest-neighbor `VkSampler`.

### Per-Frame Barrier & Semaphore Sequence (`VulkanContext::drawFrame`)

```mermaid
sequenceDiagram
    autonumber
    participant CPU as VulkanContext::drawFrame()
    participant Cmd as Command Buffer
    participant AOV as Active AovImage
    participant Queue as graphicsQueue_
    participant WSI as presentQueue_

    CPU->>CPU: vkWaitForFences(inFlightFences_[currentFrame_])
    CPU->>WSI: vkAcquireNextImageKHR() -> image_index
    CPU->>Cmd: vkBeginCommandBuffer()
    Cmd->>AOV: Barrier: GENERAL -> SHADER_READ_ONLY_OPTIMAL<br/>(ACCESS_MEMORY_WRITE -> ACCESS_SHADER_READ)
    Cmd->>Cmd: vkCmdBeginRenderPass() -> vkCmdBindPipeline(quadPipeline_)
    Cmd->>Cmd: vkCmdBindDescriptorSets(quadDescSet_) -> vkCmdDraw(3, 1, 0, 0)
    Cmd->>Cmd: vkCmdEndRenderPass()
    Cmd->>AOV: Barrier: SHADER_READ_ONLY_OPTIMAL -> GENERAL<br/>(ACCESS_SHADER_READ -> ACCESS_MEMORY_WRITE)
    Cmd->>Cmd: vkEndCommandBuffer()

    CPU->>Queue: vkQueueSubmit()<br/>Wait: [imageAvailableSemaphore, cudaSemaphore_]<br/>Signal: [renderFinishedSemaphore, cudaSemaphore_]
    CPU->>WSI: vkQueuePresentKHR(image_index)<br/>Wait: [renderFinishedSemaphore]
```

---

## 7. Window Resize & Swapchain Recreation (`recreateSwapchain`)

When the GLFW framebuffer size changes or `vkAcquireNextImageKHR` / `vkQueuePresentKHR` returns `VK_ERROR_OUT_OF_DATE_KHR` or `VK_SUBOPTIMAL_KHR`:
1. If the window is minimized (`w == 0 || h == 0`), `recreateSwapchain()` blocks in `glfwWaitEvents()` until a non-zero extent is restored.
2. Calls `vkDeviceWaitIdle(device_)`, destroys all four AOV images/memories/views/samplers, and cleans up old framebuffers, image views, and swapchain.
3. Rebuilds the swapchain, framebuffers, and all four linear AOVs at the new resolution, re-binds the active AOV descriptor, and sets `swapchainRecreated_ = true` so `Renderer::onSwapchainRecreated()` re-imports the new POSIX memory file descriptors into CUDA and resizes OptiX buffers.
