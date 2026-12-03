@page page_build_and_run Building & Running

## 1. System & Hardware Requirements

To compile and run **CornellRoom**, you need:
* **GPU:** NVIDIA GPU with CUDA Compute Capability `sm_75+` (Turing, Ampere, Ada Lovelace, or newer; tested on **NVIDIA GeForce RTX 3050 Laptop GPU**, `sm_86`).
* **Operating System:** Linux (`Ubuntu 22.04` / `24.04 LTS`, `x86_64`) running an X11 (`Xorg`) or XWayland session.
* **Compiler & Build System:** C++17 compiler (`GCC 11+` or `Clang 14+`) and `CMake 3.20+`.

---

## 2. Installing Dependencies & SDKs

### Step 1: System Packages (GLFW, GLM, nlohmann/json, Build Tools)
Install the C++ build toolchain, windowing/math/JSON libraries, and Doxygen via `apt`:

```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build git \
    libglfw3-dev libglm-dev nlohmann-json3-dev \
    doxygen graphviz
```

### Step 2: NVIDIA GPU Driver & CUDA Toolkit
1. Ensure the proprietary **NVIDIA Linux Driver** (`525+`, tested with `595.84`) is installed and active (`nvidia-smi`). The display driver automatically installs `libnvoptix.so`, which is required at runtime by the OptiX AI Denoiser.
2. Install the **NVIDIA CUDA Toolkit** (`12.0+`) from the official NVIDIA CUDA Downloads portal:
   * Official link: https://nvidia.com
3. Verify that `nvcc` is available in your `PATH`:
   ```bash
   nvcc --version
   ```

### Step 3: Khronos / LunarG Vulkan SDK
1. Download the Linux tarball of the **Vulkan SDK** (`1.3+` / `1.4.363.0`) from the official LunarG Vulkan SDK portal:
   * Official link: https://lunarg.com
2. Extract the SDK into `/opt/VulkanSDK` (creating `/opt/VulkanSDK/<version>`, e.g., `/opt/VulkanSDK/1.4.363.0`):
   ```bash
   sudo mkdir -p /opt/VulkanSDK
   sudo tar -xf vulkansdk-linux-x86_64-<version>.tar.xz -C /opt/VulkanSDK
   ```
3. Before running CMake, source the SDK's `setup-env.sh` script in your terminal so `VULKAN_SDK`, `PATH` (for `glslc`), and `LD_LIBRARY_PATH` are configured:
   ```bash
   source /opt/VulkanSDK/1.4.363.0/setup-env.sh
   ```

### Step 4: NVIDIA OptiX SDK (Header-Only)
1. Download the **NVIDIA OptiX SDK** (`7.4+` or `8.x`) from the NVIDIA Developer portal (requires a free NVIDIA Developer account):
   * Official link: https://nvidia.com
2. Install/extract the SDK headers to `/opt/OptiXSDK` so that `/opt/OptiXSDK/include/optix.h` and `/opt/OptiXSDK/include/optix_function_table_definition.h` exist:
   ```bash
   sudo mkdir -p /opt/OptiXSDK
   sudo sh NVIDIA-OptiX-SDK-<version>-linux64-x86_64.sh --prefix=/opt/OptiXSDK --skip-license
   ```
   *(If you install OptiX to a custom folder, pass `-DOPTIX_ROOT=/your/custom/path` during CMake configuration.)*

---

## 3. Building the Project (CMake)

1. Navigate to the project root directory and source the Vulkan SDK environment:
   ```bash
   source /opt/VulkanSDK/1.4.363.0/setup-env.sh
   ```
2. Create an out-of-source `build` directory, configure with CMake (`Release` mode is strongly recommended for real-time CUDA path tracing), and compile using all available CPU cores:
   ```bash
   mkdir -p build
   cd build
   cmake -DCMAKE_BUILD_TYPE=Release ..
   cmake --build . -j\$(nproc)
   ```

### What CMake Automates During Compilation
* Compiles `source/cuda/RayTracer.cu` and `source/cuda/AovKernels.cu` into the `cornell_cuda` static library targeting `CMAKE_CUDA_ARCHITECTURES = 86` (adjust `86` in `CMakeLists.txt` if building for Turing `75` or Ada `89`).
* Invokes `glslc` to compile `shaders/fullscreen.vert` and `shaders/fullscreen.frag` into SPIR-V bytecode (`fullscreen.vert.spv` and `fullscreen.frag.spv`).
* Copies `scenes/` and compiled `shaders/*.spv` into `build/scenes/` and `build/shaders/` via `POST_BUILD` commands.

---

## 4. Running the Application

Launch the compiled binary from inside the `build/` directory (or from the project root where `shaders/*.spv` and `scenes/` are accessible):

```bash
cd build
./CornellRoom
```
