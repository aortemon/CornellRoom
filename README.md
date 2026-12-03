# CornellRoom

Interactive, physically based unidirectional Monte Carlo **Path Tracer** built with **C++17**, **NVIDIA CUDA**, **NVIDIA OptiX**, and **Vulkan 1.2**.

**Full Documentation & Architecture Guide:** [aortemon.github.io/CornellRoom](https://aortemon.github.io/CornellRoom)

---

## Key Features

* **Vulkan–CUDA Interop:** Zero-copy VRAM sharing via external memory and semaphore extensions.
* **Physically Based Rendering:** Unidirectional path tracing (up to 10 bounces) featuring NEE, MIS, Schlick Fresnel, Beer–Lambert volumetric absorption, and Russian Roulette.
* **OptiX AI Denoiser:** Real-time driver denoising guided by normal and albedo AOVs.
* **Interactive UI & Hot-Reload:** 6-DOF camera controls, live AOV debug views, denoising toggles, and JSON scene hot-reloading.

---

## Quick Build & Run (Linux)

### Prerequisites
* NVIDIA GPU (Ampere `sm_86` or newer) with driver `525+`
* CUDA Toolkit `12.0+`, Vulkan SDK `1.3+`, and NVIDIA OptiX SDK headers
* C++17 compiler, CMake `3.20+`, `glfw3`, `glm`, `nlohmann-json`

### Build Steps
```bash
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j\$(nproc)
./CornellRoom
```

---

## Controls

| Input | Action |
| :--- | :--- |
| **Left Click** | Toggle camera mouse capture |
| **W / A / S / D** | Move camera |
| **Space / Left Shift** | Move camera up / down |
| **1 / 2 / 3 / 4** | Switch AOV view (**Color** / **Normals** / **Albedo** / **Depth**) |
| **N** | Toggle **OptiX AI Denoiser** |
| **M** | Reset camera position |
| **R** | Hot-reload scene JSON |
| **Esc** | Exit application |
