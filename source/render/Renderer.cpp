/**
 * @file Renderer.cpp
 * @brief Frame orchestration, scene GPU upload, progressive accumulation, OptiX invocation, and HUD title telemetry.
 */
#include "render/Renderer.hpp"

#include <cuda.h>

#include <cmath>
#include <cstdio>
#include <glm/gtc/constants.hpp>
#include <stdexcept>

#include "core/Input.hpp"
#include "cuda/RayTracer.hpp"
#include "render/Camera.hpp"
#include "render/CudaInterop.hpp"
#include "render/VulkanContext.hpp"
#include "scene/SceneParser.hpp"

#ifndef SCENES_DIR
#define SCENES_DIR "scenes"
#endif


Renderer::~Renderer() {
    if (interop_) {
        cudaStreamSynchronize(stream_);
        delete interop_;
        interop_ = nullptr;
    }

    if (dPrimitives_) {
      cudaFree(dPrimitives_);
    }
    if (dMaterials_) {
      cudaFree(dMaterials_);
    }

    if (accum_) {
      cudaFree(accum_);
    }

    if (d_denoiseColor_) {
      cudaFree(d_denoiseColor_);
    }
    if (d_denoiseAlbedo_) {
      cudaFree(d_denoiseAlbedo_);
    }
    if (d_denoiseNormal_) {
      cudaFree(d_denoiseNormal_);
    }
    if (d_denoiseOutput_) {
      cudaFree(d_denoiseOutput_);
    }

    delete denoiser_;
    delete input_;
    delete camera_;

    if (stream_) {
      cudaStreamDestroy(stream_);
    }
}

void Renderer::uploadScene() {
  int prim_count = static_cast<int>(scene_.primitives.size());
  int mat_count = static_cast<int>(scene_.materials.size());

  std::vector<GpuPrimitive> prims(prim_count);
  for (int i = 0; i < prim_count; ++i) {
    const Primitive& p = scene_.primitives[i];
    GpuPrimitive g{};
    g.type = static_cast<int>(p.type);
    g.materialIndex = p.materialIndex;
    g.center = {p.center.x, p.center.y, p.center.z};
    g.radius = p.radius;
    g.bmin = {p.bmin.x, p.bmin.y, p.bmin.z};
    g.bmax = {p.bmax.x, p.bmax.y, p.bmax.z};
    g.p0 = {p.p0.x, p.p0.y, p.p0.z};
    g.normal = {p.normal.x, p.normal.y, p.normal.z};
    g.v0 = {p.v0.x, p.v0.y, p.v0.z};
    g.v1 = {p.v1.x, p.v1.y, p.v1.z};
    g.v2 = {p.v2.x, p.v2.y, p.v2.z};
    prims[i] = g;
  }

  std::vector<GpuMaterial> mats(mat_count);
  for (int i = 0; i < mat_count; ++i) {
    const Material& m = scene_.materials[i];
    GpuMaterial g{};
    g.albedo = {m.albedo.x, m.albedo.y, m.albedo.z};
    g.type = static_cast<int>(m.type);
    g.ior = m.ior;
    mats[i] = g;
  }

  cudaMalloc(&dPrimitives_, prim_count * sizeof(GpuPrimitive));
  cudaMalloc(&dMaterials_, mat_count * sizeof(GpuMaterial));
  cudaMemcpy(dPrimitives_, prims.data(), prim_count * sizeof(GpuPrimitive), cudaMemcpyHostToDevice);
  cudaMemcpy(dMaterials_, mats.data(), mat_count * sizeof(GpuMaterial), cudaMemcpyHostToDevice);

  dPrimitiveCount_ = prim_count;
  dMaterialCount_ = mat_count;
}

void Renderer::handleDisplayModeKeys() {
  static bool prev1 = false;
  static bool prev2 = false;
  static bool prev3 = false;
  static bool prev4 = false;
  static bool prev_n = false;
  static bool prev_m = false;
  bool k1 = glfwGetKey(window_, GLFW_KEY_1) == GLFW_PRESS;
  bool k2 = glfwGetKey(window_, GLFW_KEY_2) == GLFW_PRESS;
  bool k3 = glfwGetKey(window_, GLFW_KEY_3) == GLFW_PRESS;
  bool k4 = glfwGetKey(window_, GLFW_KEY_4) == GLFW_PRESS;
  bool k_n = glfwGetKey(window_, GLFW_KEY_N) == GLFW_PRESS;
  bool k_m = glfwGetKey(window_, GLFW_KEY_M) == GLFW_PRESS;

  if (k1 && !prev1) {
    ctx_.selectAov(DisplayMode::Color);
    displayMode_ = 0; }
    if (k2 && !prev2) { ctx_.selectAov(DisplayMode::Normals); displayMode_ = 1; }
    if (k3 && !prev3) { ctx_.selectAov(DisplayMode::Albedo);  displayMode_ = 2; }
    if (k4 && !prev4) { ctx_.selectAov(DisplayMode::Depth);   displayMode_ = 3; }

    if (k_n && !prev_n) {
      denoiseEnabled_ = !denoiseEnabled_;
    }

    if (k_m && !prev_m) {
      camera_->reset();
    }

    prev1 = k1; prev2 = k2; prev3 = k3; prev4 = k4;
    prev_n = k_n, prev_m = k_m;
}

Renderer::Renderer(VulkanContext& ctx, GLFWwindow* window)
    : ctx_(ctx), window_(window)
{
  if (cudaStreamCreate(&stream_) != cudaSuccess) {
    throw std::runtime_error("cudaStreamCreate failed");
  }

    std::string scene_path = std::string(SCENES_DIR) + "/cornell_room.json";
    scene_ = SceneParser::load(scene_path);

    camera_ = new Camera(scene_.camera.position, scene_.camera.yaw, scene_.camera.pitch);
    camera_->setBounds(glm::vec3(-10.0F), glm::vec3(10.0F));
    input_ = new Input(window_, *camera_);

    uploadScene();

    VkExtent2D ext = ctx_.cudaExtent();
    int pixel_count = ext.width * ext.height;

    cudaMalloc(&accum_, pixel_count * sizeof(float4));
    resetAccumulation(accum_, ext.width, ext.height, stream_);
    sampleCount_ = 0;

    cudaMalloc(&d_denoiseColor_, pixel_count * sizeof(float4));
    cudaMalloc(&d_denoiseAlbedo_, pixel_count * sizeof(float4));
    cudaMalloc(&d_denoiseNormal_, pixel_count * sizeof(float4));
    cudaMalloc(&d_denoiseOutput_, pixel_count * sizeof(float4));

    cudaFree(nullptr);
    CUcontext cu_ctx = nullptr;
    cuCtxGetCurrent(&cu_ctx);

    denoiser_ = new OptixDenoiserWrapper();
    if (!denoiser_->initialize(cu_ctx, ext.width, ext.height, stream_)) {
      std::fprintf(stderr, "[Renderer] OptiX denoiser init failed, falling back to raw image\n");
      delete denoiser_;
      denoiser_ = nullptr;
    }

    interop_ = new CudaInterop(
        ctx_.device(),
        ctx_.physicalDevice(),
        ctx_.colorAov(),
        ctx_.normalsAov(),
        ctx_.albedoAov(),
        ctx_.depthAov(),
        ctx_.cudaSemaphore(),
        ext.width, ext.height
    );

    ctx_.selectAov(DisplayMode::Color);
    displayMode_ = 0;

    titleTimer_ = glfwGetTime();
}

void Renderer::onSwapchainRecreated() {
    cudaStreamSynchronize(stream_);
    delete interop_;
    interop_ = nullptr;

    if (d_denoiseColor_)  { cudaFree(d_denoiseColor_);  d_denoiseColor_ = nullptr; }
    if (d_denoiseAlbedo_) { cudaFree(d_denoiseAlbedo_); d_denoiseAlbedo_ = nullptr; }
    if (d_denoiseNormal_) { cudaFree(d_denoiseNormal_); d_denoiseNormal_ = nullptr; }
    if (d_denoiseOutput_) { cudaFree(d_denoiseOutput_); d_denoiseOutput_ = nullptr; }
    delete denoiser_;
    denoiser_ = nullptr;

    VkExtent2D ext = ctx_.cudaExtent();
    int pixel_count = ext.width * ext.height;

    interop_ = new CudaInterop(
        ctx_.device(), ctx_.physicalDevice(),
        ctx_.colorAov(), ctx_.normalsAov(), ctx_.albedoAov(), ctx_.depthAov(),
        ctx_.cudaSemaphore(), ext.width, ext.height);

    if (accum_) { cudaFree(accum_); accum_ = nullptr; }
    cudaMalloc(&accum_, pixel_count * sizeof(float4));
    resetAccumulation(accum_, ext.width, ext.height, stream_);
    sampleCount_ = 0;

    cudaMalloc(&d_denoiseColor_, pixel_count * sizeof(float4));
    cudaMalloc(&d_denoiseAlbedo_, pixel_count * sizeof(float4));
    cudaMalloc(&d_denoiseNormal_, pixel_count * sizeof(float4));
    cudaMalloc(&d_denoiseOutput_, pixel_count * sizeof(float4));

    cudaFree(nullptr);
    CUcontext cu_ctx = nullptr;
    cuCtxGetCurrent(&cu_ctx);
    denoiser_ = new OptixDenoiserWrapper();
    if (!denoiser_->initialize(cu_ctx, ext.width, ext.height, stream_)) {
      std::fprintf(stderr, "[Renderer] OptiX denoiser re-init failed\n");
      delete denoiser_;
      denoiser_ = nullptr;
    }

    firstFrame_ = true;
}

void Renderer::drawFrame() {
  if (ctx_.consumeSwapchainRecreated()) {
    onSwapchainRecreated();
  }

    static bool prev_r = false;
    bool r = glfwGetKey(window_, GLFW_KEY_R) == GLFW_PRESS;
    if (r && !prev_r) {
      try {
        std::string scene_path = std::string(SCENES_DIR) + "/cornell_room.json";
        scene_ = SceneParser::load(scene_path);
        if (dPrimitives_) {
          cudaFree(dPrimitives_);
          dPrimitives_ = nullptr;
        }
        if (dMaterials_) {
          cudaFree(dMaterials_);
          dMaterials_ = nullptr;
        }
        uploadScene();

        VkExtent2D ext = ctx_.cudaExtent();
        resetAccumulation(accum_, ext.width, ext.height, stream_);
        sampleCount_ = 0;
      } catch (const std::exception& e) {
        std::fprintf(stderr, "Scene reload failed: %s\n", e.what());
      }
    }
    prev_r = r;

    static double prev_frame_time = glfwGetTime();
    double current_time = glfwGetTime();
    auto dt = static_cast<float>(current_time - prev_frame_time);
    prev_frame_time = current_time;

    if (input_) {
      input_->poll(dt);
    }
    handleDisplayModeKeys();

    int win_w = 0;
    int win_h = 0;
    glfwGetFramebufferSize(window_, &win_w, &win_h);
    VkExtent2D ext = ctx_.cudaExtent();

    if (static_cast<uint32_t>(win_w) != ext.width || static_cast<uint32_t>(win_h) != ext.height) {
      cudaStreamSynchronize(stream_);
      ctx_.forceSwapchainRecreate();
      return;
    }

    if (!firstFrame_) {
        interop_->waitForVulkan(stream_);
    } else {
        firstFrame_ = false;
    }

    glm::vec3 fwd = camera_->forward();
    glm::vec3 rgt = camera_->right();
    glm::vec3 up  = camera_->up();
    float tan_half_fov = std::tan(glm::radians(camera_->fovDeg()) * 0.5F);
    float aspect = static_cast<float>(ext.width) / static_cast<float>(ext.height);

    AovOutputs out = interop_->outputs();

    glm::vec3 bmin = scene_.roomBounds.min;
    glm::vec3 bmax = scene_.roomBounds.max;

    if (camera_->isDirty()) {
        resetAccumulation(accum_, ext.width, ext.height, stream_);
        sampleCount_ = 0;
        camera_->clearDirty();

        // NOLINTBEGIN
        cudaMemsetAsync(out.normals, 0, ext.width * ext.height * 4, stream_);
        cudaMemsetAsync(out.albedo,  0, ext.width * ext.height * 4, stream_);
        cudaMemsetAsync(out.depth,   0, ext.width * ext.height * 4, stream_);
        // NOLINTEND
      }

    PathTracerState state{};
    state.accum = accum_;
    state.sampleCount = sampleCount_;
    state.width = static_cast<int>(ext.width);
    state.height = static_cast<int>(ext.height);

    GpuAreaLight gpu_light{};
gpu_light.position = {scene_.light.position.x, scene_.light.position.y, scene_.light.position.z};
gpu_light.u = {scene_.light.u.x, scene_.light.u.y, scene_.light.u.z};
gpu_light.v = {scene_.light.v.x, scene_.light.v.y, scene_.light.v.z};
gpu_light.emission = {scene_.light.emission.x, scene_.light.emission.y, scene_.light.emission.z};
launchPathTrace(out, state, static_cast<int>(ctx_.colorAov().rowPitch),
static_cast<int>(ctx_.normalsAov().rowPitch), static_cast<int>(ctx_.albedoAov().rowPitch),
static_cast<int>(ctx_.depthAov().rowPitch),
make_float3(camera_->position().x, camera_->position().y, camera_->position().z),
make_float3(fwd.x, fwd.y, fwd.z), make_float3(rgt.x, rgt.y, rgt.z), make_float3(up.x, up.y, up.z),
tan_half_fov, aspect, dPrimitives_, dMaterials_, dPrimitiveCount_, dMaterialCount_, gpu_light,
make_float3(bmin.x, bmin.y, bmin.z), make_float3(bmax.x, bmax.y, bmax.z),
static_cast<unsigned int>(sampleCount_ * 1973 + 42), stream_);
sampleCount_++;
if (denoiser_ && denoiser_->isInitialized() && displayMode_ == 0 && denoiseEnabled_) {
int w = static_cast<int>(ext.width);
int h = static_cast<int>(ext.height);
launchExtractAccum(accum_, d_denoiseColor_, w, h, stream_);
launchConvertToFloat4(out.albedo, d_denoiseAlbedo_, w, h, static_cast<int>(ctx_.albedoAov().rowPitch), stream_);
launchConvertNormalsToFloat4(out.normals, d_denoiseNormal_, w, h, static_cast<int>(ctx_.normalsAov().rowPitch),
stream_);
denoiser_->denoise(reinterpret_cast<float*>(d_denoiseColor_), reinterpret_cast<float*>(d_denoiseAlbedo_),
reinterpret_cast<float*>(d_denoiseNormal_), nullptr,
reinterpret_cast<float*>(d_denoiseOutput_), w, h, stream_);
launchConvertToUchar4(d_denoiseOutput_, out.color, w, h, static_cast<int>(ctx_.colorAov().rowPitch), stream_);
}
interop_->signalVulkan(stream_);
cudaStreamSynchronize(stream_);
ctx_.drawFrame();
updateTitle();
}
void Renderer::updateTitle() {
titleFrames_++;
double now = glfwGetTime();
if (now - titleTimer_ >= 0.5) {
double fps = titleFrames_ / (now - titleTimer_);
const char* mode_name = "Color";
if (displayMode_ == 1) {
mode_name = "Normals";
} else if (displayMode_ == 2) {
mode_name = "Albedo";
} else if (displayMode_ == 3) {
mode_name = "Depth";
}
const char* denoise_str = (denoiser_ && denoiseEnabled_) ? "ON" : "OFF";
char title[256];
snprintf(title, sizeof(title), "CornellRoom — %.1f FPS | %s | samples=%d | x=%.2f y=%.2f z=%.2f | OptiX: %s",
fps, mode_name, sampleCount_, camera_->position().x, camera_->position().y, camera_->position().z,
denoise_str);
glfwSetWindowTitle(window_, title);
titleFrames_ = 0;
titleTimer_ = now;
}
}