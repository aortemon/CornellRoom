/**
 * @file OptixDenoiser.cpp
 * @brief Implementation of the NVIDIA OptiX HDR AI Denoiser wrapper with albedo and normal guide layers.
 */
#include "render/OptixDenoiser.hpp"
#include <cstdio>
#include <cstring>

#include <optix_function_table_definition.h>

OptixDenoiserWrapper::OptixDenoiserWrapper() = default;

OptixDenoiserWrapper::~OptixDenoiserWrapper() {
    cleanup();
}

bool OptixDenoiserWrapper::initialize(CUcontext cuda_context, int width, int height, cudaStream_t stream) {
  if (m_initialized) {
    return true;
  }

  OptixResult res = optixInit();
  if (res != OPTIX_SUCCESS) {
    std::fprintf(stderr, "[OptiX] optixInit failed: %d\n", res);
    return false;
  }

  m_width = width;
  m_height = height;

  OptixDeviceContextOptions ctx_options = {};
  ctx_options.logCallbackLevel = 0;

  res = optixDeviceContextCreate(cuda_context, &ctx_options, &m_context);
  if (res != OPTIX_SUCCESS) {
    std::fprintf(stderr, "[OptiX] optixDeviceContextCreate failed: %d\n", res);
    return false;
  }

  OptixDenoiserOptions denoiser_options = {};
  denoiser_options.guideAlbedo = 1;
  denoiser_options.guideNormal = 1;

  res = optixDenoiserCreate(m_context, OPTIX_DENOISER_MODEL_KIND_HDR, &denoiser_options, &m_denoiser);
  if (res != OPTIX_SUCCESS) {
    std::fprintf(stderr, "[OptiX] optixDenoiserCreate failed: %d\n", res);
    return false;
  }

  OptixDenoiserSizes sizes = {};
  res = optixDenoiserComputeMemoryResources(m_denoiser, width, height, &sizes);
  if (res != OPTIX_SUCCESS) {
    std::fprintf(stderr, "[OptiX] optixDenoiserComputeMemoryResources failed: %d\n", res);
    return false;
  }

  cudaMalloc(reinterpret_cast<void**>(&m_denoiserState), sizes.stateSizeInBytes);
  m_denoiserStateSize = sizes.stateSizeInBytes;

  cudaMalloc(reinterpret_cast<void**>(&m_scratch), sizes.withoutOverlapScratchSizeInBytes
                                                       ? sizes.withoutOverlapScratchSizeInBytes
                                                       : sizes.withOverlapScratchSizeInBytes);
  m_scratchSize = sizes.withoutOverlapScratchSizeInBytes;

  cudaMalloc(reinterpret_cast<void**>(&m_intensity), sizeof(float));

  res = optixDenoiserSetup(m_denoiser, stream, width, height, m_denoiserState, m_denoiserStateSize, m_scratch,
                           m_scratchSize);
  if (res != OPTIX_SUCCESS) {
    std::fprintf(stderr, "[OptiX] optixDenoiserSetup failed: %d\n", res);
    return false;
  }

  m_initialized = true;
  std::fprintf(stderr, "[OptiX] Denoiser initialized (%dx%d)\n", width, height);
  return true;
}

void OptixDenoiserWrapper::denoise(float* input_color, float* input_albedo, float* input_normal, float* input_depth,
                                   float* output_color, int width, int height, cudaStream_t stream) {
  (void)input_depth;
  if (!m_initialized) {
    return;
  }
  if (width != m_width || height != m_height) {
    return;
  }

  OptixImage2D in_color = {};
  in_color.data = (CUdeviceptr)input_color;
  in_color.width = width;
  in_color.height = height;
  in_color.rowStrideInBytes = width * sizeof(float) * 4;
  in_color.pixelStrideInBytes = sizeof(float) * 4;
  in_color.format = OPTIX_PIXEL_FORMAT_FLOAT4;

  OptixImage2D in_albedo = in_color;
  in_albedo.data = (CUdeviceptr)input_albedo;
  in_albedo.format = OPTIX_PIXEL_FORMAT_FLOAT4;

  OptixImage2D in_normal = in_color;
  in_normal.data = (CUdeviceptr)input_normal;
  in_normal.format = OPTIX_PIXEL_FORMAT_FLOAT4;

  OptixImage2D out_color = in_color;
  out_color.data = (CUdeviceptr)output_color;

  OptixDenoiserGuideLayer guide_layer = {};
  guide_layer.albedo = in_albedo;
  guide_layer.normal = in_normal;

  OptixDenoiserLayer layer = {};
  layer.input = in_color;
  layer.output = out_color;

  optixDenoiserComputeIntensity(m_denoiser, stream, &in_color, m_intensity, m_scratch, m_scratchSize);

  OptixDenoiserParams params = {};
  params.hdrIntensity = m_intensity;

  OptixResult res = optixDenoiserInvoke(m_denoiser, stream, &params, m_denoiserState, m_denoiserStateSize, &guide_layer,
                                        &layer, 1, 0, 0, m_scratch, m_scratchSize);
  if (res != OPTIX_SUCCESS) {
    std::fprintf(stderr, "[OptiX] optixDenoiserInvoke failed: %d\n", res);
  }
}

void OptixDenoiserWrapper::cleanup() {
  if (m_denoiserState) {
    cudaFree((void*)m_denoiserState);
  }
  if (m_scratch) {
    cudaFree((void*)m_scratch);
  }
  if (m_intensity) {
    cudaFree((void*)m_intensity);
  }
  if (m_denoiser) {
    optixDenoiserDestroy(m_denoiser);
  }
  if (m_context) {
    optixDeviceContextDestroy(m_context);
  }
    m_initialized = false;
}
