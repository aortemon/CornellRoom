/**
 * @file VulkanContext.cpp
 * @brief Vulkan device setup, swapchain management, external-memory AOV creation, and fullscreen quad presentation.
 */
#include "render/VulkanContext.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

VulkanContext::VulkanContext(GLFWwindow* window) : window_(window) {
  createInstance();
  createSurface();
  pickPhysicalDevice();
  createLogicalDevice();
  createSwapchain();
  createImageViews();
  createRenderPass();
  createFramebuffers();
  createCommandPool();
  createCommandBuffers();
  createSyncObjects();
  createAllAovs();
  createQuadPipeline();
  selectAov(DisplayMode::Color);
}

VulkanContext::~VulkanContext() {
  waitIdle();
  cleanup();
}

void VulkanContext::waitIdle() const {
  if (device_ != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(device_);
  }
}

void VulkanContext::createInstance() {
  VkApplicationInfo app_info{};
  app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app_info.pApplicationName = "CornellRoom";
  app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
  app_info.pEngineName = "CustomRT";
  app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
  app_info.apiVersion = VK_API_VERSION_1_2;

  uint32_t glfw_ext_count = 0;
  const char** glfw_exts = glfwGetRequiredInstanceExtensions(&glfw_ext_count);

  VkInstanceCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ci.pApplicationInfo = &app_info;
  ci.enabledExtensionCount = glfw_ext_count;
  ci.ppEnabledExtensionNames = glfw_exts;

  if (vkCreateInstance(&ci, nullptr, &instance_) != VK_SUCCESS) {
    throw std::runtime_error("failed to create Vulkan instance");
  }
}

void VulkanContext::createSurface() {
  if (glfwCreateWindowSurface(instance_, window_, nullptr, &surface_) != VK_SUCCESS) {
    throw std::runtime_error("failed to create window surface");
  }
}

uint32_t VulkanContext::findQueueFamily(VkPhysicalDevice dev, VkSurfaceKHR surf, VkQueueFlags required,
                                        bool need_present) {
  uint32_t count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, nullptr);
  std::vector<VkQueueFamilyProperties> props(count);
  vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, props.data());

  for (uint32_t i = 0; i < count; ++i) {
    if ((props[i].queueFlags & required) != required) {
      continue;
    }
    if (need_present) {
      VkBool32 present_support = VK_FALSE;
      vkGetPhysicalDeviceSurfaceSupportKHR(dev, i, surf, &present_support);
      if (!present_support) {
        continue;
      }
    }
    return i;
  }
  return UINT32_MAX;
}

void VulkanContext::pickPhysicalDevice() {
  uint32_t count = 0;
  vkEnumeratePhysicalDevices(instance_, &count, nullptr);
  if (count == 0) {
    throw std::runtime_error("no Vulkan physical devices");
  }

  std::vector<VkPhysicalDevice> devices(count);
  vkEnumeratePhysicalDevices(instance_, &count, devices.data());

  /// Checks whether a candidate physical device supports required queues, swapchain, and POSIX FD external
  /// memory/semaphore extensions.
  auto is_suitable = [&](VkPhysicalDevice dev) -> bool {
    uint32_t gfx = findQueueFamily(dev, surface_, VK_QUEUE_GRAPHICS_BIT, false);
    uint32_t pres = findQueueFamily(dev, surface_, 0, true);
    if (gfx == UINT32_MAX || pres == UINT32_MAX) {
      return false;
    }

    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(dev, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(dev, nullptr, &ext_count, exts.data());

    /// Helper checking if a specific Vulkan device extension name is available.
    auto has_ext = [&](const char* name) {
      for (auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) {
          return true;
        }
      }
      return false;
    };

    if (!has_ext(VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
      return false;
    }
    if (!has_ext(VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME)) {
      return false;
    }
    if (!has_ext(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME)) {
      return false;
    }
    if (!has_ext(VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME)) {
      return false;
    }
    if (!has_ext(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME)) {
      return false;
    }
    return true;
  };

  /// Commits the chosen physical device and caches its graphics and presentation queue family indices.
  auto commit = [&](VkPhysicalDevice dev) {
    physicalDevice_ = dev;
    graphicsQueueFamily_ = findQueueFamily(dev, surface_, VK_QUEUE_GRAPHICS_BIT, false);
    presentQueueFamily_ = findQueueFamily(dev, surface_, 0, true);
  };

  for (auto* dev : devices) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(dev, &props);
    if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
      continue;
    }
    if (!is_suitable(dev)) {
      continue;
    }
    commit(dev);
    std::printf("[Vulkan] picked discrete GPU: %s\n", props.deviceName);
    return;
  }

  for (auto* dev : devices) {
    if (!is_suitable(dev)) {
      continue;
    }
    commit(dev);
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(dev, &props);
    std::printf("[Vulkan] picked fallback GPU: %s\n", props.deviceName);
    return;
  }

  throw std::runtime_error("no suitable physical device");
}

void VulkanContext::createLogicalDevice() {
  std::vector<uint32_t> unique_families = {graphicsQueueFamily_};
  if (presentQueueFamily_ != graphicsQueueFamily_) {
    unique_families.push_back(presentQueueFamily_);
  }

  std::vector<VkDeviceQueueCreateInfo> queue_c_is;
  float priority = 1.0F;
  for (uint32_t fam : unique_families) {
    VkDeviceQueueCreateInfo q{};
    q.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    q.queueFamilyIndex = fam;
    q.queueCount = 1;
    q.pQueuePriorities = &priority;
    queue_c_is.push_back(q);
  }

  VkPhysicalDeviceFeatures features{};

  const char* device_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
                               VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME,
                               VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME};

  VkDeviceCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  ci.queueCreateInfoCount = static_cast<uint32_t>(queue_c_is.size());
  ci.pQueueCreateInfos = queue_c_is.data();
  ci.pEnabledFeatures = &features;
  ci.enabledExtensionCount = 5;
  ci.ppEnabledExtensionNames = device_exts;

  if (vkCreateDevice(physicalDevice_, &ci, nullptr, &device_) != VK_SUCCESS) {
    throw std::runtime_error("failed to create logical device");
  }

  vkGetDeviceQueue(device_, graphicsQueueFamily_, 0, &graphicsQueue_);
  vkGetDeviceQueue(device_, presentQueueFamily_, 0, &presentQueue_);
}

VkSurfaceFormatKHR VulkanContext::chooseSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& formats) {
  for (const auto& f : formats) {
    if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
      return f;
    }
  }
  return formats[0];
}

VkPresentModeKHR VulkanContext::choosePresentMode(const std::vector<VkPresentModeKHR>& modes) {
  for (auto m : modes) {
    if (m == VK_PRESENT_MODE_MAILBOX_KHR) {
      return m;
    }
  }
  return VK_PRESENT_MODE_FIFO_KHR;
}

VkExtent2D VulkanContext::chooseExtent(const VkSurfaceCapabilitiesKHR& caps, GLFWwindow* win) {
  if (caps.currentExtent.width != UINT32_MAX) {
    return caps.currentExtent;
  }
  int w = 0;
  int h = 0;
  glfwGetFramebufferSize(win, &w, &h);
  VkExtent2D e{};
  e.width = std::clamp<uint32_t>(static_cast<uint32_t>(w), caps.minImageExtent.width, caps.maxImageExtent.width);
  e.height = std::clamp<uint32_t>(static_cast<uint32_t>(h), caps.minImageExtent.height, caps.maxImageExtent.height);
  return e;
}

void VulkanContext::createSwapchain() {
  VkSurfaceCapabilitiesKHR caps{};
  vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice_, surface_, &caps);

  uint32_t fmt_count = 0;
  vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice_, surface_, &fmt_count, nullptr);
  std::vector<VkSurfaceFormatKHR> formats(fmt_count);
  vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice_, surface_, &fmt_count, formats.data());

  uint32_t pm_count = 0;
  vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice_, surface_, &pm_count, nullptr);
  std::vector<VkPresentModeKHR> present_modes(pm_count);
  vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice_, surface_, &pm_count, present_modes.data());

  VkSurfaceFormatKHR fmt = chooseSurfaceFormat(formats);
  VkPresentModeKHR pm = choosePresentMode(present_modes);
  VkExtent2D ext = chooseExtent(caps, window_);

  uint32_t image_count = caps.minImageCount + 1;
  if (caps.maxImageCount > 0 && image_count > caps.maxImageCount) {
    image_count = caps.maxImageCount;
  }

  VkSwapchainCreateInfoKHR ci{};
  ci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
  ci.surface = surface_;
  ci.minImageCount = image_count;
  ci.imageFormat = fmt.format;
  ci.imageColorSpace = fmt.colorSpace;
  ci.imageExtent = ext;
  ci.imageArrayLayers = 1;
  ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

  uint32_t indices[] = {graphicsQueueFamily_, presentQueueFamily_};
  if (graphicsQueueFamily_ != presentQueueFamily_) {
    ci.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
    ci.queueFamilyIndexCount = 2;
    ci.pQueueFamilyIndices = indices;
  } else {
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
  }

  ci.preTransform = caps.currentTransform;
  ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
  ci.presentMode = pm;
  ci.clipped = VK_TRUE;
  ci.oldSwapchain = VK_NULL_HANDLE;

  if (vkCreateSwapchainKHR(device_, &ci, nullptr, &swapchain_) != VK_SUCCESS) {
    throw std::runtime_error("failed to create swapchain");
  }

  swapchainFormat_ = fmt.format;
  swapchainExtent_ = ext;

  vkGetSwapchainImagesKHR(device_, swapchain_, &image_count, nullptr);
  swapchainImages_.resize(image_count);
  vkGetSwapchainImagesKHR(device_, swapchain_, &image_count, swapchainImages_.data());
}

void VulkanContext::createImageViews() {
  swapchainImageViews_.resize(swapchainImages_.size());
  for (size_t i = 0; i < swapchainImages_.size(); ++i) {
    VkImageViewCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ci.image = swapchainImages_[i];
    ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ci.format = swapchainFormat_;
    ci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ci.subresourceRange.levelCount = 1;
    ci.subresourceRange.layerCount = 1;
    if (vkCreateImageView(device_, &ci, nullptr, &swapchainImageViews_[i]) != VK_SUCCESS) {
      throw std::runtime_error("failed to create image view");
    }
  }
}

void VulkanContext::createRenderPass() {
  VkAttachmentDescription color{};
  color.format = swapchainFormat_;
  color.samples = VK_SAMPLE_COUNT_1_BIT;
  color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  color.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

  VkAttachmentReference color_ref{};
  color_ref.attachment = 0;
  color_ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

  VkSubpassDescription subpass{};
  subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  subpass.colorAttachmentCount = 1;
  subpass.pColorAttachments = &color_ref;

  VkSubpassDependency dep{};
  dep.srcSubpass = VK_SUBPASS_EXTERNAL;
  dep.dstSubpass = 0;
  dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  dep.srcAccessMask = 0;
  dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

  VkRenderPassCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  ci.attachmentCount = 1;
  ci.pAttachments = &color;
  ci.subpassCount = 1;
  ci.pSubpasses = &subpass;
  ci.dependencyCount = 1;
  ci.pDependencies = &dep;

  if (vkCreateRenderPass(device_, &ci, nullptr, &renderPass_) != VK_SUCCESS) {
    throw std::runtime_error("failed to create render pass");
  }
}

void VulkanContext::createFramebuffers() {
  framebuffers_.resize(swapchainImageViews_.size());
  for (size_t i = 0; i < swapchainImageViews_.size(); ++i) {
    VkFramebufferCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    ci.renderPass = renderPass_;
    ci.attachmentCount = 1;
    ci.pAttachments = &swapchainImageViews_[i];
    ci.width = swapchainExtent_.width;
    ci.height = swapchainExtent_.height;
    ci.layers = 1;
    if (vkCreateFramebuffer(device_, &ci, nullptr, &framebuffers_[i]) != VK_SUCCESS) {
      throw std::runtime_error("failed to create framebuffer");
    }
  }
}

void VulkanContext::createCommandPool() {
  VkCommandPoolCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  ci.queueFamilyIndex = graphicsQueueFamily_;
  if (vkCreateCommandPool(device_, &ci, nullptr, &commandPool_) != VK_SUCCESS) {
    throw std::runtime_error("failed to create command pool");
  }
}

void VulkanContext::createCommandBuffers() {
  commandBuffers_.resize(kMaxFramesInFlight);
  VkCommandBufferAllocateInfo ai{};
  ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  ai.commandPool = commandPool_;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = static_cast<uint32_t>(commandBuffers_.size());
  if (vkAllocateCommandBuffers(device_, &ai, commandBuffers_.data()) != VK_SUCCESS) {
    throw std::runtime_error("failed to allocate command buffers");
  }
}

void VulkanContext::createSyncObjects() {
  VkSemaphoreCreateInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

  VkFenceCreateInfo fi{};
  fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;

  imageAvailableSemaphores_.resize(kMaxFramesInFlight);
  renderFinishedSemaphores_.resize(kMaxFramesInFlight);
  inFlightFences_.resize(kMaxFramesInFlight);

  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (vkCreateSemaphore(device_, &si, nullptr, &imageAvailableSemaphores_[i]) != VK_SUCCESS ||
        vkCreateSemaphore(device_, &si, nullptr, &renderFinishedSemaphores_[i]) != VK_SUCCESS ||
        vkCreateFence(device_, &fi, nullptr, &inFlightFences_[i]) != VK_SUCCESS) {
      throw std::runtime_error("failed to create sync objects");
    }
  }

  VkExportSemaphoreCreateInfo export_sem{};
  export_sem.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
  export_sem.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

  VkSemaphoreCreateInfo sem_ci{};
  sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  sem_ci.pNext = &export_sem;
  if (vkCreateSemaphore(device_, &sem_ci, nullptr, &cudaSemaphore_) != VK_SUCCESS) {
    throw std::runtime_error("create cuda semaphore failed");
  }
}

void VulkanContext::createAovImage(AovImage& aov, VkFormat format, uint32_t bytes_per_pixel) {
  VkExternalMemoryImageCreateInfo ext_info{};
  ext_info.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
  ext_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

  VkImageCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  ci.pNext = &ext_info;
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = format;
  ci.extent = {swapchainExtent_.width, swapchainExtent_.height, 1};
  ci.mipLevels = 1;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_LINEAR;
  ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

  if (vkCreateImage(device_, &ci, nullptr, &aov.image) != VK_SUCCESS) {
    throw std::runtime_error("createAovImage failed");
  }

  VkMemoryRequirements req{};
  vkGetImageMemoryRequirements(device_, aov.image, &req);

  VkPhysicalDeviceMemoryProperties mem_props{};
  vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &mem_props);

  uint32_t mem_type_index = UINT32_MAX;
  for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
    if ((req.memoryTypeBits & (1U < i)) &&
        (mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {  // NOLINT
      mem_type_index = i;
      break;
    }
  }
  if (mem_type_index == UINT32_MAX) {
    throw std::runtime_error("no suitable memory type for aov");
  }

  VkExportMemoryAllocateInfo export_alloc{};
  export_alloc.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
  export_alloc.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

  VkMemoryAllocateInfo ai{};
  ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  ai.pNext = &export_alloc;
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = mem_type_index;

  if (vkAllocateMemory(device_, &ai, nullptr, &aov.memory) != VK_SUCCESS) {
    throw std::runtime_error("alloc aov memory failed");
  }
  vkBindImageMemory(device_, aov.image, aov.memory, 0);

  aov.allocSize = req.size;

  VkImageSubresource sub_res{};
  sub_res.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  VkSubresourceLayout layout{};
  vkGetImageSubresourceLayout(device_, aov.image, &sub_res, &layout);
  aov.rowPitch = static_cast<uint32_t>(layout.rowPitch);
  VkImageViewCreateInfo vi{};
  vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  vi.image = aov.image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = format;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vkCreateImageView(device_, &vi, nullptr, &aov.view) != VK_SUCCESS) {
    throw std::runtime_error("create aov image view failed");
  }
  VkSamplerCreateInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  si.magFilter = VK_FILTER_NEAREST;
  si.minFilter = VK_FILTER_NEAREST;
  si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  if (vkCreateSampler(device_, &si, nullptr, &aov.sampler) != VK_SUCCESS) {
    throw std::runtime_error("create aov sampler failed");
  }
  (void)bytes_per_pixel;
  VkCommandBufferAllocateInfo cbai{};
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = commandPool_;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  VkCommandBuffer init_cmd = nullptr;
  vkAllocateCommandBuffers(device_, &cbai, &init_cmd);
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  vkBeginCommandBuffer(init_cmd, &bi);
  VkImageMemoryBarrier to_general{};
  to_general.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  to_general.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  to_general.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  to_general.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_general.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_general.image = aov.image;
  to_general.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  to_general.srcAccessMask = 0;
  to_general.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(init_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                       0, nullptr, 1, &to_general);
  vkEndCommandBuffer(init_cmd);
  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &init_cmd;
  vkQueueSubmit(graphicsQueue_, 1, &submit, VK_NULL_HANDLE);
  vkQueueWaitIdle(graphicsQueue_);
  vkFreeCommandBuffers(device_, commandPool_, 1, &init_cmd);
}
void VulkanContext::createAllAovs() {
  createAovImage(colorAov_, VK_FORMAT_B8G8R8A8_UNORM, 4);
  createAovImage(normalsAov_, VK_FORMAT_B8G8R8A8_UNORM, 4);
  createAovImage(albedoAov_, VK_FORMAT_B8G8R8A8_UNORM, 4);
  createAovImage(depthAov_, VK_FORMAT_R32_SFLOAT, 4);
}
void VulkanContext::createQuadPipeline() {
  /// Reads a compiled SPIR-V binary file from disk into a byte vector.
  auto read_file = [](const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
      throw std::runtime_error("failed to open shader: " + path);
    }
    size_t size = (size_t)f.tellg();
    f.seekg(0);
    std::vector<char> buf(size);
    f.read(buf.data(), size);
    return buf;
  };
  std::vector<char> vert_code = read_file("shaders/fullscreen.vert.spv");
  std::vector<char> frag_code = read_file("shaders/fullscreen.frag.spv");
  VkShaderModuleCreateInfo smci{};
  smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smci.codeSize = vert_code.size();
  smci.pCode = reinterpret_cast<const uint32_t*>(vert_code.data());
  VkShaderModule vert_module = nullptr;
  if (vkCreateShaderModule(device_, &smci, nullptr, &vert_module) != VK_SUCCESS) {
    throw std::runtime_error("create vert shader module failed");
  }
  smci.codeSize = frag_code.size();
  smci.pCode = reinterpret_cast<const uint32_t*>(frag_code.data());
  VkShaderModule frag_module = nullptr;
  if (vkCreateShaderModule(device_, &smci, nullptr, &frag_module) != VK_SUCCESS) {
    throw std::runtime_error("create frag shader module failed");
  }
  VkPipelineShaderStageCreateInfo stages[2]{};
  stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = vert_module;
  stages[0].pName = "main";
  stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = frag_module;
  stages[1].pName = "main";
  VkPipelineVertexInputStateCreateInfo visci{};
  visci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
  VkPipelineInputAssemblyStateCreateInfo iasci{};
  iasci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
  iasci.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo vsci{};
  vsci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  vsci.viewportCount = 1;
  vsci.pViewports = nullptr;
  vsci.scissorCount = 1;
  vsci.pScissors = nullptr;
  VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dsci{};
  dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  dsci.dynamicStateCount = 2;
  dsci.pDynamicStates = dynamic_states;
  VkPipelineRasterizationStateCreateInfo rsci{};
  rsci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
  rsci.polygonMode = VK_POLYGON_MODE_FILL;
  rsci.cullMode = VK_CULL_MODE_NONE;
  rsci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  rsci.lineWidth = 1.0F;
  VkPipelineMultisampleStateCreateInfo msci{};
  msci.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
  msci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineColorBlendAttachmentState cba{};
  cba.colorWriteMask =
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  cba.blendEnable = VK_FALSE;
  VkPipelineColorBlendStateCreateInfo cbci{};
  cbci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  cbci.attachmentCount = 1;
  cbci.pAttachments = &cba;
  VkDescriptorSetLayoutBinding dslb{};
  dslb.binding = 0;
  dslb.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  dslb.descriptorCount = 1;
  dslb.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  VkDescriptorSetLayoutCreateInfo dslci{};
  dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dslci.bindingCount = 1;
  dslci.pBindings = &dslb;
  if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &quadDescLayout_) != VK_SUCCESS) {
    throw std::runtime_error("create descriptor set layout failed");
  }
  VkPipelineLayoutCreateInfo plci{};
  plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &quadDescLayout_;
  if (vkCreatePipelineLayout(device_, &plci, nullptr, &quadPipelineLayout_) != VK_SUCCESS) {
    throw std::runtime_error("create pipeline layout failed");
  }
  VkGraphicsPipelineCreateInfo gpci{};
  gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
  gpci.stageCount = 2;
  gpci.pStages = stages;
  gpci.pVertexInputState = &visci;
  gpci.pInputAssemblyState = &iasci;
  gpci.pViewportState = &vsci;
  gpci.pRasterizationState = &rsci;
  gpci.pMultisampleState = &msci;
  gpci.pColorBlendState = &cbci;
  gpci.pDynamicState = &dsci;
  gpci.layout = quadPipelineLayout_;
  gpci.renderPass = renderPass_;
  gpci.subpass = 0;
  if (vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gpci, nullptr, &quadPipeline_) != VK_SUCCESS) {
    throw std::runtime_error("create graphics pipeline failed");
  }
  vkDestroyShaderModule(device_, vert_module, nullptr);
  vkDestroyShaderModule(device_, frag_module, nullptr);
  VkDescriptorPoolSize pool_size{};
  pool_size.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  pool_size.descriptorCount = 1;
  VkDescriptorPoolCreateInfo dpci{};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = 1;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &pool_size;
  if (vkCreateDescriptorPool(device_, &dpci, nullptr, &quadDescPool_) != VK_SUCCESS) {
    throw std::runtime_error("create descriptor pool failed");
  }
  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = quadDescPool_;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &quadDescLayout_;
  if (vkAllocateDescriptorSets(device_, &dsai, &quadDescSet_) != VK_SUCCESS) {
    throw std::runtime_error("allocate descriptor set failed");
  }
}
void VulkanContext::updateQuadDescriptorSet(VkImageView view, VkSampler sampler) {
  VkDescriptorImageInfo dii{};
  dii.sampler = sampler;
  dii.imageView = view;
  dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  VkWriteDescriptorSet wds{};
  wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  wds.dstSet = quadDescSet_;
  wds.dstBinding = 0;
  wds.descriptorCount = 1;
  wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  wds.pImageInfo = &dii;
  vkUpdateDescriptorSets(device_, 1, &wds, 0, nullptr);
}
void VulkanContext::selectAov(DisplayMode mode) {
  currentDisplay_ = mode;
  switch (mode) {
    case DisplayMode::Color:
      updateQuadDescriptorSet(colorAov_.view, colorAov_.sampler);
      break;
    case DisplayMode::Normals:
      updateQuadDescriptorSet(normalsAov_.view, normalsAov_.sampler);
      break;
    case DisplayMode::Albedo:
      updateQuadDescriptorSet(albedoAov_.view, albedoAov_.sampler);
      break;
    case DisplayMode::Depth:
      updateQuadDescriptorSet(depthAov_.view, depthAov_.sampler);
      break;
  }
}
void VulkanContext::drawFrame() {
  vkWaitForFences(device_, 1, &inFlightFences_[currentFrame_], VK_TRUE, UINT64_MAX);
  uint32_t image_index = 0;
  VkResult acquire = vkAcquireNextImageKHR(device_, swapchain_, 1000000000ULL, imageAvailableSemaphores_[currentFrame_],
                                           VK_NULL_HANDLE, &image_index);
  if (acquire == VK_ERROR_OUT_OF_DATE_KHR || acquire == VK_SUBOPTIMAL_KHR || acquire == VK_TIMEOUT) {
    recreateSwapchain();
    return;
  }
  if (acquire != VK_SUCCESS) {
    throw std::runtime_error("failed to acquire swapchain image");
  }
  vkResetFences(device_, 1, &inFlightFences_[currentFrame_]);
  VkCommandBuffer cmd = commandBuffers_[currentFrame_];
  vkResetCommandBuffer(cmd, 0);
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  vkBeginCommandBuffer(cmd, &bi);
  AovImage* active_aov = nullptr;
  switch (currentDisplay_) {
    case DisplayMode::Color:
      active_aov = &colorAov_;
      break;
    case DisplayMode::Normals:
      active_aov = &normalsAov_;
      break;
    case DisplayMode::Albedo:
      active_aov = &albedoAov_;
      break;
    case DisplayMode::Depth:
      active_aov = &depthAov_;
      break;
  }
  VkImageMemoryBarrier to_read{};
  to_read.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  to_read.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
  to_read.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  to_read.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_read.image = active_aov->image;
  to_read.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  to_read.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  to_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
                       nullptr, 1, &to_read);
  VkClearValue clear{};
  clear.color = {{0.1F, 0.2F, 0.3F, 1.0F}};
  VkRenderPassBeginInfo rp{};
  rp.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  rp.renderPass = renderPass_;
  rp.framebuffer = framebuffers_[image_index];
  rp.renderArea.offset = {0, 0};
  rp.renderArea.extent = swapchainExtent_;
  rp.clearValueCount = 1;
  rp.pClearValues = &clear;
  vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, quadPipeline_);
  VkViewport viewport{};
  viewport.x = 0.0F;
  viewport.y = 0.0F;
  viewport.width = static_cast<float>(swapchainExtent_.width);
  viewport.height = static_cast<float>(swapchainExtent_.height);
  viewport.minDepth = 0.0F;
  viewport.maxDepth = 1.0F;
  vkCmdSetViewport(cmd, 0, 1, &viewport);
  VkRect2D scissor{};
  scissor.offset = {0, 0};
  scissor.extent = swapchainExtent_;
  vkCmdSetScissor(cmd, 0, 1, &scissor);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, quadPipelineLayout_, 0, 1, &quadDescSet_, 0, nullptr);
  vkCmdDraw(cmd, 3, 1, 0, 0);
  vkCmdEndRenderPass(cmd);
  VkImageMemoryBarrier to_general{};
  to_general.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  to_general.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  to_general.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  to_general.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_general.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_general.image = active_aov->image;
  to_general.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  to_general.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
  to_general.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                       nullptr, 1, &to_general);
  vkEndCommandBuffer(cmd);
  VkSemaphore wait_sems[] = {imageAvailableSemaphores_[currentFrame_], cudaSemaphore_};
  VkPipelineStageFlags wait_stages[] = {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT};
  VkSemaphore signal_sems[] = {renderFinishedSemaphores_[currentFrame_], cudaSemaphore_};
  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.waitSemaphoreCount = 2;
  submit.pWaitSemaphores = wait_sems;
  submit.pWaitDstStageMask = wait_stages;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  submit.signalSemaphoreCount = 2;
  submit.pSignalSemaphores = signal_sems;
  if (vkQueueSubmit(graphicsQueue_, 1, &submit, inFlightFences_[currentFrame_]) != VK_SUCCESS) {
    throw std::runtime_error("failed to submit draw command buffer");
  }
  VkPresentInfoKHR present{};
  present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
  present.waitSemaphoreCount = 1;
  present.pWaitSemaphores = &signal_sems[0];
  present.swapchainCount = 1;
  present.pSwapchains = &swapchain_;
  present.pImageIndices = &image_index;
  VkResult pres = vkQueuePresentKHR(presentQueue_, &present);
  if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR) {
    recreateSwapchain();
  }
  currentFrame_ = (currentFrame_ + 1) % kMaxFramesInFlight;
}
void VulkanContext::recreateSwapchain() {
  int w = 0;
  int h = 0;
  glfwGetFramebufferSize(window_, &w, &h);
  while (w == 0 || h == 0) {
    glfwWaitEvents();
    glfwGetFramebufferSize(window_, &w, &h);
  }
  vkDeviceWaitIdle(device_);
  /// Destroys all Vulkan handles and frees device memory associated with a single AOV image.
  auto destroy_aov = [&](AovImage& aov) {
    if (aov.sampler) {
      vkDestroySampler(device_, aov.sampler, nullptr);
      aov.sampler = VK_NULL_HANDLE;
    }
    if (aov.view) {
      vkDestroyImageView(device_, aov.view, nullptr);
      aov.view = VK_NULL_HANDLE;
    }
    if (aov.image) {
      vkDestroyImage(device_, aov.image, nullptr);
      aov.image = VK_NULL_HANDLE;
    }
    if (aov.memory) {
      vkFreeMemory(device_, aov.memory, nullptr);
      aov.memory = VK_NULL_HANDLE;
    }
  };
  destroy_aov(colorAov_);
  destroy_aov(normalsAov_);
  destroy_aov(albedoAov_);
  destroy_aov(depthAov_);
  cleanupSwapchain();
  createSwapchain();
  createImageViews();
  createFramebuffers();
  createAllAovs();
  selectAov(currentDisplay_);
  swapchainRecreated_ = true;
}
void VulkanContext::cleanupSwapchain() {
  for (auto* fb : framebuffers_) {
    vkDestroyFramebuffer(device_, fb, nullptr);
  }
  framebuffers_.clear();
  for (auto* iv : swapchainImageViews_) {
    vkDestroyImageView(device_, iv, nullptr);
  }
  swapchainImageViews_.clear();
  if (swapchain_ != VK_NULL_HANDLE) {
    vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
  }
}
void VulkanContext::cleanup() {
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    vkDestroySemaphore(device_, imageAvailableSemaphores_[i], nullptr);
    vkDestroySemaphore(device_, renderFinishedSemaphores_[i], nullptr);
    vkDestroyFence(device_, inFlightFences_[i], nullptr);
  }
  vkDestroyCommandPool(device_, commandPool_, nullptr);
  cleanupSwapchain();
  /// Destroys all Vulkan handles and frees device memory associated with a single AOV image.
  auto destroy_aov = [&](AovImage& aov) {
    if (aov.sampler) {
      vkDestroySampler(device_, aov.sampler, nullptr);
      aov.sampler = VK_NULL_HANDLE;
    }
    if (aov.view) {
      vkDestroyImageView(device_, aov.view, nullptr);
      aov.view = VK_NULL_HANDLE;
    }
    if (aov.image) {
      vkDestroyImage(device_, aov.image, nullptr);
      aov.image = VK_NULL_HANDLE;
    }
    if (aov.memory) {
      vkFreeMemory(device_, aov.memory, nullptr);
      aov.memory = VK_NULL_HANDLE;
    }
  };
  destroy_aov(colorAov_);
  destroy_aov(normalsAov_);
  destroy_aov(albedoAov_);
  destroy_aov(depthAov_);
  if (cudaSemaphore_) {
    vkDestroySemaphore(device_, cudaSemaphore_, nullptr);
  }
  if (quadDescPool_) {
    vkDestroyDescriptorPool(device_, quadDescPool_, nullptr);
  }
  if (quadPipeline_) {
    vkDestroyPipeline(device_, quadPipeline_, nullptr);
  }
  if (quadPipelineLayout_) {
    vkDestroyPipelineLayout(device_, quadPipelineLayout_, nullptr);
  }
  if (quadDescLayout_) {
    vkDestroyDescriptorSetLayout(device_, quadDescLayout_, nullptr);
  }
  vkDestroyRenderPass(device_, renderPass_, nullptr);
  vkDestroyDevice(device_, nullptr);
  vkDestroySurfaceKHR(instance_, surface_, nullptr);
  vkDestroyInstance(instance_, nullptr);
}
