/**
 * @file main.cpp
 * @brief Application entry point initializing GLFW, VulkanContext, Renderer, and the main render loop.
 */
#include <GLFW/glfw3.h>

#include <cstdio>
#include <stdexcept>

#include "render/Renderer.hpp"
#include "render/VulkanContext.hpp"

/**
 * @brief Entry point for the CornellRoom interactive CUDA-Vulkan path tracer.
 * @return 0 on clean exit, 1 on initialization or runtime failure.
 */
int main() {
    if (!glfwInit()) {
        std::fprintf(stderr, "glfwInit failed\n");
        return 1;
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* window = glfwCreateWindow(1280, 720, "CornellRoom", nullptr, nullptr);
    if (!window) {
        std::fprintf(stderr, "glfwCreateWindow failed\n");
        glfwTerminate();
        return 1;
    }

    try {
        VulkanContext ctx(window);
        Renderer renderer(ctx, window);

        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            renderer.drawFrame();
        }
        ctx.waitIdle();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Fatal: %s\n", e.what());
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
