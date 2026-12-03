cmake_minimum_required(VERSION 3.20)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

project(CornellRoom LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES 86)

find_package(Vulkan REQUIRED)
find_package(glfw3 REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(glm CONFIG REQUIRED)

set(OPTIX_ROOT "/opt/OptiXSDK" CACHE PATH "Path to OptiX SDK")


add_library(cornell_cuda STATIC
    source/cuda/RayTracer.cu
    source/cuda/AovKernels.cu
)

target_include_directories(cornell_cuda PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OPTIX_INCLUDE_DIR}
)

target_link_libraries(cornell_cuda PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
)

add_executable(CornellRoom
    source/main.cpp
    source/core/Input.cpp
    source/core/Scene.cpp
    source/render/Camera.cpp
    source/render/CudaInterop.cpp
    source/render/Renderer.cpp
    source/render/VulkanContext.cpp
    source/render/OptixDenoiser.cpp
    source/scene/SceneParser.cpp
)

target_include_directories(CornellRoom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    /opt/OptiXSDK/include
)

target_link_libraries(CornellRoom PRIVATE
    cornell_cuda
    Vulkan::Vulkan
    glfw
    nlohmann_json::nlohmann_json
    glm::glm
    dl
)

target_link_libraries(CornellRoom PRIVATE CUDA::cudart)

find_program(GLSLC glslc HINTS ENV VULKAN_SDK PATH_SUFFIXES bin)

if(GLSLC)
    set(SHADER_OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/shaders)
    file(MAKE_DIRECTORY ${SHADER_OUTPUT_DIR})

    set(SHADER_SOURCES
        shaders/fullscreen.vert
        shaders/fullscreen.frag
    )

    set(SPIRV_OUTPUTS)
    foreach(SHADER ${SHADER_SOURCES})
        get_filename_component(SHADER_NAME ${SHADER} NAME)
        set(SPIRV ${SHADER_OUTPUT_DIR}/${SHADER_NAME}.spv)
        add_custom_command(
            OUTPUT ${SPIRV}
            COMMAND ${GLSLC} -o ${SPIRV} ${CMAKE_CURRENT_SOURCE_DIR}/${SHADER}
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${SHADER}
            COMMENT "Compiling shader: ${SHADER_NAME}"
            VERBATIM
        )
        list(APPEND SPIRV_OUTPUTS ${SPIRV})
    endforeach()

    add_custom_target(shaders ALL DEPENDS ${SPIRV_OUTPUTS})
    add_dependencies(CornellRoom shaders)
else()
    message(WARNING "glslc not found. Shaders will not be compiled. Set VULKAN_SDK or install Vulkan SDK.")
endif()

add_custom_command(TARGET CornellRoom POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_CURRENT_SOURCE_DIR}/scenes
        $<TARGET_FILE_DIR:CornellRoom>/scenes
    COMMENT "Copying scenes to build directory"
)

if(GLSLC)
    add_custom_command(TARGET CornellRoom POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${SHADER_OUTPUT_DIR}
            $<TARGET_FILE_DIR:CornellRoom>/shaders
        COMMENT "Copying shaders to build directory"
    )
endif()


target_compile_definitions(CornellRoom PRIVATE
    SCENES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/scenes"
)