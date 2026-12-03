/**
 * @file Input.hpp
 * @brief GLFW keyboard and mouse input handler for camera navigation.
 */
#pragma once
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>

class Camera;

/**
 * @class Input
 * @brief Manages GLFW input callbacks and polls continuous movement keys to control the Camera.
 */
class Input {
public:
    /**
     * @brief Constructs the input handler and registers GLFW callbacks on the window.
     * @param window Pointer to the active GLFWwindow.
     * @param camera Reference to the Camera controlled by user input.
     */
    Input(GLFWwindow* window, Camera& camera);

    /**
     * @brief Destructor. Restores or detaches GLFW callbacks if necessary.
     */
    ~Input();

    /**
     * @brief Processes continuous keyboard state (e.g., WASD movement) and updates the camera.
     * @param dt Frame delta time in seconds.
     */
    void poll(float dt);

private:
    /**
     * @brief GLFW key press/release callback.
     * @param w Window handle.
     * @param key Keyboard key token.
     * @param scancode Platform-specific scancode.
     * @param action Key action (GLFW_PRESS, GLFW_RELEASE, GLFW_REPEAT).
     * @param mods Modifier bitfield.
     */
    static void keyCallback(GLFWwindow* w, int key, int scancode, int action, int mods);

    /**
     * @brief GLFW mouse cursor movement callback for first-person look rotation.
     * @param w Window handle.
     * @param xpos New cursor X coordinate.
     * @param ypos New cursor Y coordinate.
     */
    static void cursorCallback(GLFWwindow* w, double xpos, double ypos);

    /**
     * @brief GLFW mouse button callback to toggle cursor capture mode.
     * @param w Window handle.
     * @param button Mouse button token.
     * @param action Button action (GLFW_PRESS, GLFW_RELEASE).
     * @param mods Modifier bitfield.
     */
    static void mouseButtonCallback(GLFWwindow* w, int button, int action, int mods);

    GLFWwindow* window_;          ///< Associated GLFW window handle.
    Camera& camera_;              ///< Target camera instance being controlled.

    bool keys_[1024] = {};        ///< Key state lookup table indexed by GLFW key codes.
    double lastMouseX_ = 0.0;     ///< Last recorded cursor X position.
    double lastMouseY_ = 0.0;     ///< Last recorded cursor Y position.
    bool firstMouse_ = true;      ///< Flag to prevent sudden jump on initial cursor capture.
    bool mouseCaptured_ = false;  ///< Indicates whether the cursor is currently locked/captured.
};
