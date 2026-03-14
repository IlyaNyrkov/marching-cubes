// File: main.cpp
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <cmath>
#include <cstdlib>
#include <cassert>
#include <cstring>  // Added for std::strcmp
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

// On Mac, we don't have SSBOs (GL 4.3). We will use standard VBOs/EBOs.
#define MAX_TRIANGLES 64*1024*1024

glm::vec3 cameraPos   = glm::vec3(0.0f, 5.0f, 0.0f);
glm::vec3 cameraFront = glm::vec3(0.0f, -0.3f, -1.0f);
glm::vec3 cameraUp    = glm::vec3(0.0f, 1.0f, 0.0f);

float yaw   = -90.0f;
float pitch = 0.0f;
float lastX = 400.0f, lastY = 300.0f;
bool firstMouse = true;

float cameraSpeed = 2.5f;
float sensitivity = 0.1f;

struct float4 {
    float x, y, z, w;
};
static_assert(sizeof(float4) == 16, "float4 size mismatch");

// --- Shader Helper Functions ---
GLuint createShader(GLenum type, const char* path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Failed to open shader file: " << path << std::endl;
        return 0;
    }
    std::stringstream ss;
    ss << file.rdbuf();
    std::string source = ss.str();
    const char* src = source.c_str();

    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);

    GLint success;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char log[512];
        glGetShaderInfoLog(shader, 512, nullptr, log);
        std::cerr << "Shader compile error (" << path << "):\n" << log << std::endl;
    }
    return shader;
}

GLuint createProgram(const char* vertPath, const char* fragPath) {
    GLuint vs = createShader(GL_VERTEX_SHADER, vertPath);
    GLuint fs = createShader(GL_FRAGMENT_SHADER, fragPath);

    // Geometry shaders are optional and performance-heavy on Mac,
    // usually better to skip unless strictly necessary for the algorithm.
    // If you need it, ensure it's GLSL 410 compatible.

    GLuint program = glCreateProgram();
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);

    GLint success;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if(!success) {
        char log[512];
        glGetProgramInfoLog(program, 512, NULL, log);
        std::cerr << "Program Linking Error:\n" << log << std::endl;
    }

    glDeleteShader(vs);
    glDeleteShader(fs);
    return program;
}

// --- Input Handling ---
void mouse_callback(GLFWwindow* window, double xpos, double ypos) {
    if (firstMouse) {
        lastX = xpos;
        lastY = ypos;
        firstMouse = false;
    }

    float xoffset = xpos - lastX;
    float yoffset = lastY - ypos;
    lastX = xpos;
    lastY = ypos;

    xoffset *= sensitivity;
    yoffset *= sensitivity;

    yaw   += xoffset;
    pitch += yoffset;

    if (pitch > 89.0f) pitch = 89.0f;
    if (pitch < -89.0f) pitch = -89.0f;

    glm::vec3 direction;
    direction.x = cos(glm::radians(yaw)) * cos(glm::radians(pitch));
    direction.y = sin(glm::radians(pitch));
    direction.z = sin(glm::radians(yaw)) * cos(glm::radians(pitch));
    cameraFront = glm::normalize(direction);
}

void processInput(GLFWwindow* window, float deltaTime) {
    float velocity = cameraSpeed * deltaTime;
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
        cameraPos += velocity * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
        cameraPos -= velocity * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
        cameraPos -= glm::normalize(glm::cross(cameraFront, cameraUp)) * velocity;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
        cameraPos += glm::normalize(glm::cross(cameraFront, cameraUp)) * velocity;

    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
        glfwSetWindowShouldClose(window, true);
    }
}

// --- File Reading ---
void readTrianglesFromFile(const char *filename, std::vector<float4> &vertices, std::vector<unsigned int> &indices) {
    FILE *file = fopen(filename, "rb");
    if (!file) {
        // Silent return if file doesn't exist yet (viewer might start before generator)
        return;
    }

    unsigned int vertexCount, indexCount;
    if (fread(&vertexCount, sizeof(unsigned int), 1, file) != 1) { fclose(file); return; }
    if (fread(&indexCount, sizeof(unsigned int), 1, file) != 1) { fclose(file); return; }

    vertices.resize(vertexCount);
    indices.resize(indexCount);

    if (fread(vertices.data(), sizeof(float4), vertexCount, file) != vertexCount) { fclose(file); return; }
    if (fread(indices.data(), sizeof(unsigned int), indexCount, file) != indexCount) { fclose(file); return; }

    fclose(file);
}

// --- Main ---
int main(int argc, char** argv) {
    const char* meshPath = (argc >= 2) ? argv[1] : "triangles.bin";

    if (argc >= 2 && (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0)) {
        std::cout << "Usage: " << argv[0] << " [mesh_file]\n";
        return 0;
    }

    glfwInit();

    // --- MAC COMPATIBILITY CONFIG ---
#ifdef __APPLE__
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE); // Required for Mac
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#else
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#endif

    GLFWwindow* window = glfwCreateWindow(600, 400, "GPU Triangles", nullptr, nullptr);
    if (window == nullptr) {
        std::cerr << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(0);

    if (!gladLoadGL()) {
        std::cerr << "Failed to initialize GLAD" << std::endl;
        return -1;
    }

    glEnable(GL_DEPTH_TEST);

    // Note: GL_CULL_FACE defaults to back-face culling if enabled.
    // If your triangles winding order is inconsistent, keep it disabled.
    glDisable(GL_CULL_FACE);

    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    glfwSetCursorPosCallback(window, mouse_callback);

    // IMPORTANT: Ensure your shaders are #version 410 core
    GLuint renderProgram = createProgram("../shader_vert.glsl", "../shader_frag.glsl");

    // --- Create Standard OpenGL Buffers (VBO/EBO) instead of SSBOs ---
    GLuint VBO, EBO, VAO;
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    glGenBuffers(1, &EBO);

    glBindVertexArray(VAO);

    // Bind VBO
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    // Allocate space but don't fill yet (DYNAMIC_DRAW because we update every frame)
    glBufferData(GL_ARRAY_BUFFER, MAX_TRIANGLES * sizeof(float4) * 3, nullptr, GL_DYNAMIC_DRAW);

    // Set up vertex attributes (Standard layout location = 0)
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)0);

    // Bind EBO
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, EBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, MAX_TRIANGLES * sizeof(unsigned int), nullptr, GL_DYNAMIC_DRAW);

    glBindVertexArray(0); // Unbind VAO

    GLint projLoc = glGetUniformLocation(renderProgram, "proj");
    GLint viewLoc = glGetUniformLocation(renderProgram, "view");

    float lastFrame = 0.0f;
    static int frameCount = 0;
    static float timeAccum = 0.0f;

    while (!glfwWindowShouldClose(window)) {
        float currentFrame = static_cast<float>(glfwGetTime());
        float deltaTime = currentFrame - lastFrame;
        lastFrame = currentFrame;

        processInput(window, deltaTime);

        // --- Read Data ---
        std::vector<float4> vertices;
        std::vector<unsigned int> indices;
        readTrianglesFromFile(meshPath, vertices, indices);

        unsigned int indexCount = static_cast<unsigned int>(indices.size());

        // --- Upload to GPU (Standard VBO/EBO update) ---
        if (!vertices.empty()) {
            glBindBuffer(GL_ARRAY_BUFFER, VBO);
            // Orphan the buffer (optional optimization) or just subdata
            glBufferSubData(GL_ARRAY_BUFFER, 0, vertices.size() * sizeof(float4), vertices.data());
        }

        if (!indices.empty()) {
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, EBO);
            glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, indices.size() * sizeof(unsigned int), indices.data());
        }

        // --- Render ---
        glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glUseProgram(renderProgram);

        glm::mat4 proj = glm::perspective(glm::radians(45.0f), 800.0f / 600.0f, 0.1f, 100.0f);
        glm::mat4 view = glm::lookAt(cameraPos, cameraPos + cameraFront, cameraUp);

        glUniformMatrix4fv(projLoc, 1, GL_FALSE, glm::value_ptr(proj));
        glUniformMatrix4fv(viewLoc, 1, GL_FALSE, glm::value_ptr(view));

        glBindVertexArray(VAO);

        if (indexCount > 0) {
            glDrawElements(GL_TRIANGLES, indexCount, GL_UNSIGNED_INT, 0);
        }

        // --- FPS Counter ---
        frameCount++;
        timeAccum += deltaTime;
        if (timeAccum >= 1.0f) {
            std::cout << "FPS: " << frameCount << " | Indices: " << indexCount << std::endl;
            frameCount = 0;
            timeAccum = 0.0f;
        }

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    glDeleteVertexArrays(1, &VAO);
    glDeleteBuffers(1, &VBO);
    glDeleteBuffers(1, &EBO);
    glDeleteProgram(renderProgram);
    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}