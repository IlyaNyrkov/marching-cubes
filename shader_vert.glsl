#version 410 core

layout(location = 0) in vec4 aPos;

uniform mat4 proj;
uniform mat4 view;

out vec3 fragPos;

void main() {
    fragPos = aPos.xyz;

    // FORCE W to 1.0 to ensure it is treated as a position in 3D space
    gl_Position = proj * view * vec4(aPos.xyz, 1.0);
}