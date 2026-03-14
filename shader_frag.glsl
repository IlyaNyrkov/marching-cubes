#version 410 core

in vec3 fragPos;

out vec4 FragColor;

uniform vec3 lightDir = normalize(vec3(-1.0, -1.0, -0.5));
uniform vec3 baseColor = vec3(0.8, 0.7, 0.6);

void main() {
    // 1. Calculate Face Normal on the fly
    // We take the derivative of the position with respect to screen X and Y.
    // The cross product gives us the vector perpendicular to the triangle surface.
    vec3 xTangent = dFdx(fragPos);
    vec3 yTangent = dFdy(fragPos);
    vec3 normal = normalize(cross(xTangent, yTangent));

    // 2. Lighting Calculation
    // We use abs() on the dot product so that both sides of the triangle are lit
    // (useful since you disabled face culling).
    float diffuse = abs(dot(normal, -lightDir));

    float ambient = 0.15;
    float lighting = ambient + (1.0 - ambient) * diffuse;

    vec3 color = baseColor * lighting;
    FragColor = vec4(color, 1.0);
}