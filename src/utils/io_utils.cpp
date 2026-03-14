#include "io_utils.h"
#include <cstdio>

void writeTrianglesToFile(const char *filename, const std::vector<float4> &vertices,
                         const std::vector<unsigned int> &indices)
{
    FILE *file = fopen(filename, "wb");
    if (!file) {
        fprintf(stderr, "Error opening file %s for writing\n", filename);
        return;
    }

    unsigned int vertexCount = vertices.size();
    unsigned int indexCount = indices.size();

    fwrite(&vertexCount, sizeof(unsigned int), 1, file);
    fwrite(&indexCount, sizeof(unsigned int), 1, file);
    fwrite(vertices.data(), sizeof(float4), vertexCount, file);
    fwrite(indices.data(), sizeof(unsigned int), indexCount, file);

    fclose(file);
}
