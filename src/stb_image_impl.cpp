// Single translation unit that compiles the vendored stb libraries.
// Strict warnings are silenced for this file in CMake: it is third-party code.

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image.h>
#include <stb_image_write.h>
