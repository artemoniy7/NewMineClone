#pragma once

#include <epoxy/gl.h>
#include <stb_image.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mc {

// Array of equally sized textures (one layer per image). A 2D texture array
// avoids atlas bleeding completely and lets every face pick its own layer.
class TextureArray {
public:
    // Empty array; load() fills it (used by wrapper classes with move init).
    TextureArray() = default;

    explicit TextureArray(const std::vector<std::string>& paths) { load(paths); }

    ~TextureArray() { release(); }

    TextureArray(const TextureArray&) = delete;
    TextureArray& operator=(const TextureArray&) = delete;

    TextureArray(TextureArray&& other) noexcept { moveFrom(other); }
    TextureArray& operator=(TextureArray&& other) noexcept {
        if (this != &other) {
            release();
            moveFrom(other);
        }
        return *this;
    }

    void load(const std::vector<std::string>& paths) {
        if (paths.empty()) {
            throw std::runtime_error("texture array: no textures given");
        }

        // The first image defines the layer size; the rest must match it.
        int width = 0;
        int height = 0;
        int channels = 0;
        stbi_set_flip_vertically_on_load(1);
        unsigned char* first = stbi_load(paths.front().c_str(), &width, &height, &channels, 4);
        if (first == nullptr) {
            throw std::runtime_error("texture array: cannot load '" + paths.front() +
                                     "': " + failureReason());
        }
        if (width <= 0 || height <= 0) {
            stbi_image_free(first);
            throw std::runtime_error("texture array: bad image size in '" + paths.front() + "'");
        }

        width_ = width;
        height_ = height;
        layerCount_ = static_cast<int>(paths.size());

        glGenTextures(1, &handle_);
        glBindTexture(GL_TEXTURE_2D_ARRAY, handle_);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, width_, height_, layerCount_, 0, GL_RGBA,
                     GL_UNSIGNED_BYTE, nullptr);
        glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, width_, height_, 1, GL_RGBA,
                        GL_UNSIGNED_BYTE, first);
        stbi_image_free(first);

        for (int layer = 1; layer < layerCount_; ++layer) {
            const std::string& path = paths[static_cast<std::size_t>(layer)];
            int w = 0;
            int h = 0;
            int ch = 0;
            unsigned char* pixels = stbi_load(path.c_str(), &w, &h, &ch, 4);
            if (pixels == nullptr) {
                throw std::runtime_error("texture array: cannot load '" + path +
                                         "': " + failureReason());
            }
            if (w != width_ || h != height_) {
                stbi_image_free(pixels);
                throw std::runtime_error("texture array: '" + path + "' is " + std::to_string(w) +
                                         "x" + std::to_string(h) + ", expected " +
                                         std::to_string(width_) + "x" +
                                         std::to_string(height_));
            }
            glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, layer, width_, height_, 1, GL_RGBA,
                            GL_UNSIGNED_BYTE, pixels);
            stbi_image_free(pixels);
        }

        glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
    }

    void bind(int unit = 0) const {
        glActiveTexture(GL_TEXTURE0 + unit);
        glBindTexture(GL_TEXTURE_2D_ARRAY, handle_);
    }

    GLuint handle() const { return handle_; }
    int width() const { return width_; }
    int height() const { return height_; }
    int layerCount() const { return layerCount_; }

private:
    static std::string failureReason() {
        const char* reason = stbi_failure_reason();
        return reason != nullptr ? reason : "unknown error";
    }

    void release() {
        if (handle_ != 0) {
            glDeleteTextures(1, &handle_);
            handle_ = 0;
        }
        width_ = 0;
        height_ = 0;
        layerCount_ = 0;
    }

    void moveFrom(TextureArray& other) noexcept {
        handle_ = other.handle_;
        width_ = other.width_;
        height_ = other.height_;
        layerCount_ = other.layerCount_;
        other.handle_ = 0;
        other.width_ = 0;
        other.height_ = 0;
        other.layerCount_ = 0;
    }

    GLuint handle_ = 0;
    int width_ = 0;
    int height_ = 0;
    int layerCount_ = 0;
};

} // namespace mc
