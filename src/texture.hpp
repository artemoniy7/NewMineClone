#pragma once

#include <epoxy/gl.h>

#include <stdexcept>
#include <string>

#include <stb_image.h>

namespace mc {

// RGBA texture loaded from an image file with stb_image and uploaded to GL.
// Defaults target pixel art: nearest filtering, mipmaps, repeating wrap.
class Texture {
public:
    explicit Texture(const std::string& path, bool flipVertically = true) {
        stbi_set_flip_vertically_on_load(flipVertically ? 1 : 0);

        int width = 0;
        int height = 0;
        int channels = 0;
        unsigned char* pixels = stbi_load(path.c_str(), &width, &height, &channels, 4);
        if (pixels == nullptr) {
            const char* reason = stbi_failure_reason();
            throw std::runtime_error("cannot load texture '" + path + "': " +
                                     (reason != nullptr ? reason : "unknown error"));
        }

        width_ = width;
        height_ = height;

        glGenTextures(1, &handle_);
        glBindTexture(GL_TEXTURE_2D, handle_);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE,
                     pixels);
        glGenerateMipmap(GL_TEXTURE_2D);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
        glBindTexture(GL_TEXTURE_2D, 0);

        stbi_image_free(pixels);
    }

    ~Texture() { release(); }

    Texture(const Texture&) = delete;
    Texture& operator=(const Texture&) = delete;

    Texture(Texture&& other) noexcept
        : handle_(other.handle_), width_(other.width_), height_(other.height_) {
        other.handle_ = 0;
    }

    Texture& operator=(Texture&& other) noexcept {
        if (this != &other) {
            release();
            handle_ = other.handle_;
            width_ = other.width_;
            height_ = other.height_;
            other.handle_ = 0;
        }
        return *this;
    }

    void bind(int unit = 0) const {
        glActiveTexture(GL_TEXTURE0 + unit);
        glBindTexture(GL_TEXTURE_2D, handle_);
    }

    GLuint handle() const { return handle_; }
    int width() const { return width_; }
    int height() const { return height_; }

private:
    void release() {
        if (handle_ != 0) {
            glDeleteTextures(1, &handle_);
            handle_ = 0;
        }
    }

    GLuint handle_ = 0;
    int width_ = 0;
    int height_ = 0;
};

} // namespace mc
