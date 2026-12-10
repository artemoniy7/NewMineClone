#pragma once

#include <epoxy/gl.h>

#include <stdexcept>

namespace mc {

// Depth-only framebuffer used as the sun/moon shadow map.
// The depth texture uses hardware comparison (sampler2DShadow) with linear
// filtering, so each tap already performs 2x2 PCF on the GPU.
class ShadowMap {
public:
    static constexpr int kSize = 2048;

    ShadowMap() {
        glGenFramebuffers(1, &framebuffer_);
        glGenTextures(1, &texture_);

        glBindTexture(GL_TEXTURE_2D, texture_);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, kSize, kSize, 0,
                     GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
        const float border[4] = {1.0f, 1.0f, 1.0f, 1.0f}; // outside the map = lit
        glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);

        glBindFramebuffer(GL_FRAMEBUFFER, framebuffer_);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, texture_, 0);
        glDrawBuffer(GL_NONE);
        glReadBuffer(GL_NONE);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            throw std::runtime_error("shadow map: framebuffer is incomplete");
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    ~ShadowMap() {
        if (texture_ != 0) {
            glDeleteTextures(1, &texture_);
        }
        if (framebuffer_ != 0) {
            glDeleteFramebuffers(1, &framebuffer_);
        }
    }

    ShadowMap(const ShadowMap&) = delete;
    ShadowMap& operator=(const ShadowMap&) = delete;

    // Binds the framebuffer and sets the viewport for the depth pass.
    void begin() const {
        glBindFramebuffer(GL_FRAMEBUFFER, framebuffer_);
        glViewport(0, 0, kSize, kSize);
        glClear(GL_DEPTH_BUFFER_BIT);
    }

    void end() const { glBindFramebuffer(GL_FRAMEBUFFER, 0); }

    void bind(int unit) const {
        glActiveTexture(GL_TEXTURE0 + unit);
        glBindTexture(GL_TEXTURE_2D, texture_);
    }

    GLuint texture() const { return texture_; }

private:
    GLuint framebuffer_ = 0;
    GLuint texture_ = 0;
};

} // namespace mc
