#pragma once

#include <epoxy/gl.h>

#include <cstddef>
#include <stdexcept>
#include <string>

#include "math.hpp"

namespace mc {

inline GLuint compileShader(GLenum type, const char* source) {
    const GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint compiled = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (compiled != GL_TRUE) {
        GLint logLength = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &logLength);
        std::string log(static_cast<std::size_t>(logLength > 0 ? logLength : 1), '\0');
        glGetShaderInfoLog(shader, logLength, nullptr, log.data());
        glDeleteShader(shader);
        const char* kind = type == GL_VERTEX_SHADER ? "vertex" : "fragment";
        throw std::runtime_error(std::string(kind) + " shader compilation failed:\n" + log);
    }
    return shader;
}

class ShaderProgram {
public:
    ShaderProgram(const char* vertexSource, const char* fragmentSource) {
        const GLuint vertexShader = compileShader(GL_VERTEX_SHADER, vertexSource);
        const GLuint fragmentShader = compileShader(GL_FRAGMENT_SHADER, fragmentSource);

        program_ = glCreateProgram();
        glAttachShader(program_, vertexShader);
        glAttachShader(program_, fragmentShader);
        glLinkProgram(program_);

        glDeleteShader(vertexShader);
        glDeleteShader(fragmentShader);

        GLint linked = GL_FALSE;
        glGetProgramiv(program_, GL_LINK_STATUS, &linked);
        if (linked != GL_TRUE) {
            GLint logLength = 0;
            glGetProgramiv(program_, GL_INFO_LOG_LENGTH, &logLength);
            std::string log(static_cast<std::size_t>(logLength > 0 ? logLength : 1), '\0');
            glGetProgramInfoLog(program_, logLength, nullptr, log.data());
            glDeleteProgram(program_);
            program_ = 0;
            throw std::runtime_error("shader program link failed:\n" + log);
        }
    }

    ~ShaderProgram() {
        if (program_ != 0) {
            glDeleteProgram(program_);
        }
    }

    ShaderProgram(const ShaderProgram&) = delete;
    ShaderProgram& operator=(const ShaderProgram&) = delete;

    void use() const { glUseProgram(program_); }

    void setMat4(const char* name, const Mat4& value) const {
        glUniformMatrix4fv(uniformLocation(name), 1, GL_FALSE, value.data());
    }

    void setVec3(const char* name, Vec3 value) const {
        glUniform3f(uniformLocation(name), value.x, value.y, value.z);
    }

    void setVec2(const char* name, float x, float y) const {
        glUniform2f(uniformLocation(name), x, y);
    }

    void setVec4(const char* name, float x, float y, float z, float w) const {
        glUniform4f(uniformLocation(name), x, y, z, w);
    }

    void setFloat(const char* name, float value) const {
        glUniform1f(uniformLocation(name), value);
    }

    void setInt(const char* name, int value) const {
        glUniform1i(uniformLocation(name), value);
    }

    // Uploads a vec3 array uniform (e.g. per-layer tints). Vec3 is tightly
    // packed, so its memory can be passed through directly.
    void setVec3Array(const char* name, const Vec3* values, int count) const {
        glUniform3fv(uniformLocation(name), count, reinterpret_cast<const float*>(values));
    }

private:
    GLint uniformLocation(const char* name) const {
        const GLint location = glGetUniformLocation(program_, name);
        if (location < 0) {
            throw std::runtime_error(std::string("uniform not found: ") + name);
        }
        return location;
    }

    GLuint program_ = 0;
};

} // namespace mc
