#pragma once

#include <stdexcept>
#include <string>
#include <utility>

#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <epoxy/gl.h>
#include <epoxy/glx.h>

namespace mc {

// X11 + GLX window with an OpenGL 3.3 core context, captured mouse and
// polled keyboard state. One instance per application is expected.
class Window {
public:
    // fullscreen = true makes the window cover the whole screen.
    Window(int width, int height, const std::string& title, bool fullscreen = false);
    ~Window();

    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    // Returns false when the window manager asks to close or Escape is pressed.
    bool processEvents();

    // Asks the window manager (EWMH) to switch between fullscreen and windowed.
    void setFullscreen(bool fullscreen);

    // Polls the physical keyboard state (immune to X11 auto-repeat events).
    bool keyDown(KeySym keysym) const;

    // Reports mouse movement since the last call, then re-centres the pointer.
    void mouseDelta(double& deltaX, double& deltaY);

    // True once per mouse press; the flag is cleared when consumed.
    bool consumeLeftClick() {
        const bool pressed = leftClickPending_;
        leftClickPending_ = false;
        return pressed;
    }
    bool consumeRightClick() {
        const bool pressed = rightClickPending_;
        rightClickPending_ = false;
        return pressed;
    }

    std::pair<int, int> size() const { return {width_, height_}; }

    void swapBuffers() { glXSwapBuffers(display_, xwindow_); }

private:
    Display* display_ = nullptr;
    ::Window xwindow_ = 0;
    Colormap colormap_ = 0;
    Atom wmDelete_ = 0;
    GLXContext context_ = nullptr;
    Cursor blankCursor_ = 0;
    int width_ = 0;
    int height_ = 0;
    bool shouldClose_ = false;
    bool leftClickPending_ = false;
    bool rightClickPending_ = false;
    bool recenterMouse_ = true;
};

// 1x1 fully transparent cursor: hides the pointer while it is grabbed.
inline Cursor createBlankCursor(Display* display) {
    char data = 0;
    const Pixmap bitmap = XCreateBitmapFromData(display, DefaultRootWindow(display), &data, 1, 1);
    XColor black{};
    const Cursor cursor = XCreatePixmapCursor(display, bitmap, bitmap, &black, &black, 0, 0);
    XFreePixmap(display, bitmap);
    return cursor;
}

inline Window::Window(int width, int height, const std::string& title, bool fullscreen) {
    display_ = XOpenDisplay(nullptr);
    if (display_ == nullptr) {
        throw std::runtime_error("cannot open X display (is DISPLAY set?)");
    }

    const int screen = DefaultScreen(display_);
    const ::Window root = RootWindow(display_, screen);

    width_ = fullscreen ? DisplayWidth(display_, screen) : width;
    height_ = fullscreen ? DisplayHeight(display_, screen) : height;
    const int windowX = fullscreen ? 0 : (DisplayWidth(display_, screen) - width_) / 2;
    const int windowY = fullscreen ? 0 : (DisplayHeight(display_, screen) - height_) / 2;

    const int visualAttribs[] = {
        GLX_X_RENDERABLE, True,
        GLX_DRAWABLE_TYPE, GLX_WINDOW_BIT,
        GLX_RENDER_TYPE, GLX_RGBA_BIT,
        GLX_X_VISUAL_TYPE, GLX_TRUE_COLOR,
        GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, GLX_ALPHA_SIZE, 8,
        GLX_DEPTH_SIZE, 24, GLX_DOUBLEBUFFER, True,
        None
    };
    int configCount = 0;
    GLXFBConfig* configs = glXChooseFBConfig(display_, screen, visualAttribs, &configCount);
    if (configs == nullptr || configCount == 0) {
        throw std::runtime_error("no suitable GLX framebuffer configuration");
    }
    GLXFBConfig fbConfig = configs[0];
    XVisualInfo* visual = glXGetVisualFromFBConfig(display_, fbConfig);
    XFree(configs);
    if (visual == nullptr) {
        throw std::runtime_error("cannot get an X visual for the GLX config");
    }

    colormap_ = XCreateColormap(display_, root, visual->visual, AllocNone);

    XSetWindowAttributes attrs{};
    attrs.colormap = colormap_;
    attrs.background_pixel = 0;
    attrs.border_pixel = 0;
    attrs.event_mask =
        ExposureMask | KeyPressMask | KeyReleaseMask | ButtonPressMask | StructureNotifyMask;

    xwindow_ = XCreateWindow(display_, root, windowX, windowY,
                             static_cast<unsigned int>(width_), static_cast<unsigned int>(height_),
                             0, visual->depth, InputOutput, visual->visual,
                             CWBorderPixel | CWColormap | CWEventMask, &attrs);
    XFree(visual);
    if (xwindow_ == 0) {
        throw std::runtime_error("cannot create the X11 window");
    }
    XStoreName(display_, xwindow_, title.c_str());

    wmDelete_ = XInternAtom(display_, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(display_, xwindow_, &wmDelete_, 1);

    XMapWindow(display_, xwindow_);
    for (;;) {
        XEvent event;
        XNextEvent(display_, &event);
        if (event.type == MapNotify) {
            break;
        }
    }

    const int contextAttribs[] = {
        GLX_CONTEXT_MAJOR_VERSION_ARB, 3,
        GLX_CONTEXT_MINOR_VERSION_ARB, 3,
        GLX_CONTEXT_PROFILE_MASK_ARB, GLX_CONTEXT_CORE_PROFILE_BIT_ARB,
        None
    };
    context_ = glXCreateContextAttribsARB(display_, fbConfig, nullptr, True, contextAttribs);
    if (context_ == nullptr || !glXMakeCurrent(display_, xwindow_, context_)) {
        throw std::runtime_error("cannot create an OpenGL 3.3 core context");
    }

    // Capture the pointer inside the window and hide the cursor for mouse-look.
    XSetInputFocus(display_, xwindow_, RevertToParent, CurrentTime);
    blankCursor_ = createBlankCursor(display_);
    XDefineCursor(display_, xwindow_, blankCursor_);
    XGrabPointer(display_, xwindow_, True, ButtonPressMask, GrabModeAsync, GrabModeAsync, xwindow_,
                 blankCursor_, CurrentTime);
    XWarpPointer(display_, None, xwindow_, 0, 0, 0, 0, width_ / 2, height_ / 2);

    if (fullscreen) {
        setFullscreen(true);
    }
    XSync(display_, False);
}

inline void Window::setFullscreen(bool fullscreen) {
    const Atom wmState = XInternAtom(display_, "_NET_WM_STATE", False);
    const Atom fullscreenAtom = XInternAtom(display_, "_NET_WM_STATE_FULLSCREEN", False);

    Atom atoms[] = {fullscreenAtom};
    XChangeProperty(display_, xwindow_, wmState, XA_ATOM, 32, PropModeReplace,
                    reinterpret_cast<const unsigned char*>(atoms), 1);

    // Also notify the window manager: some WMs only honour the client message
    // sent after the window has been mapped.
    XEvent event{};
    event.xclient.type = ClientMessage;
    event.xclient.window = xwindow_;
    event.xclient.message_type = wmState;
    event.xclient.format = 32;
    event.xclient.data.l[0] = fullscreen ? 1 : 0; // _NET_WM_STATE_ADD / _NET_WM_STATE_REMOVE
    event.xclient.data.l[1] = static_cast<long>(fullscreenAtom);
    event.xclient.data.l[2] = 0;
    XSendEvent(display_, DefaultRootWindow(display_), False,
               SubstructureRedirectMask | SubstructureNotifyMask, &event);
    XFlush(display_);
}

inline Window::~Window() {
    if (display_ == nullptr) {
        return;
    }
    XUngrabPointer(display_, CurrentTime);
    if (context_ != nullptr) {
        glXMakeCurrent(display_, None, nullptr);
        glXDestroyContext(display_, context_);
    }
    if (xwindow_ != 0) {
        XDestroyWindow(display_, xwindow_);
    }
    if (colormap_ != 0) {
        XFreeColormap(display_, colormap_);
    }
    if (blankCursor_ != 0) {
        XFreeCursor(display_, blankCursor_);
    }
    XCloseDisplay(display_);
}

inline bool Window::processEvents() {
    while (XPending(display_) > 0) {
        XEvent event;
        XNextEvent(display_, &event);
        switch (event.type) {
            case ClientMessage:
                if (static_cast<Atom>(event.xclient.data.l[0]) == wmDelete_) {
                    shouldClose_ = true;
                }
                break;
            case ConfigureNotify:
                width_ = event.xconfigure.width;
                height_ = event.xconfigure.height;
                recenterMouse_ = true;
                break;
            case DestroyNotify:
                shouldClose_ = true;
                break;
            case ButtonPress:
                if (event.xbutton.button == Button1) {
                    leftClickPending_ = true;
                } else if (event.xbutton.button == Button3) {
                    rightClickPending_ = true;
                }
                break;
            default:
                break;
        }
    }
    if (keyDown(XK_Escape)) {
        shouldClose_ = true;
    }
    return !shouldClose_;
}

inline bool Window::keyDown(KeySym keysym) const {
    const KeyCode code = XKeysymToKeycode(display_, keysym);
    if (code == 0) {
        return false;
    }
    char keys[32] = {};
    XQueryKeymap(display_, keys);
    return (keys[code / 8] & (1 << (code % 8))) != 0;
}

inline void Window::mouseDelta(double& deltaX, double& deltaY) {
    const int centerX = width_ / 2;
    const int centerY = height_ / 2;
    ::Window rootReturn = 0;
    ::Window childReturn = 0;
    int rootX = 0;
    int rootY = 0;
    int windowX = 0;
    int windowY = 0;
    unsigned int mask = 0;

    if (!XQueryPointer(display_, xwindow_, &rootReturn, &childReturn, &rootX, &rootY, &windowX,
                       &windowY, &mask)) {
        deltaX = 0.0;
        deltaY = 0.0;
        return;
    }

    const int offsetX = windowX - centerX;
    const int offsetY = windowY - centerY;

    // At startup and after a resize the pointer has to settle at the centre:
    // warping is asynchronous, and until it does the samples must not turn the
    // camera, otherwise the first frames silently rotate the view.
    if (recenterMouse_) {
        if (offsetX == 0 && offsetY == 0) {
            recenterMouse_ = false;
        } else {
            XWarpPointer(display_, None, xwindow_, 0, 0, 0, 0, centerX, centerY);
        }
        deltaX = 0.0;
        deltaY = 0.0;
        return;
    }

    deltaX = static_cast<double>(offsetX);
    deltaY = static_cast<double>(offsetY);
    if (offsetX != 0 || offsetY != 0) {
        XWarpPointer(display_, None, xwindow_, 0, 0, 0, 0, centerX, centerY);
    }
}

} // namespace mc
