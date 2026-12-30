// ggml OpenGL backend (skeleton, plan item P52)
//
// OpenGL 4.3 compute through WGL, for drivers where D3D compute is weak or missing:
//  - one device per GL context; the context lives on a hidden window, core profile 4.3 or newer
//  - every GL function past 1.1 comes from wglGetProcAddress (no GLAD/GLEW)
//  - tensor buffers are SSBOs; each tensor is bound at an aligned offset at or before it, the rest of the
//    offset is passed to the kernel in elements (same scheme as the D3D11 backend)
//  - kernels are GLSL 430 ports of the D3D11 HLSL, compiled by the driver at run time; the program
//    binaries are cached on disk
//  - GL contexts are thread-bound: every entry point makes the context current on the calling thread
//    and restores the previous one when it returns
// Ops: MUL_MAT (f32/f16 weights; Q4_0/Q8_0/Q4_K/Q6_K weights through the mat-vec kernel), CPY, ADD, MUL, SCALE, GET_ROWS; everything else stays on the CPU.

#include "ggml-opengl.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include "ggml-opengl-shaders.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <GL/gl.h>
#else
// Linux: EGL without a window; no GL or EGL headers needed, libEGL is opened at run time
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#include <cstdint>
#include <cstddef>
typedef unsigned int  GLenum;
typedef unsigned int  GLuint;
typedef int           GLint;
typedef int           GLsizei;
typedef unsigned char GLubyte;
typedef unsigned int  GLbitfield;
#define APIENTRY
#define GL_NO_ERROR      0
#define GL_TRUE          1
#define GL_UNSIGNED_BYTE 0x1401
#define GL_RENDERER      0x1F01
#define GL_VERSION       0x1F02
#define GL_EXTENSIONS    0x1F03
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// Below 16 columns the matvec kernel is as fast or faster (measured for the D3D11 kernels, not for GL)
#ifndef GGML_GL_TILED_DEFAULT
#define GGML_GL_TILED_DEFAULT        16   // exp352: build with -DGGML_GL_TILED_DEFAULT=N to A/B the threshold
#endif
#ifndef GGML_GL_TILED_MMID_DEFAULT
#define GGML_GL_TILED_MMID_DEFAULT   16   // exp356: MUL_MAT_ID tiled gate (tokens), separate from the dense MUL_MAT gate; env GGML_OPENGL_TILED_MMID
#endif
#ifndef GGML_GL_MV_MULTI_DEFAULT
#define GGML_GL_MV_MULTI_DEFAULT     1   // exp355: 1 = Q4_0 / Q8_0 word-window mat-vec for 2..15 columns (decode once, MAX_COLS accumulators); v0.1.0: on (exp357/364)
#endif
#ifndef GGML_GL_MV_COLS_DEFAULT
#define GGML_GL_MV_COLS_DEFAULT      4   // exp351: build with -DGGML_GL_MV_COLS_DEFAULT=8 for 8-column mat-vec
#endif
#define GGML_GL_WG_SIZE              256
#ifndef GGML_GL_MAX_TPR
#define GGML_GL_MAX_TPR              GGML_GL_WG_SIZE   // matrix-vector threads per row cap (power of two)
#endif
#define GGML_GL_MAX_WG_PER_DIM       65535
#define GGML_GL_BINDING_ALIGNMENT    256   // minimum tensor binding alignment; raised to the driver's SSBO offset alignment
#define GGML_GL_PARAM_SLOT_SIZE      256
#define GGML_GL_FLASH_ATTN_TMP_MAX   (64ull * 1024 * 1024)   // cap on the block results buffer
#define GGML_GL_PARAM_SLOT_COUNT     1024
#define GGML_GL_BUFFER_SLACK         256   // past the end of every buffer: unaligned loads read one word further

#define CEIL_DIV(M, N) (((M) + (N) - 1) / (N))

/* GL enums past 1.1, prefixed E_ so they never collide with GL/gl.h */

enum : GLenum {
    E_COMPUTE_SHADER                       = 0x91B9,
    E_SHADER_STORAGE_BUFFER                = 0x90D2,
    E_UNIFORM_BUFFER                       = 0x8A11,
    E_COPY_READ_BUFFER                     = 0x8F36,
    E_COPY_WRITE_BUFFER                    = 0x8F37,
    E_SHADER_STORAGE_BARRIER_BIT           = 0x2000,
    E_ALL_BARRIER_BITS                     = 0xFFFFFFFF,
    E_MAX_COMPUTE_SHADER_STORAGE_BLOCKS    = 0x90DB,
    E_MAX_SHADER_STORAGE_BLOCK_SIZE        = 0x90DE,
    E_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT = 0x90DF,
    E_UNIFORM_BUFFER_OFFSET_ALIGNMENT      = 0x8A34,
    E_NUM_EXTENSIONS                       = 0x821D,
    E_SHADING_LANGUAGE_VERSION             = 0x8B8C,
    E_CONTEXT_FLAGS                        = 0x821E,
    E_CONTEXT_FLAG_DEBUG_BIT               = 0x0002,
    E_COMPILE_STATUS                       = 0x8B81,
    E_LINK_STATUS                          = 0x8B82,
    E_INFO_LOG_LENGTH                      = 0x8B84,
    E_DYNAMIC_COPY                         = 0x88EA,
    E_DYNAMIC_DRAW                         = 0x88E8,
    E_DEBUG_OUTPUT                         = 0x92E0,
    E_DEBUG_OUTPUT_SYNCHRONOUS             = 0x8242,
    E_DEBUG_SEVERITY_NOTIFICATION          = 0x826B,
    E_R8UI                                 = 0x8232,
    E_RED_INTEGER                          = 0x8D94,
    E_PROGRAM_BINARY_RETRIEVABLE_HINT      = 0x8257,
    E_PROGRAM_BINARY_LENGTH                = 0x8741,
    E_NUM_PROGRAM_BINARY_FORMATS           = 0x87FE,
    E_VBO_FREE_MEMORY_ATI                  = 0x87FB,
    E_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX = 0x9047,
    E_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX = 0x9049,
    E_TIME_ELAPSED                         = 0x88BF,
    E_QUERY_RESULT                         = 0x8866,
    E_MAP_READ_BIT                         = 0x0001,
    E_MAP_WRITE_BIT                        = 0x0002,
    E_CLIENT_STORAGE_BIT                   = 0x0200,
    E_MAP_PERSISTENT_BIT                   = 0x0040,
    E_MAP_COHERENT_BIT                     = 0x0080,
    E_SYNC_GPU_COMMANDS_COMPLETE           = 0x9117,
    E_SYNC_FLUSH_COMMANDS_BIT              = 0x0001,
    E_TIMEOUT_EXPIRED                      = 0x911B,
    E_WAIT_FAILED                          = 0x911D,
};
enum : int {
    E_WGL_CONTEXT_MAJOR_VERSION = 0x2091,
    E_WGL_CONTEXT_MINOR_VERSION = 0x2092,
    E_WGL_CONTEXT_FLAGS         = 0x2094,
    E_WGL_CONTEXT_DEBUG_BIT     = 0x0001,
    E_WGL_CONTEXT_PROFILE_MASK  = 0x9126,
    E_WGL_CONTEXT_CORE_BIT      = 0x0001,
};

typedef struct gl_sync_s * gl_sync_t;   // GLsync
typedef void (APIENTRY * gl_debug_cb_t)(GLenum, GLenum, GLuint, GLenum, GLsizei, const char *, const void *);

// required functions past GL 1.1; the device is skipped when one is missing
#define GGML_GL_FUNCS(X) \
    X(const GLubyte *, glGetStringi, (GLenum, GLuint)) \
    X(void, glGetInteger64v, (GLenum, long long *)) \
    X(GLuint, glCreateShader, (GLenum)) \
    X(void, glShaderSource, (GLuint, GLsizei, const char * const *, const GLint *)) \
    X(void, glCompileShader, (GLuint)) \
    X(void, glGetShaderiv, (GLuint, GLenum, GLint *)) \
    X(void, glGetShaderInfoLog, (GLuint, GLsizei, GLsizei *, char *)) \
    X(GLuint, glCreateProgram, (void)) \
    X(void, glAttachShader, (GLuint, GLuint)) \
    X(void, glDetachShader, (GLuint, GLuint)) \
    X(void, glLinkProgram, (GLuint)) \
    X(void, glGetProgramiv, (GLuint, GLenum, GLint *)) \
    X(void, glGetProgramInfoLog, (GLuint, GLsizei, GLsizei *, char *)) \
    X(void, glDeleteShader, (GLuint)) \
    X(void, glDeleteProgram, (GLuint)) \
    X(void, glUseProgram, (GLuint)) \
    X(void, glGenBuffers, (GLsizei, GLuint *)) \
    X(void, glDeleteBuffers, (GLsizei, const GLuint *)) \
    X(void, glBindBuffer, (GLenum, GLuint)) \
    X(void, glBufferData, (GLenum, ptrdiff_t, const void *, GLenum)) \
    X(void, glBufferSubData, (GLenum, ptrdiff_t, ptrdiff_t, const void *)) \
    X(void, glGetBufferSubData, (GLenum, ptrdiff_t, ptrdiff_t, void *)) \
    X(void, glBindBufferRange, (GLenum, GLuint, GLuint, ptrdiff_t, ptrdiff_t)) \
    X(void, glCopyBufferSubData, (GLenum, GLenum, ptrdiff_t, ptrdiff_t, ptrdiff_t)) \
    X(void, glClearBufferSubData, (GLenum, GLenum, ptrdiff_t, ptrdiff_t, GLenum, GLenum, const void *)) \
    X(void, glDispatchCompute, (GLuint, GLuint, GLuint)) \
    X(void, glMemoryBarrier, (GLbitfield))

// optional functions: debug output, program binaries, parallel compilation
#define GGML_GL_FUNCS_OPT(X) \
    X(void, glDebugMessageCallback, (gl_debug_cb_t, const void *)) \
    X(void, glGetProgramBinary, (GLuint, GLsizei, GLsizei *, GLenum *, void *)) \
    X(void, glProgramBinary, (GLuint, GLenum, const void *, GLsizei)) \
    X(void, glProgramParameteri, (GLuint, GLenum, GLint)) \
    X(void, glMaxShaderCompilerThreadsARB, (GLuint)) \
    X(void, glMaxShaderCompilerThreadsKHR, (GLuint)) \
    X(void, glGenQueries, (GLsizei, GLuint *)) \
    X(void, glBeginQuery, (GLenum, GLuint)) \
    X(void, glEndQuery, (GLenum)) \
    X(void, glGetQueryObjectui64v, (GLuint, GLenum, unsigned long long *)) \
    X(void, glBufferStorage, (GLenum, ptrdiff_t, const void *, GLbitfield)) \
    X(void *, glMapBufferRange, (GLenum, ptrdiff_t, ptrdiff_t, GLbitfield)) \
    X(gl_sync_t, glFenceSync, (GLenum, GLbitfield)) \
    X(GLenum, glClientWaitSync, (gl_sync_t, GLbitfield, unsigned long long)) \
    X(void, glDeleteSync, (gl_sync_t))

// one device only (WGL has no adapter choice), so one global table
#define GGML_GL_DECL(ret, name, args) static ret (APIENTRY * p_##name) args = nullptr;
GGML_GL_FUNCS(GGML_GL_DECL)
GGML_GL_FUNCS_OPT(GGML_GL_DECL)
#undef GGML_GL_DECL

#ifdef _WIN32
static HMODULE g_opengl32 = nullptr;

static PROC ggml_opengl_get_proc(const char * name) {
    PROC     p = wglGetProcAddress(name);
    intptr_t v = (intptr_t) p;
    if (v == 0 || v == 1 || v == 2 || v == 3 || v == -1) {
        p = g_opengl32 ? GetProcAddress(g_opengl32, name) : nullptr;
    }
    return p;
}
#else
// GL 1.1 entry points too come from eglGetProcAddress (EGL 1.5 / EGL_KHR_get_all_proc_addresses)
#define GGML_GL_FUNCS_11(X) \
    X(GLenum, glGetError, (void)) \
    X(const GLubyte *, glGetString, (GLenum)) \
    X(void, glGetIntegerv, (GLenum, GLint *)) \
    X(void, glEnable, (GLenum)) \
    X(void, glFinish, (void)) \
    X(void, glFlush, (void))

#define GGML_GL_DECL(ret, name, args) static ret (APIENTRY * p_##name) args = nullptr;
GGML_GL_FUNCS_11(GGML_GL_DECL)
#undef GGML_GL_DECL
#define glGetError    p_glGetError
#define glGetString   p_glGetString
#define glGetIntegerv p_glGetIntegerv
#define glEnable      p_glEnable
#define glFinish      p_glFinish
#define glFlush       p_glFlush

typedef void * EGLDisplay;
typedef void * EGLContext;
typedef void * EGLConfig;
typedef void * EGLSurface;
typedef int    EGLint;
typedef unsigned int EGLBoolean;
typedef unsigned int EGLenum;
enum : EGLint {
    E_EGL_NONE                     = 0x3038,
    E_EGL_EXTENSIONS               = 0x3055,
    E_EGL_OPENGL_API               = 0x30A2,
    E_EGL_CONTEXT_MAJOR_VERSION    = 0x3098,
    E_EGL_CONTEXT_MINOR_VERSION    = 0x30FB,
    E_EGL_CONTEXT_OPENGL_PROFILE_MASK = 0x30FD,
    E_EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT = 0x0001,
    E_EGL_CONTEXT_OPENGL_DEBUG     = 0x31B0,
    E_EGL_PLATFORM_SURFACELESS_MESA = 0x31DD,
};

// EGL entry points, from libEGL.so.1
#define GGML_EGL_FUNCS(X) \
    X(void *, eglGetProcAddress, (const char *)) \
    X(EGLDisplay, eglGetPlatformDisplay, (EGLenum, void *, const intptr_t *)) \
    X(EGLBoolean, eglInitialize, (EGLDisplay, EGLint *, EGLint *)) \
    X(EGLBoolean, eglTerminate, (EGLDisplay)) \
    X(const char *, eglQueryString, (EGLDisplay, EGLint)) \
    X(EGLBoolean, eglBindAPI, (EGLenum)) \
    X(EGLContext, eglCreateContext, (EGLDisplay, EGLConfig, EGLContext, const EGLint *)) \
    X(EGLBoolean, eglDestroyContext, (EGLDisplay, EGLContext)) \
    X(EGLBoolean, eglMakeCurrent, (EGLDisplay, EGLSurface, EGLSurface, EGLContext)) \
    X(EGLContext, eglGetCurrentContext, (void)) \
    X(EGLDisplay, eglGetCurrentDisplay, (void)) \
    X(EGLint, eglGetError, (void))

#define GGML_GL_DECL(ret, name, args) static ret (* p_##name) args = nullptr;
GGML_EGL_FUNCS(GGML_GL_DECL)
#undef GGML_GL_DECL

static void * g_libegl = nullptr;

static void * ggml_opengl_get_proc(const char * name) {
    return p_eglGetProcAddress ? p_eglGetProcAddress(name) : nullptr;
}
#endif

// returns the number of missing required functions
static int ggml_opengl_load_funcs() {
    int missing = 0;
#define GGML_GL_LOAD(ret, name, args) \
    p_##name = (ret (APIENTRY *) args) (void *) ggml_opengl_get_proc(#name); \
    if (!p_##name) { GGML_LOG_WARN("ggml_opengl: missing %s\n", #name); missing++; }
#ifndef _WIN32
    GGML_GL_FUNCS_11(GGML_GL_LOAD)
#endif
    GGML_GL_FUNCS(GGML_GL_LOAD)
#undef GGML_GL_LOAD
#define GGML_GL_LOAD_OPT(ret, name, args) p_##name = (ret (APIENTRY *) args) (void *) ggml_opengl_get_proc(#name);
    GGML_GL_FUNCS_OPT(GGML_GL_LOAD_OPT)
#undef GGML_GL_LOAD_OPT
    return missing;
}

static double ggml_opengl_time_us() {
#ifdef _WIN32
    static LARGE_INTEGER freq = {};
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double) now.QuadPart * 1e6 / (double) freq.QuadPart;
#else
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

// GGML_OPENGL_<name>, else GGML_D3D12_<name>: the box test runner passes only GGML_D3D12_* variables
static const char * ggml_opengl_getenv(const char * name) {
    const char * v = getenv((std::string("GGML_OPENGL_") + name).c_str());
    return v ? v : getenv((std::string("GGML_D3D12_") + name).c_str());
}

// All device buffers report the same fake host base pointer; a tensor's byte offset inside its
// buffer is recovered from tensor->data (same scheme as the WebGPU and D3D11 backends).
static void * const gl_ptr_base = (void *) (uintptr_t) 0x1000;  // NOLINT

static size_t ggml_opengl_tensor_offset(const ggml_tensor * tensor) {
    const ggml_tensor * base_tensor = tensor->view_src ? tensor->view_src : tensor;
    return (size_t) ((uintptr_t) base_tensor->data - (uintptr_t) gl_ptr_base) + tensor->view_offs;
}

/* Structs */

struct gl_pipeline {
    GLuint      prog = 0;
    std::string name;
};

struct gl_device_ctx {
    std::string name;      // "OpenGL0"
    std::string desc;      // GL_RENDERER
    std::string version;   // GL_VERSION
#ifdef _WIN32
    HWND        hwnd = nullptr;
    HDC         dc   = nullptr;
    HGLRC       ctx  = nullptr;
#else
    EGLDisplay  dpy  = nullptr;
    EGLContext  ctx  = nullptr;
#endif

    size_t   max_alloc    = 0;
    size_t   bind_align   = GGML_GL_BINDING_ALIGNMENT;
    size_t   param_slot   = GGML_GL_PARAM_SLOT_SIZE;
    bool     debug        = false;
    bool     trace        = false;   // GGML_OPENGL_TRACE: print + flush every node, alloc and copy, glFinish per node
    bool     parallel     = false;   // GL_ARB/KHR_parallel_shader_compile
    bool     prog_binary  = false;   // at least one program binary format
    bool     ati_meminfo  = false;
    bool     nvx_meminfo  = false;
    uint32_t tiled_min_cols = GGML_GL_TILED_DEFAULT;
    uint32_t tiled_mmid_min_cols = GGML_GL_TILED_MMID_DEFAULT;   // exp356
    uint32_t tiled_type_cols[GGML_TYPE_COUNT] = {};   // exp364: dense tiled gate per weight type (device x type table in ggml_opengl_init_tiled_gates); 0 = tiled_min_cols
    bool     mv_multi       = GGML_GL_MV_MULTI_DEFAULT != 0;   // exp355, env GGML_OPENGL_MV_MULTI
    uint32_t tile_m         = 64;  // rows of dst per tiled-matmul workgroup (TILE_M in mul_mat_tiled.comp): 64, or 128 on AMD (exp343b: +3..11% pp on the R9700; Intel iGPU is faster at 64)
    uint32_t tile_n         = 32;  // exp1570: columns of dst per dense tiled-matmul workgroup (TILE_N): 32 or 64; mul_mat_id always uses 32
    bool     q5k_stage      = false;   // exp1607: Q5_K weights of the dense tiled matmul unpacked by all threads; GGML_OPENGL_Q5K_STAGE=1
    int32_t  max_ssbo       = 8;       // exp1623: buffers one compute shader may bind
    bool     q3k_stage      = false;   // exp1620: the same for Q3_K; GGML_OPENGL_Q3K_STAGE=1
    uint32_t tiled_ksplit   = 0;   // tiles of k per tiled-matmul dispatch (1, 2, 4 or 8); 0 = one dispatch, loop in the shader
    uint32_t max_tpr        = GGML_GL_MAX_TPR;
    bool     mv_split       = false;   // exp1549: split kernel for one column of Q4_K, Q4_0, Q5_K, Q6_K; on for Moore Threads, GGML_OPENGL_MV_SPLIT=0/1
    uint32_t mv_cols        = GGML_GL_MV_COLS_DEFAULT;   // columns per mat-vec dispatch (4 or 8); GGML_OPENGL_MV_COLS (exp351)
    bool     no_fuse        = false;   // GGML_OPENGL_NO_FUSE: every node on its own

    GLuint   ubo       = 0;   // kernel parameters, one slot per dispatch, reused round robin
    // GL 4.4 buffer storage: the parameter buffer stays mapped (persistent, coherent) and is written with memcpy;
    // one fence per quarter of the ring keeps a slot from being rewritten while the GPU may still read it
    uint8_t *              ubo_map = nullptr;
    // exp1632: what the host read after the graph with this key; copied into tail_buf (mapped) behind the next graph with the same key
    struct host_read {
        GLuint buf;
        size_t off, size, dst;   // dst = place in tail_buf
        bool   used;
    };
    std::unordered_map<uint64_t, std::vector<host_read>> graph_reads;
    std::vector<host_read> tail_reads;             // the copies in tail_buf
    GLuint    tail_buf   = 0;
    uint8_t * tail_map   = nullptr;                // null = no such buffer, every read on its own
    gl_sync_t tail_fence = nullptr;                // null = the copies are done
    uint64_t  graph_key  = 0;                      // the last computed graph, 0 = none
    bool      tail_valid = false;                  // nothing was written since that graph
    gl_sync_t              ubo_fence[4] = {};
    // last program and SSBO bindings set by a dispatch, so repeats are skipped; forgotten at graph start and
    // whenever a buffer is deleted (a new buffer can get the deleted one's name)
    struct bind_state {
        GLuint buf    = 0;
        size_t offset = 0;
        size_t size   = 0;
    };
    GLuint                  cur_prog = 0;
    std::vector<bind_state> cur_bind;

    GLuint   fa_tmp      = 0;   // flash attention block results, grown on demand
    size_t   fa_tmp_size = 0;
    GLuint   topk_scratch      = 0;   // full sorted index rows of a long TOP_K, grown on demand
    size_t   topk_scratch_size = 0;
    GLuint   mmid_scratch      = 0;   // mul_mat_id expert tiles and pair list, grown on demand
    size_t   mmid_scratch_size = 0;
    uint32_t next_slot = 0;

    std::unordered_map<std::string, gl_pipeline> pipelines;

    // parallel compilation: a collect pass over a new graph queues the missing pipelines, which are then
    // compiled and linked together (the driver compiles them in parallel with parallel_shader_compile)
    struct pipeline_job {
        std::string key;
        std::string name;
        std::string text;   // full GLSL source with #version and defines
        std::vector<std::string> defines;
    };
    bool                      collecting       = false;
    std::vector<pipeline_job> pipeline_jobs;
    int                       last_graph_nodes = -1;

    // counters printed at exit when GGML_OPENGL_STATS is set
    bool     stats          = false;
    uint64_t n_graphs       = 0;
    uint64_t n_nodes        = 0;
    uint64_t n_dispatches   = 0;
    uint64_t n_barriers     = 0;
    uint64_t n_compiles     = 0;   // programs compiled from source
    uint64_t n_cache_hits   = 0;   // programs loaded from the disk cache
    double   t_compile_us   = 0;
    double   t_graph_us     = 0;
    uint64_t n_set_tensor   = 0;
    uint64_t n_get_tensor   = 0;
    uint64_t n_tail_hit     = 0;
    uint64_t bytes_set      = 0;
    uint64_t bytes_get      = 0;
    double   t_set_us       = 0;
    double   t_get_us       = 0;

    // GGML_OPENGL_PROFILE: GPU time per pipeline from GL_TIME_ELAPSED queries around every dispatch; the
    // queries of one graph are read at the start of the next one (by then they are done in generation)
    struct prof_entry {
        uint64_t ns = 0;
        uint64_t n  = 0;
    };
    bool                                          profile = false;
    std::vector<GLuint>                           q_free;
    std::vector<std::pair<GLuint, std::string>>   q_pending;
    std::unordered_map<std::string, prof_entry>   prof;

    std::recursive_mutex mutex;

    ggml_backend_buffer_type buft = {};
};

struct ggml_backend_opengl_buffer_context {
    std::shared_ptr<gl_device_ctx> dev;
    GLuint                         buf  = 0;
    size_t                         size = 0;   // allocated size, slack included
};

struct ggml_backend_opengl_context {
    std::shared_ptr<gl_device_ctx> dev;
    std::string                    name;
};

static std::shared_ptr<gl_device_ctx> ggml_opengl_shared_dev(gl_device_ctx * dev);

// Takes the device lock and makes the device's context current on this thread; restores the previous
// context (or none) on exit. Nests: an inner scope finds the context already current.
#ifdef _WIN32
struct gl_scope {
    gl_device_ctx &                        dev;
    std::lock_guard<std::recursive_mutex> lock;
    HGLRC                                  prev_ctx;
    HDC                                    prev_dc;
    bool                                   switched;

    explicit gl_scope(gl_device_ctx & d) : dev(d), lock(d.mutex) {
        prev_ctx = wglGetCurrentContext();
        prev_dc  = wglGetCurrentDC();
        switched = prev_ctx != dev.ctx;
        if (switched && !wglMakeCurrent(dev.dc, dev.ctx)) {
            GGML_ABORT("ggml_opengl: wglMakeCurrent failed (error %lu)", (unsigned long) GetLastError());
        }
    }
    ~gl_scope() {
        if (switched) {
            wglMakeCurrent(prev_dc, prev_ctx);
        }
    }
};

static void ggml_opengl_release_current(gl_device_ctx &) {
    wglMakeCurrent(nullptr, nullptr);
}
#else
struct gl_scope {
    gl_device_ctx &                        dev;
    std::lock_guard<std::recursive_mutex> lock;
    EGLContext                             prev_ctx;
    EGLDisplay                             prev_dpy;
    bool                                   switched;

    explicit gl_scope(gl_device_ctx & d) : dev(d), lock(d.mutex) {
        prev_ctx = p_eglGetCurrentContext();
        prev_dpy = p_eglGetCurrentDisplay();
        switched = prev_ctx != dev.ctx;
        if (switched && !p_eglMakeCurrent(dev.dpy, nullptr, nullptr, dev.ctx)) {
            GGML_ABORT("ggml_opengl: eglMakeCurrent failed (error 0x%x)", (unsigned) p_eglGetError());
        }
    }
    ~gl_scope() {
        if (switched) {
            p_eglMakeCurrent(prev_ctx ? prev_dpy : dev.dpy, nullptr, nullptr, prev_ctx);
        }
    }
};

static void ggml_opengl_release_current(gl_device_ctx & dev) {
    p_eglMakeCurrent(dev.dpy, nullptr, nullptr, nullptr);
}
#endif

static void ggml_opengl_check_error(const char * what) {
    for (int i = 0; i < 8; i++) {
        const GLenum e = glGetError();
        if (e == GL_NO_ERROR) {
            return;
        }
        GGML_LOG_ERROR("ggml_opengl: GL error 0x%04x after %s\n", (unsigned) e, what);
    }
}

/* Shader compilation and the program binary cache */

#ifndef _WIN32
// the cache code uses the Win32 wide-path calls; on Linux the paths are plain bytes
static std::string ggml_opengl_narrow(const wchar_t * s) {
    std::string r;
    for (; *s; s++) {
        r += (char) *s;
    }
    return r;
}
static FILE * _wfopen(const wchar_t * path, const wchar_t * mode) {
    return fopen(ggml_opengl_narrow(path).c_str(), ggml_opengl_narrow(mode).c_str());
}
static bool CreateDirectoryW(const wchar_t * path, void *) {
    return mkdir(ggml_opengl_narrow(path).c_str(), 0755) == 0;
}
static bool DeleteFileW(const wchar_t * path) {
    return unlink(ggml_opengl_narrow(path).c_str()) == 0;
}
#define MOVEFILE_REPLACE_EXISTING 0
static bool MoveFileExW(const wchar_t * from, const wchar_t * to, int) {
    return rename(ggml_opengl_narrow(from).c_str(), ggml_opengl_narrow(to).c_str()) == 0;
}
static unsigned GetCurrentProcessId() {
    return (unsigned) getpid();
}
#endif

// program binaries are cached in opengl-shader-cache next to ggml-opengl.dll; GGML_OPENGL_NO_SHADER_CACHE
// disables it. Unwritable folders just skip the cache.
static const std::wstring & ggml_opengl_shader_cache_dir() {
    static const std::wstring dir = []() -> std::wstring {
        if (getenv("GGML_OPENGL_NO_SHADER_CACHE") != nullptr) {
            return L"";
        }
#ifdef _WIN32
        HMODULE module = nullptr;
        wchar_t path[MAX_PATH];
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                (LPCWSTR) &ggml_opengl_shader_cache_dir, &module) ||
            GetModuleFileNameW(module, path, MAX_PATH) - 1 >= MAX_PATH - 1) {
            return L"";
        }
        std::wstring d = path;
#else
        Dl_info info = {};
        if (!dladdr((void *) &ggml_opengl_shader_cache_dir, &info) || !info.dli_fname) {
            return L"";
        }
        std::string  p = info.dli_fname;
        std::wstring d(p.begin(), p.end());
#endif
        d = d.substr(0, d.find_last_of(L"\\/") + 1) + L"opengl-shader-cache";
        CreateDirectoryW(d.c_str(), nullptr);
        return d;
    }();
    return dir;
}

// the file name is a hash of the full GLSL text (defines included), GL_RENDERER and GL_VERSION, so a
// kernel change recompiles only the programs it touches and a driver update recompiles everything.
// Do not add a global salt.
static std::wstring ggml_opengl_shader_cache_file(const gl_device_ctx & dev, const std::string & text) {
    const std::wstring & dir = ggml_opengl_shader_cache_dir();
    if (dir.empty() || !dev.prog_binary) {
        return L"";
    }
    uint64_t h = 0xcbf29ce484222325ULL;
    auto hash_bytes = [&h](const void * data, size_t size) {
        const unsigned char * b = (const unsigned char *) data;
        for (size_t i = 0; i < size; i++) {
            h = (h ^ b[i]) * 0x100000001b3ULL;
        }
    };
    hash_bytes(text.c_str(), text.size() + 1);
    hash_bytes(dev.desc.c_str(), dev.desc.size() + 1);
    hash_bytes(dev.version.c_str(), dev.version.size() + 1);
    std::wstring name = L"/0000000000000000.glbin";
    for (int i = 16; i > 0; i--, h >>= 4) {
        name[i] = L"0123456789abcdef"[h & 0xf];
    }
    return dir + name;
}

static std::vector<uint8_t> ggml_opengl_read_file(const std::wstring & file) {
    std::vector<uint8_t> data;
    FILE * f = file.empty() ? nullptr : _wfopen(file.c_str(), L"rb");
    if (f) {
        fseek(f, 0, SEEK_END);
        long size = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (size > 0) {
            data.resize((size_t) size);
            if (fread(data.data(), 1, data.size(), f) != data.size()) {
                data.clear();
            }
        }
        fclose(f);
    }
    return data;
}

// write to a per-process temp name and rename, so concurrent processes never see a partial file
static void ggml_opengl_write_file(const std::wstring & file, const void * data, size_t size) {
    if (file.empty()) {
        return;
    }
    const std::wstring tmp = file + L"." + std::to_wstring(GetCurrentProcessId()) + L".tmp";
    FILE * f = _wfopen(tmp.c_str(), L"wb");
    if (!f) {
        return;
    }
    const bool ok = fwrite(data, 1, size, f) == size;
    fclose(f);
    if (!ok || !MoveFileExW(tmp.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        DeleteFileW(tmp.c_str());
    }
}

// cache file layout: "GLPB", the binary format (4 bytes), the program binary
static bool ggml_opengl_load_binary(const std::wstring & file, GLuint prog) {
    const std::vector<uint8_t> data = ggml_opengl_read_file(file);
    if (data.size() <= 8 || memcmp(data.data(), "GLPB", 4) != 0) {
        return false;
    }
    GLenum fmt;
    memcpy(&fmt, data.data() + 4, 4);
    p_glProgramBinary(prog, fmt, data.data() + 8, (GLsizei) (data.size() - 8));
    GLint ok = 0;
    p_glGetProgramiv(prog, E_LINK_STATUS, &ok);
    while (glGetError() != GL_NO_ERROR) {}   // a rejected binary (driver update) may leave an error
    if (!ok) {
        DeleteFileW(file.c_str());
    }
    return ok != 0;
}

static void ggml_opengl_save_binary(const std::wstring & file, GLuint prog) {
    if (file.empty()) {
        return;
    }
    GLint len = 0;
    p_glGetProgramiv(prog, E_PROGRAM_BINARY_LENGTH, &len);
    if (len <= 0) {
        return;
    }
    std::vector<uint8_t> data(8 + (size_t) len);
    GLenum  fmt = 0;
    GLsizei got = 0;
    p_glGetProgramBinary(prog, len, &got, &fmt, data.data() + 8);
    if (got <= 0) {
        return;
    }
    memcpy(data.data(), "GLPB", 4);
    memcpy(data.data() + 4, &fmt, 4);
    ggml_opengl_write_file(file, data.data(), 8 + (size_t) got);
}

static std::string ggml_opengl_info_log(GLuint h, bool prog) {
    GLint n = 0;
    if (prog) {
        p_glGetProgramiv(h, E_INFO_LOG_LENGTH, &n);
    } else {
        p_glGetShaderiv(h, E_INFO_LOG_LENGTH, &n);
    }
    std::string s(std::max(n, 1), '\0');
    if (prog) {
        p_glGetProgramInfoLog(h, n, nullptr, &s[0]);
    } else {
        p_glGetShaderInfoLog(h, n, nullptr, &s[0]);
    }
    return s;
}

// the full source: #version, the work group size, the variant defines, then the kernel
static std::string ggml_opengl_shader_text(const char * source, const std::vector<std::string> & defines) {
    std::string text = "#version 430\n#define WG_SIZE " + std::to_string(GGML_GL_WG_SIZE) + "\n#define GGML_OPENGL 1\n";
    for (const auto & d : defines) {
        const size_t eq = d.find('=');
        text += "#define " + (eq == std::string::npos ? d + " 1" : d.substr(0, eq) + " " + d.substr(eq + 1)) + "\n";
    }
    return text + "#line 1\n" + source;
}

// each used shader adds a line "name<TAB>define..." to this file; the next process builds the listed
// programs at device init, all at once, so the driver compiles them in parallel
static std::wstring ggml_opengl_shader_list_file() {
    const std::wstring & dir = ggml_opengl_shader_cache_dir();
    return dir.empty() ? L"" : dir + L"/shaders.txt";
}

static std::mutex                  g_listed_mutex;
static std::map<std::string, bool> g_listed;

static void ggml_opengl_list_shader(const std::string & key, const std::string & name, const std::vector<std::string> & defines) {
    const std::wstring file = ggml_opengl_shader_list_file();
    std::lock_guard<std::mutex> lock(g_listed_mutex);
    if (file.empty() || g_listed[key]) {
        return;
    }
    g_listed[key] = true;
    std::string line = name;
    for (const auto & d : defines) {
        line += "\t" + d;
    }
    line += "\n";
    if (FILE * f = _wfopen(file.c_str(), L"ab")) {
        fwrite(line.data(), 1, line.size(), f);
        fclose(f);
    }
}

static std::string ggml_opengl_pipeline_key(const std::string & name, const std::vector<std::string> & defines) {
    std::string key = name;
    for (const auto & d : defines) {
        key += " -D" + d;
    }
    return key;
}

// Builds the queued programs: cache hits load their binary, the rest are all compiled and linked before
// any status is read, so a driver with parallel_shader_compile works on all of them at once. Needs the
// context current. skip_failed (prewarm): a program that no longer builds (a key listed by an older build) is
// dropped with a warning instead of aborting.
static void ggml_opengl_build_pipeline_jobs(gl_device_ctx & dev, bool skip_failed = false) {
    std::vector<gl_device_ctx::pipeline_job> jobs;
    jobs.swap(dev.pipeline_jobs);
    if (jobs.empty()) {
        return;
    }
    const double t0 = ggml_opengl_time_us();
    struct pending {
        size_t       job;
        GLuint       shader;
        GLuint       prog;
        std::wstring cache_file;
    };
    std::vector<pending> compiling;
    for (size_t i = 0; i < jobs.size(); i++) {
        const auto & j = jobs[i];
        if (dev.pipelines.count(j.key)) {
            continue;
        }
        const std::wstring cache_file = ggml_opengl_shader_cache_file(dev, j.text);
        GLuint             prog       = p_glCreateProgram();
        if (!cache_file.empty() && ggml_opengl_load_binary(cache_file, prog)) {
            dev.pipelines[j.key] = { prog, j.key };
            dev.n_cache_hits++;
            continue;
        }
        GLuint       shader = p_glCreateShader(E_COMPUTE_SHADER);
        const char * src    = j.text.c_str();
        p_glShaderSource(shader, 1, &src, nullptr);
        p_glCompileShader(shader);
        p_glAttachShader(prog, shader);
        if (!cache_file.empty() && p_glProgramParameteri) {
            p_glProgramParameteri(prog, E_PROGRAM_BINARY_RETRIEVABLE_HINT, GL_TRUE);
        }
        p_glLinkProgram(prog);
        compiling.push_back({ i, shader, prog, cache_file });
    }
    for (const auto & c : compiling) {
        const auto & j  = jobs[c.job];
        GLint        ok = 0;
        p_glGetShaderiv(c.shader, E_COMPILE_STATUS, &ok);
        if (!ok && skip_failed) {
            GGML_LOG_WARN("ggml_opengl: listed program %s does not build any more, skipped\n", j.key.c_str());
            p_glDeleteProgram(c.prog);
            p_glDeleteShader(c.shader);
            continue;
        }
        if (!ok) {
            GGML_LOG_ERROR("ggml_opengl: shader compilation failed for %s:\n%s\n", j.key.c_str(),
                           ggml_opengl_info_log(c.shader, false).c_str());
            fflush(stderr);
            GGML_ABORT("ggml_opengl: shader compilation failed");
        }
        p_glGetProgramiv(c.prog, E_LINK_STATUS, &ok);
        if (!ok) {
            GGML_LOG_ERROR("ggml_opengl: program link failed for %s:\n%s\n", j.key.c_str(),
                           ggml_opengl_info_log(c.prog, true).c_str());
            fflush(stderr);
            GGML_ABORT("ggml_opengl: program link failed");
        }
        p_glDetachShader(c.prog, c.shader);
        p_glDeleteShader(c.shader);
        ggml_opengl_save_binary(c.cache_file, c.prog);
        dev.pipelines[j.key] = { c.prog, j.key };
        dev.n_compiles++;
    }
    for (const auto & j : jobs) {
        ggml_opengl_list_shader(j.key, j.name, j.defines);
    }
    dev.t_compile_us += ggml_opengl_time_us() - t0;
    if (!compiling.empty() && dev.debug) {
        GGML_LOG_INFO("ggml_opengl: built %zu programs from source in %.1f ms\n", compiling.size(),
                      (ggml_opengl_time_us() - t0) / 1000.0);
    }
}

static void ggml_opengl_queue_job(gl_device_ctx & dev, const std::string & key, const char * name, const char * source,
                                  const std::vector<std::string> & defines) {
    const bool queued = std::any_of(dev.pipeline_jobs.begin(), dev.pipeline_jobs.end(),
                                    [&](const gl_device_ctx::pipeline_job & j) { return j.key == key; });
    if (!queued) {
        dev.pipeline_jobs.push_back({ key, name, ggml_opengl_shader_text(source, defines), defines });
    }
}

// defines: list of "NAME" or "NAME=VALUE"
static gl_pipeline & ggml_opengl_get_pipeline(gl_device_ctx & dev, const char * name, const char * source,
                                              const std::vector<std::string> & defines) {
    const std::string key = ggml_opengl_pipeline_key(name, defines);
    auto it = dev.pipelines.find(key);
    if (it != dev.pipelines.end()) {
        return it->second;
    }
    ggml_opengl_queue_job(dev, key, name, source, defines);
    if (dev.collecting) {
        static gl_pipeline placeholder;
        return placeholder;
    }
    ggml_opengl_build_pipeline_jobs(dev);
    return dev.pipelines.at(key);
}

// builds the programs listed by earlier processes (see ggml_opengl_list_shader); needs the context current
static void ggml_opengl_prewarm(gl_device_ctx & dev) {
    const std::wstring file = ggml_opengl_shader_list_file();
    FILE * f = file.empty() ? nullptr : _wfopen(file.c_str(), L"rb");
    if (!f) {
        return;
    }
    char buf[4096];
    while (fgets(buf, sizeof(buf), f)) {
        std::string line = buf;
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
            line.pop_back();
        }
        std::vector<std::string> fields;
        for (size_t pos = 0; pos <= line.size();) {
            const size_t tab = std::min(line.find('\t', pos), line.size());
            fields.push_back(line.substr(pos, tab - pos));
            pos = tab + 1;
        }
        for (const auto & t : glsl_table) {
            if (fields[0] == t.name) {
                const std::vector<std::string> defines(fields.begin() + 1, fields.end());
                const std::string              key = ggml_opengl_pipeline_key(t.name, defines);
                {
                    std::lock_guard<std::mutex> lock(g_listed_mutex);
                    g_listed[key] = true;
                }
                ggml_opengl_queue_job(dev, key, t.name, t.source, defines);
            }
        }
    }
    fclose(f);
    if (!dev.pipeline_jobs.empty()) {
        GGML_LOG_INFO("ggml_opengl: building %zu listed programs\n", dev.pipeline_jobs.size());
        ggml_opengl_build_pipeline_jobs(dev, true);
    }
}

/* Dispatch encoding */

struct gl_binding {
    GLuint   buf;
    size_t   offset;        // aligned byte offset the SSBO range starts at
    size_t   size;          // to the end of the buffer
    uint32_t elem_offset;   // misalignment in elements, passed to the kernel
};

// Bind at the largest aligned offset at or before the tensor such that the distance is a whole number
// of elements, so the kernel can index the remainder in elements.
static gl_binding ggml_opengl_bind_tensor(const gl_device_ctx & dev, const ggml_tensor * t) {
    auto *       buf_ctx   = (ggml_backend_opengl_buffer_context *) t->buffer->context;
    const size_t offset    = ggml_opengl_tensor_offset(t);
    const size_t type_size = ggml_type_size(t->type);
    size_t       aligned   = offset & ~(dev.bind_align - 1);
    while ((offset - aligned) % type_size != 0) {
        GGML_ASSERT(aligned >= dev.bind_align);
        aligned -= dev.bind_align;
    }
    return { buf_ctx->buf, aligned, buf_ctx->size - aligned, (uint32_t) ((offset - aligned) / type_size) };
}

static inline uint32_t ggml_opengl_u32_from_f32(float value) {
    uint32_t u;
    memcpy(&u, &value, sizeof(u));
    return u;
}

// one dispatch (params get nwg_x appended), followed by a storage barrier so the next dispatch sees
// its writes. Needs the context current.
static void ggml_opengl_dispatch(gl_device_ctx & dev, gl_pipeline & pipeline, std::vector<uint32_t> params,
                                 const std::vector<gl_binding> & bindings, uint32_t total_wg) {
    if (dev.collecting) {
        return;
    }
    const uint32_t wg_y = std::max(1u, CEIL_DIV(total_wg, (uint32_t) GGML_GL_MAX_WG_PER_DIM));
    const uint32_t wg_x = CEIL_DIV(total_wg, wg_y);
    params.push_back(wg_x);
    GGML_ASSERT(params.size() * sizeof(uint32_t) <= GGML_GL_PARAM_SLOT_SIZE);

    const size_t slot_off = (size_t) dev.next_slot * dev.param_slot;
    if (dev.ubo_map) {
        constexpr uint32_t quarter = GGML_GL_PARAM_SLOT_COUNT / 4;
        if (dev.next_slot % quarter == 0) {
            // entering quarter q: fence the work so far (it covers the previous quarter's slots), then wait for
            // the fence set when quarter q was last left
            const uint32_t q    = dev.next_slot / quarter;
            gl_sync_t &    prev = dev.ubo_fence[(q + 3) % 4];
            if (prev) {
                p_glDeleteSync(prev);
            }
            prev = p_glFenceSync(E_SYNC_GPU_COMMANDS_COMPLETE, 0);
            if (dev.ubo_fence[q]) {
                GLenum r;
                while ((r = p_glClientWaitSync(dev.ubo_fence[q], E_SYNC_FLUSH_COMMANDS_BIT, 1000000000ull)) == E_TIMEOUT_EXPIRED) {
                }
                GGML_ASSERT(r != E_WAIT_FAILED);
                p_glDeleteSync(dev.ubo_fence[q]);
                dev.ubo_fence[q] = nullptr;
            }
        }
        memcpy(dev.ubo_map + slot_off, params.data(), params.size() * sizeof(uint32_t));
    } else {
        p_glBindBuffer(E_UNIFORM_BUFFER, dev.ubo);
        p_glBufferSubData(E_UNIFORM_BUFFER, (ptrdiff_t) slot_off, (ptrdiff_t) (params.size() * sizeof(uint32_t)), params.data());
    }
    dev.next_slot = (dev.next_slot + 1) % GGML_GL_PARAM_SLOT_COUNT;
    p_glBindBufferRange(E_UNIFORM_BUFFER, 0, dev.ubo, (ptrdiff_t) slot_off, GGML_GL_PARAM_SLOT_SIZE);

    if (dev.cur_prog != pipeline.prog) {
        p_glUseProgram(pipeline.prog);
        dev.cur_prog = pipeline.prog;
    }
    if (dev.cur_bind.size() < bindings.size()) {
        dev.cur_bind.resize(bindings.size());
    }
    for (size_t i = 0; i < bindings.size(); i++) {
        const gl_binding &           b = bindings[i];
        gl_device_ctx::bind_state & c = dev.cur_bind[i];
        if (c.buf != b.buf || c.offset != b.offset || c.size != b.size) {
            p_glBindBufferRange(E_SHADER_STORAGE_BUFFER, (GLuint) i, b.buf, (ptrdiff_t) b.offset, (ptrdiff_t) b.size);
            c = { b.buf, b.offset, b.size };
        }
    }
    if (total_wg > 0) {
        GLuint q = 0;
        if (dev.profile && p_glBeginQuery) {
            if (dev.q_free.empty()) {
                dev.q_free.resize(256);
                p_glGenQueries(256, dev.q_free.data());
            }
            q = dev.q_free.back();
            dev.q_free.pop_back();
            p_glBeginQuery(E_TIME_ELAPSED, q);
        }
        p_glDispatchCompute(wg_x, wg_y, 1);
        if (q) {
            p_glEndQuery(E_TIME_ELAPSED);
            dev.q_pending.emplace_back(q, pipeline.name);
        }
        dev.n_dispatches++;
    }
    p_glMemoryBarrier(E_SHADER_STORAGE_BARRIER_BIT);
    dev.n_barriers++;
    if (dev.debug) {
        ggml_opengl_check_error(pipeline.name.c_str());
    }
}

/* Op encoders */

static std::string ggml_opengl_type_define(ggml_type type, const char * prefix) {
    std::string s = prefix;
    switch (type) {
        case GGML_TYPE_F32: s += "_F32"; break;
        case GGML_TYPE_F16: s += "_F16"; break;
        case GGML_TYPE_BF16: s += "_BF16"; break;
        case GGML_TYPE_I32: s += "_I32"; break;
        case GGML_TYPE_Q4_0: s += "_Q4_0"; break;
        case GGML_TYPE_Q4_1: s += "_Q4_1"; break;
        case GGML_TYPE_Q5_0: s += "_Q5_0"; break;
        case GGML_TYPE_Q5_1: s += "_Q5_1"; break;
        case GGML_TYPE_Q5_K: s += "_Q5_K"; break;
        case GGML_TYPE_Q4_K: s += "_Q4_K"; break;
        case GGML_TYPE_Q8_0: s += "_Q8_0"; break;
        case GGML_TYPE_Q6_K: s += "_Q6_K"; break;
        case GGML_TYPE_Q2_K: s += "_Q2_K"; break;
        case GGML_TYPE_Q3_K: s += "_Q3_K"; break;
        case GGML_TYPE_IQ4_NL: s += "_IQ4_NL"; break;
        case GGML_TYPE_IQ4_XS: s += "_IQ4_XS"; break;
        case GGML_TYPE_IQ3_S: s += "_IQ3_S"; break;
        case GGML_TYPE_IQ2_S: s += "_IQ2_S"; break;
        case GGML_TYPE_IQ2_XXS: s += "_IQ2_XXS"; break;
        case GGML_TYPE_IQ2_XS: s += "_IQ2_XS"; break;
        case GGML_TYPE_IQ3_XXS: s += "_IQ3_XXS"; break;
        case GGML_TYPE_IQ1_S: s += "_IQ1_S"; break;
        case GGML_TYPE_IQ1_M: s += "_IQ1_M"; break;
        case GGML_TYPE_MXFP4: s += "_MXFP4"; break;
        case GGML_TYPE_NVFP4: s += "_NVFP4"; break;
        case GGML_TYPE_TQ1_0: s += "_TQ1_0"; break;
        case GGML_TYPE_PTQ1_0: s += "_PTQ1_0"; break;
        case GGML_TYPE_TQ2_0: s += "_TQ2_0"; break;
        case GGML_TYPE_Q1_0: s += "_Q1_0"; break;
        case GGML_TYPE_Q2_0: s += "_Q2_0"; break;
        default: GGML_ABORT("ggml_opengl: unsupported type %s", ggml_type_name(type));
    }
    return s;
}

static void ggml_opengl_set_rows_q(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst);
static void ggml_opengl_get_rows_quant(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst, bool cpyq);

// block size of the quantised types that set_rows_q.comp can write, 0 for any other type
static uint32_t ggml_opengl_quantize_dst_qk(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ4_NL: return 32;
        case GGML_TYPE_Q2_0: return 64;
        case GGML_TYPE_Q1_0: return 128;
        default: return 0;
    }
}

// CPY of f32 rows into a quantised type that set_rows_q.comp writes: contiguous dst, same shape, whole blocks per row
static bool ggml_opengl_cpy_quantize_type(const ggml_tensor * src, const ggml_tensor * dst) {
    const uint32_t qk = ggml_opengl_quantize_dst_qk(dst->type);
    // f32 only, like the Vulkan backend (f16 -> q4_1 differed from the CPU at rounding ties)
    return qk != 0 && src->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(src, dst) && ggml_is_contiguous(dst) && src->nb[0] == ggml_type_size(src->type) &&
           src->ne[0] % qk == 0 && ggml_nbytes(dst) < (1ull << 31);
}

// quantised types get_rows_q.comp can dequantise
static bool ggml_opengl_get_rows_quant_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_TQ2_0: case GGML_TYPE_TQ1_0: case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M: case GGML_TYPE_MXFP4: case GGML_TYPE_Q1_0: case GGML_TYPE_Q2_0:
        case GGML_TYPE_NVFP4:
            return true;
        default:
            return false;
    }
}

// CPY of a quantised source to f32 through get_rows_q (rows in blocks)
static bool ggml_opengl_cpy_dequant_type(const ggml_tensor * src, const ggml_tensor * dst) {
    return dst->type == GGML_TYPE_F32 && ggml_is_quantized(src->type) && ggml_opengl_get_rows_quant_type(src->type) &&
           ggml_are_same_shape(src, dst) && dst->nb[0] == 4 && src->ne[0] % ggml_blck_size(src->type) == 0 &&
           src->nb[1] % ggml_type_size(src->type) == 0 && src->nb[2] % ggml_type_size(src->type) == 0 &&
           src->nb[3] % ggml_type_size(src->type) == 0 && ggml_nrows(dst) <= UINT32_MAX / 32;
}

// a same-type copy that the typed cpy kernel cannot express (i16, i8, i64, quantised blocks)
static bool ggml_opengl_cpy_raw_type(const ggml_tensor * src, const ggml_tensor * dst) {
    const ggml_type t = src->type;
    if (t != dst->type || t == GGML_TYPE_F32 || t == GGML_TYPE_I32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16) {
        return false;
    }
    if (ggml_blck_size(t) > 1) {
        // blocks contiguous along dim 0 in both tensors
        return src->nb[0] == ggml_type_size(t) && dst->nb[0] == ggml_type_size(t);
    }
    return true;
}

static void ggml_opengl_cpy_raw(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const size_t   ts   = ggml_type_size(src->type);
    const int64_t  blck = ggml_blck_size(src->type);
    const std::string ch = ts % 4 == 0 ? "CH4" : ts % 2 == 0 ? "CH2" : "CH1";
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, ("cpy_raw_" + ch + "_" + std::to_string(ts)).c_str(), glsl_cpy_raw,
                                                      { ch, "TS=" + std::to_string(ts) });

    const gl_binding bsrc = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bdst = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   ne   = (uint32_t) (ggml_nelements(dst) / blck);

    std::vector<uint32_t> params = {
        ne, bsrc.elem_offset, bdst.elem_offset,
        (uint32_t) (src->nb[0] / ts), (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (dst->nb[0] / ts), (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        (uint32_t) (src->ne[0] / blck), (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) (dst->ne[0] / blck), (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bsrc, bdst }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_cpy(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_opengl_cpy_quantize_type(src, dst)) {
        ggml_opengl_set_rows_q(dev, src, nullptr, dst);
        return;
    }
    if (ggml_opengl_cpy_dequant_type(src, dst)) {
        ggml_opengl_get_rows_quant(dev, src, nullptr, dst, true);
        return;
    }
    if (ggml_opengl_cpy_raw_type(src, dst)) {
        ggml_opengl_cpy_raw(dev, src, dst);
        return;
    }
    const std::vector<std::string> defines = { ggml_opengl_type_define(src->type, "SRC"), ggml_opengl_type_define(dst->type, "DST") };
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "cpy", glsl_cpy, defines);

    const gl_binding bsrc = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bdst = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   ne   = (uint32_t) ggml_nelements(dst);
    const size_t     ts   = ggml_type_size(src->type);
    const size_t     td   = ggml_type_size(dst->type);

    std::vector<uint32_t> params = {
        ne, bsrc.elem_offset, bdst.elem_offset,
        (uint32_t) (src->nb[0] / ts), (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (dst->nb[0] / td), (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bsrc, bdst }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_binary_op(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    const std::string op_define = std::string("OP_") + ggml_op_name(dst->op);   // OP_ADD, OP_SUB, OP_MUL, OP_DIV
    std::vector<std::string> defines = { ggml_opengl_type_define(dst->type, "TYPE"), op_define };
    // In-place operations on permuted views must write back at the input strides.
    if (!ggml_is_contiguous(dst)) {
        GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_are_same_stride(src0, dst));
        defines.push_back("DST_SRC0_STRIDES");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "binary", glsl_binary, defines);

    const gl_binding b0 = ggml_opengl_bind_tensor(dev, src0);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, src1);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   ne = (uint32_t) ggml_nelements(dst);
    const size_t     t0 = ggml_type_size(src0->type);
    const size_t     t1 = ggml_type_size(src1->type);

    std::vector<uint32_t> params = {
        ne, b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[0] / t0), (uint32_t) (src0->nb[1] / t0), (uint32_t) (src0->nb[2] / t0), (uint32_t) (src0->nb[3] / t0),
        (uint32_t) (src1->nb[0] / t1), (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2],
        (uint32_t) src1->ne[0], (uint32_t) src1->ne[1], (uint32_t) src1->ne[2], (uint32_t) src1->ne[3],
    };
    ggml_opengl_dispatch(dev, pipeline, params, { b0, b1, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_scale(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "scale", glsl_scale, {});

    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   ne = (uint32_t) ggml_nelements(dst);
    const size_t     ts = ggml_type_size(src->type);
    const size_t     td = ggml_type_size(dst->type);

    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        ne, (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 0)),   // scale
        ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 1)),   // bias
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_fill(gl_device_ctx & dev, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "fill", glsl_fill,
                                                      { dst->type == GGML_TYPE_F16 ? "DST_F16" : "DST_F32" });

    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   ne = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        bd.elem_offset, ne, ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_concat(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    // element sizes other than 4 bytes use an ELEMn variant: strides and offsets in units of the element size
    const size_t  ts   = ggml_type_size(dst->type);
    const int64_t blck = ggml_blck_size(dst->type);   // > 1: quantised, one element is one block of ts bytes
    std::vector<std::string> defs;
    if (blck > 1) {
        defs.push_back("ELEMBLK=" + std::to_string(ts));
    } else if (ts != 4) {
        defs.push_back("ELEM" + std::to_string(ts * 8));
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, ts == 4 && blck == 1 ? "concat" : ((blck > 1 ? "concat_b" : "concat_e") + std::to_string(blck > 1 ? ts : ts * 8)).c_str(),
                                                      glsl_concat, defs);

    const gl_binding b0  = ggml_opengl_bind_tensor(dev, src0);
    const gl_binding b1  = ggml_opengl_bind_tensor(dev, src1);
    const gl_binding bd  = ggml_opengl_bind_tensor(dev, dst);
    const int32_t    dim = ggml_get_op_params_i32(dst, 0);
    const uint32_t   ne  = (uint32_t) (ggml_nelements(dst) / blck);

    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[0] / ts), (uint32_t) (src0->nb[1] / ts), (uint32_t) (src0->nb[2] / ts), (uint32_t) (src0->nb[3] / ts),
        (uint32_t) (src1->nb[0] / ts), (uint32_t) (src1->nb[1] / ts), (uint32_t) (src1->nb[2] / ts), (uint32_t) (src1->nb[3] / ts),
        (uint32_t) (dst->nb[0] / ts), (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        ne, (uint32_t) (dst->ne[0] / blck), (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) dim, (uint32_t) (src0->ne[dim] / (dim == 0 ? blck : 1)),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { b0, b1, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_pad(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    const bool circular = ggml_get_op_params_i32(dst, 8) != 0;
    if (circular) {
        defines.push_back("CIRCULAR");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "pad", glsl_pad, defines);
    // Reduce circular offsets to one period before the shader's unsigned subtraction.
    auto left_pad = [&](int dim) {
        const int32_t pad = ggml_get_op_params_i32(dst, 2 * dim);
        const int64_t size = src->ne[dim];
        return (uint32_t) (circular && size > 0 ? (pad % size + size) % size : pad);
    };

    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   ne = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[0] / 4), (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) src->ne[3],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], ne,
        left_pad(0), left_pad(1), left_pad(2), left_pad(3),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// ROLL: cyclic shift along all four axes, one workgroup per destination row (port of the D3D12 encoder)
static void ggml_opengl_roll(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    gl_pipeline &    pipeline = ggml_opengl_get_pipeline(dev, "roll", glsl_roll, {});
    const gl_binding bs       = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd       = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   n_rows   = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], (uint32_t) dst->ne[3],
        (uint32_t) ggml_get_op_params_i32(dst, 0), (uint32_t) ggml_get_op_params_i32(dst, 1),
        (uint32_t) ggml_get_op_params_i32(dst, 2), (uint32_t) ggml_get_op_params_i32(dst, 3),
        n_rows,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, n_rows);
}

static void ggml_opengl_im2col(gl_device_ctx & dev, ggml_tensor * dst) {
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src    = dst->src[1];
    const int32_t *     op     = (const int32_t *) dst->op_params;
    const bool          is_2D  = op[6] == 1;

    std::vector<std::string> defines;
    if (dst->type == GGML_TYPE_F16) {
        defines.push_back("DST_F16");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "im2col", glsl_im2col, defines);

    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   ne = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[is_2D ? 3 : 2] / 4), (uint32_t) (src->nb[is_2D ? 2 : 1] / 4),
        is_2D ? (uint32_t) (src->nb[1] / 4) : 0u, (uint32_t) (src->nb[0] / 4),
        (uint32_t) op[0], (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4], (uint32_t) op[5],
        (uint32_t) (is_2D ? src->ne[2] : src->ne[1]), (uint32_t) (is_2D ? src->ne[1] : 1), (uint32_t) src->ne[0],
        (uint32_t) (is_2D ? kernel->ne[1] : 1), (uint32_t) kernel->ne[0],
        (uint32_t) (is_2D ? dst->ne[2] : 1), (uint32_t) dst->ne[1], ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_upscale(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const int32_t mode_flags = ggml_get_op_params_i32(dst, 0);
    float sf0 = (float) dst->ne[0] / src->ne[0];
    float sf1 = (float) dst->ne[1] / src->ne[1];
    const float sf2 = (float) dst->ne[2] / src->ne[2];
    const float sf3 = (float) dst->ne[3] / src->ne[3];
    float pixel_offset = 0.5f;
    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        pixel_offset = 0.0f;
        sf0 = dst->ne[0] > 1 && src->ne[0] > 1 ? (float) (dst->ne[0] - 1) / (src->ne[0] - 1) : sf0;
        sf1 = dst->ne[1] > 1 && src->ne[1] > 1 ? (float) (dst->ne[1] - 1) / (src->ne[1] - 1) : sf1;
    }
    std::vector<std::string> defines;
    if ((mode_flags & 0xFF) == GGML_SCALE_MODE_BILINEAR && (mode_flags & GGML_SCALE_FLAG_ANTIALIAS)) {
        defines.push_back("ANTIALIAS");
    } else if ((mode_flags & 0xFF) == GGML_SCALE_MODE_BILINEAR) {
        defines.push_back("BILINEAR");
    } else if ((mode_flags & 0xFF) == GGML_SCALE_MODE_BICUBIC) {
        defines.push_back("BICUBIC");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "upscale", glsl_upscale, defines);

    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   ne = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[0] / 4), (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], ne,
        ggml_opengl_u32_from_f32(sf0), ggml_opengl_u32_from_f32(sf1), ggml_opengl_u32_from_f32(sf2), ggml_opengl_u32_from_f32(sf3),
        ggml_opengl_u32_from_f32(pixel_offset),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// POOL_1D, port of the D3D12 path: sliding window along the row only, one workgroup per row
static void ggml_opengl_pool_1d(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (src->type == GGML_TYPE_F16) {
        defines.push_back("SRC_F16");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "pool_1d", glsl_pool_1d, defines);
    const gl_binding bs     = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd     = ggml_opengl_bind_tensor(dev, dst);
    const int32_t *  opts   = (const int32_t *) dst->op_params;
    const uint32_t   n_rows = (uint32_t) ggml_nrows(src);
    const size_t     ts     = ggml_type_size(src->type);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (dst->nb[1] / 4),
        (uint32_t) src->ne[0], (uint32_t) dst->ne[0],
        (uint32_t) opts[1], (uint32_t) opts[2], (uint32_t) opts[3],
        (uint32_t) (opts[0] == GGML_OP_POOL_MAX ? 1 : 0),
        n_rows,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, n_rows);
}

static void ggml_opengl_pool_2d(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const int32_t * op = (const int32_t *) dst->op_params;
    std::vector<std::string> defines;
    if (src->type == GGML_TYPE_F16) {
        defines.push_back("SRC_F16");
    }
    if ((ggml_op_pool) op[0] == GGML_OP_POOL_MAX) {
        defines.push_back("POOL_MAX");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "pool_2d", glsl_pool_2d, defines);

    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const size_t     ts = ggml_type_size(src->type);
    const uint32_t   ne = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) dst->ne[0], (uint32_t) dst->ne[1],
        (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4], (uint32_t) op[5], (uint32_t) op[6],
        ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_ssm_conv(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "ssm_conv", glsl_ssm_conv, {});

    const gl_binding b0 = ggml_opengl_bind_tensor(dev, src0);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, src1);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   ne = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src1->nb[1] / 4),
        (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        (uint32_t) src1->ne[0], (uint32_t) src0->ne[1], (uint32_t) dst->ne[1], ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { b0, b1, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// GROUP_NORM (f32), port of the D3D12 path: one workgroup per (group, i03)
static void ggml_opengl_group_norm(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "group_norm", glsl_group_norm, {});

    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t n_channels = (uint32_t) src->ne[2];
    const uint32_t n_groups   = (uint32_t) ggml_get_op_params_i32(dst, 0);
    const uint32_t n_batches  = (uint32_t) src->ne[3];
    float eps;
    memcpy(&eps, (const int32_t *) dst->op_params + 1, sizeof(float));

    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        n_channels, n_groups, CEIL_DIV(n_channels, n_groups), n_batches,
        ggml_opengl_u32_from_f32(eps),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, n_groups * n_batches);
}

// ADD_ID (f32), port of the D3D12 path: dst[i0, i1, i2] = src0[i0, i1, i2] + src1[i0, ids[i1, i2]]
static void ggml_opengl_add_id(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * ids,
                               ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "add_id", glsl_add_id, {});

    const gl_binding b0 = ggml_opengl_bind_tensor(dev, src0);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, src1);
    const gl_binding bi = ggml_opengl_bind_tensor(dev, ids);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   ne = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src1->nb[1] / 4),
        (uint32_t) (ids->nb[1] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { b0, b1, bi, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// ARGMAX: index of the largest element of each row, one workgroup per row
static void ggml_opengl_argmax(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "argmax", glsl_argmax, {});
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      n_rows = (uint32_t) src->ne[1];
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4),
        (uint32_t) src->ne[0], n_rows,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, n_rows);
}

// CUMSUM: inclusive prefix sum along each row
static void ggml_opengl_cumsum(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "cumsum", glsl_cumsum, {});
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(src);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], n_rows,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, n_rows);
}

// TRI: keep one triangle of each matrix, zero the rest
// exp1385: TOP_K_MASK, one workgroup per dst row (see glsl/top_k_mask.comp)
static void ggml_opengl_top_k_mask(gl_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * mask   = dst->src[0];
    ggml_tensor * top_k  = dst->src[1];
    ggml_tensor * score  = dst->src[2];
    ggml_tensor * blocks = dst->src[3];
    ggml_tensor * extra  = dst->src[4];

    const bool     f16  = dst->type == GGML_TYPE_F16;
    const uint32_t n_kv = (uint32_t) mask->ne[0];
    const uint32_t ts   = (uint32_t) ggml_type_size(dst->type);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);

    std::vector<std::string> defines;
    if (f16) {
        defines.push_back("F16");
        // whole-word fill when every dst row starts on a 4-byte boundary and holds whole words
        if (n_kv % 2 == 0 && bd.elem_offset % 2 == 0 && (dst->nb[1] % 4) == 0 && (dst->nb[2] % 4) == 0 && (dst->nb[3] % 4) == 0) {
            defines.push_back("ALIGNED");
        }
    }
    if (score) {
        defines.push_back("HAS_SCORE");
    }
    if (blocks) {
        defines.push_back("HAS_BLOCKS");
    }
    if (extra) {
        defines.push_back("HAS_EXTRA");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "top_k_mask", glsl_top_k_mask, defines);

    const gl_binding bm  = ggml_opengl_bind_tensor(dev, mask);
    const gl_binding bk  = ggml_opengl_bind_tensor(dev, top_k);
    const gl_binding bs  = score  ? ggml_opengl_bind_tensor(dev, score)  : bm;
    const gl_binding bb  = blocks ? ggml_opengl_bind_tensor(dev, blocks) : bm;
    const gl_binding be  = extra  ? ggml_opengl_bind_tensor(dev, extra)  : bm;
    auto el = [](const ggml_tensor * t, int d) { return (uint32_t) (t->nb[d] / ggml_type_size(t->type)); };
    const uint32_t n_pick = (uint32_t) (blocks ? blocks->ne[1] : score ? score->ne[0] : mask->ne[0]);
    const std::vector<uint32_t> params = {
        bm.elem_offset, bk.elem_offset, bs.elem_offset, bb.elem_offset, be.elem_offset, bd.elem_offset,
        n_kv, (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) mask->ne[1], (uint32_t) mask->ne[2], (uint32_t) mask->ne[3],
        (uint32_t) top_k->ne[0], n_pick, (uint32_t) (blocks ? blocks->ne[0] : 1), (uint32_t) (extra ? extra->ne[0] : 0),
        el(mask, 1), el(mask, 2), el(mask, 3),
        (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        el(top_k, 0), el(top_k, 1), el(top_k, 2), el(top_k, 3),
        score ? el(score, 0) : 0u, score ? el(score, 1) : 0u, score ? el(score, 2) : 0u, score ? el(score, 3) : 0u,
        blocks ? el(blocks, 0) : 0u, blocks ? el(blocks, 1) : 0u,
        extra ? el(extra, 0) : 0u, extra ? el(extra, 1) : 0u, extra ? el(extra, 2) : 0u, extra ? el(extra, 3) : 0u,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bm, bk, bs, bb, be, bd }, (uint32_t) ggml_nrows(dst));
}

static void ggml_opengl_tri(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "tri", glsl_tri, {});
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], n_rows,
        (uint32_t) ggml_get_op_params_i32(dst, 0),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, n_rows);
}

// SOLVE_TRI: forward substitution, one right-hand-side column per thread
static void ggml_opengl_solve_tri(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                 ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "solve_tri", glsl_solve_tri, {});
    const gl_binding ba = ggml_opengl_bind_tensor(dev, src0);
    const gl_binding bb = ggml_opengl_bind_tensor(dev, src1);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t n      = (uint32_t) src0->ne[0];
    const uint32_t k      = (uint32_t) src1->ne[0];
    const uint32_t n_jobs = (uint32_t) (src0->ne[2] * src0->ne[3]) * k;
    std::vector<uint32_t> params = {
        ba.elem_offset, bb.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[2] / 4), (uint32_t) (src0->nb[3] / 4),
        (uint32_t) (src1->nb[2] / 4), (uint32_t) (src1->nb[3] / 4),
        (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        n, k, (uint32_t) src0->ne[2], n_jobs,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { ba, bb, bd },
                        CEIL_DIV(n_jobs, (uint32_t) GGML_GL_WG_SIZE));
}

// ARANGE: no input tensor, dst[i] = start + step * i
static void ggml_opengl_arange(gl_device_ctx & dev, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "arange", glsl_arange, {});
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const float start = ggml_get_op_params_f32(dst, 0);
    const float step  = ggml_get_op_params_f32(dst, 2);
    std::vector<uint32_t> params = {
        bd.elem_offset, ne, ggml_opengl_u32_from_f32(start), ggml_opengl_u32_from_f32(step),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// TIMESTEP_EMBEDDING: cos/sin ladder per input timestep, one workgroup per timestep
static void ggml_opengl_timestep_embedding(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    gl_pipeline & pipeline =
        ggml_opengl_get_pipeline(dev, "timestep_embedding", glsl_timestep_embedding, {});
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      dim        = (uint32_t) ggml_get_op_params_i32(dst, 0);
    const uint32_t      max_period = (uint32_t) ggml_get_op_params_i32(dst, 1);
    const uint32_t      ne00       = (uint32_t) src->ne[0];
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset, (uint32_t) (dst->nb[1] / 4),
        ne00, dim / 2, dim, ggml_opengl_u32_from_f32(-logf((float) max_period)),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, ne00);
}

// PAD_REFLECT_1D: mirror the row into both margins, one workgroup per row
static void ggml_opengl_pad_reflect_1d(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "pad_reflect_1d", glsl_pad_reflect_1d, {});
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) src->ne[0], (uint32_t) ggml_get_op_params_i32(dst, 0), n_rows,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, n_rows);
}

static void ggml_opengl_unary(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst);

// LEAKY_RELU: negative inputs scaled by the slope in op_params; f16 goes through unary.comp (LEAKY_RELU define)
static void ggml_opengl_leaky_relu(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    if (dst->type == GGML_TYPE_F16) {
        ggml_opengl_unary(dev, src, dst);
        return;
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "leaky_relu", glsl_leaky_relu, {});
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (dst->nb[1] / 4),
        (uint32_t) dst->ne[0], n_rows,
        ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, n_rows);
}

// SUM: every element of src into one scalar, a single workgroup walking the whole tensor
static void ggml_opengl_sum(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "sum", glsl_sum, {});
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) ggml_nrows(src),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, 1);
}

static void ggml_opengl_conv_transpose_1d(gl_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src,
                                         ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "conv_transpose_1d", glsl_conv_transpose_1d, {});
    const gl_binding bk = ggml_opengl_bind_tensor(dev, knl);
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (knl->nb[1] / 4), (uint32_t) (knl->nb[2] / 4),
        (uint32_t) (src->nb[1] / 4), (uint32_t) (dst->nb[1] / 4),
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[2], (uint32_t) src->ne[0],
        (uint32_t) dst->ne[0], (uint32_t) ggml_get_op_params_i32(dst, 0),
        ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bk, bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// RWKV_WKV6 / GATED_LINEAR_ATTN / RWKV_WKV7 all carry a per-sequence state through the tokens and
// lay dst out as C*T outputs followed by that state, so they share these shape helpers.
struct gl_wkv_shape {
    uint32_t cc;       // C
    uint32_t hs;       // head size
    uint32_t tps;      // tokens per sequence
    uint32_t s_off;    // C * T
    uint32_t n_jobs;   // n_seqs * C
};

static gl_wkv_shape ggml_opengl_wkv_shape(const ggml_tensor * dst, const ggml_tensor * state) {
    const uint32_t T      = (uint32_t) dst->src[1]->ne[2];
    const uint32_t cc     = (uint32_t) dst->ne[0];
    const uint32_t heads  = (uint32_t) dst->src[1]->ne[1];
    const uint32_t n_seqs = (uint32_t) state->ne[1];
    return { cc, cc / heads, T / n_seqs, cc * T, n_seqs * cc };
}

static void ggml_opengl_rwkv_wkv6(gl_device_ctx & dev, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "rwkv_wkv6", glsl_rwkv_wkv6, {});
    const gl_binding bk = ggml_opengl_bind_tensor(dev, dst->src[0]);
    const gl_binding bv = ggml_opengl_bind_tensor(dev, dst->src[1]);
    const gl_binding br = ggml_opengl_bind_tensor(dev, dst->src[2]);
    const gl_binding bf = ggml_opengl_bind_tensor(dev, dst->src[3]);
    const gl_binding bt = ggml_opengl_bind_tensor(dev, dst->src[4]);
    const gl_binding bs = ggml_opengl_bind_tensor(dev, dst->src[5]);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const gl_wkv_shape sh = ggml_opengl_wkv_shape(dst, dst->src[5]);
    std::vector<uint32_t> params = {
        bk.elem_offset, bv.elem_offset, br.elem_offset, bf.elem_offset, bt.elem_offset,
        bs.elem_offset, bd.elem_offset,
        sh.cc, sh.hs, sh.tps, sh.s_off, sh.n_jobs,
    };
    ggml_opengl_dispatch(dev, pipeline, params,
                        { bk, bv, br, bf, bt, bs, bd },
                        CEIL_DIV(sh.n_jobs, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_rwkv_wkv7(gl_device_ctx & dev, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "rwkv_wkv7", glsl_rwkv_wkv7, {});
    const gl_binding br = ggml_opengl_bind_tensor(dev, dst->src[0]);
    const gl_binding bw = ggml_opengl_bind_tensor(dev, dst->src[1]);
    const gl_binding bk = ggml_opengl_bind_tensor(dev, dst->src[2]);
    const gl_binding bv = ggml_opengl_bind_tensor(dev, dst->src[3]);
    const gl_binding ba = ggml_opengl_bind_tensor(dev, dst->src[4]);
    const gl_binding bb = ggml_opengl_bind_tensor(dev, dst->src[5]);
    const gl_binding bs = ggml_opengl_bind_tensor(dev, dst->src[6]);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const gl_wkv_shape sh = ggml_opengl_wkv_shape(dst, dst->src[6]);
    std::vector<uint32_t> params = {
        br.elem_offset, bw.elem_offset, bk.elem_offset, bv.elem_offset, ba.elem_offset,
        bb.elem_offset, bs.elem_offset, bd.elem_offset,
        sh.cc, sh.hs, sh.tps, sh.s_off, sh.n_jobs,
    };
    ggml_opengl_dispatch(dev, pipeline, params,
                        { br, bw, bk, bv, ba, bb, bs, bd },
                        CEIL_DIV(sh.n_jobs, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_gated_linear_attn(gl_device_ctx & dev, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "gated_linear_attn", glsl_gated_linear_attn, {});
    const gl_binding bk = ggml_opengl_bind_tensor(dev, dst->src[0]);
    const gl_binding bv = ggml_opengl_bind_tensor(dev, dst->src[1]);
    const gl_binding bq = ggml_opengl_bind_tensor(dev, dst->src[2]);
    const gl_binding bg = ggml_opengl_bind_tensor(dev, dst->src[3]);
    const gl_binding bs = ggml_opengl_bind_tensor(dev, dst->src[4]);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const gl_wkv_shape sh = ggml_opengl_wkv_shape(dst, dst->src[4]);
    std::vector<uint32_t> params = {
        bk.elem_offset, bv.elem_offset, bq.elem_offset, bg.elem_offset, bs.elem_offset, bd.elem_offset,
        sh.cc, sh.hs, sh.tps, sh.s_off,
        ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
        sh.n_jobs,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bk, bv, bq, bg, bs, bd },
                        CEIL_DIV(sh.n_jobs, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_conv_2d(gl_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (knl->type == GGML_TYPE_F16) {
        defines = { "KNL_F16", "USE_16BIT" };
    }
    gl_pipeline & pipeline =
        ggml_opengl_get_pipeline(dev, knl->type == GGML_TYPE_F16 ? "conv_2d_f16" : "conv_2d", glsl_conv_2d, defines);
    const gl_binding bk = ggml_opengl_bind_tensor(dev, knl);
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const int32_t * op  = (const int32_t *) dst->op_params;
    const uint32_t  ne  = (uint32_t) ggml_nelements(dst);
    const size_t    kts = ggml_type_size(knl->type);
    std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[1], (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        (uint32_t) src->ne[2],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) op[0], (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4], (uint32_t) op[5],
        ne, (uint32_t) (src->nb[0] / 4),
        (uint32_t) (knl->nb[0] / kts), (uint32_t) (knl->nb[1] / kts), (uint32_t) (knl->nb[2] / kts), (uint32_t) (knl->nb[3] / kts),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bk, bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_conv_transpose_2d(gl_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src,
                                         ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (knl->type == GGML_TYPE_F16) {
        defines = { "KNL_F16", "USE_16BIT" };
    }
    gl_pipeline & pipeline =
        ggml_opengl_get_pipeline(dev, knl->type == GGML_TYPE_F16 ? "conv_transpose_2d_f16" : "conv_transpose_2d",
                                glsl_conv_transpose_2d, defines);
    const gl_binding bk = ggml_opengl_bind_tensor(dev, knl);
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const size_t   ts = ggml_type_size(knl->type);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (knl->nb[1] / ts), (uint32_t) (knl->nb[2] / ts), (uint32_t) (knl->nb[3] / ts),
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[1], (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        (uint32_t) knl->ne[3],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) ggml_get_op_params_i32(dst, 0),
        ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bk, bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// COUNT_EQUAL: number of positions where the two i32 tensors agree, into an i64 scalar
static void ggml_opengl_count_equal(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                   ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "count_equal", glsl_count_equal, {});
    const gl_binding b0 = ggml_opengl_bind_tensor(dev, src0);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, src1);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset * (uint32_t) ggml_type_size(dst->type),
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src0->nb[3] / 4),
        (uint32_t) (src1->nb[1] / 4), (uint32_t) (src1->nb[2] / 4), (uint32_t) (src1->nb[3] / 4),
        (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2],
        (uint32_t) ggml_nrows(src0),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { b0, b1, bd }, 1);
}

// DIAG: vector to diagonal matrix, one workgroup per destination row
static void ggml_opengl_diag(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "diag", glsl_diag, {});
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], n_rows,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, n_rows);
}

// OUT_PROD: contraction over src0's second dimension, one destination element per thread
static void ggml_opengl_out_prod(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "out_prod", glsl_out_prod, {});
    const gl_binding b0 = ggml_opengl_bind_tensor(dev, src0);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, src1);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src0->nb[3] / 4),
        (uint32_t) (src1->nb[0] / 4), (uint32_t) (src1->nb[1] / 4),
        (uint32_t) (src1->nb[2] / 4), (uint32_t) (src1->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) src0->ne[1],
        (uint32_t) (dst->ne[2] / src0->ne[2]), (uint32_t) (dst->ne[3] / src0->ne[3]),
        ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { b0, b1, bd },
                        CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_im2col_3d(gl_device_ctx & dev, ggml_tensor * dst) {
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src    = dst->src[1];
    const int32_t *     op     = (const int32_t *) dst->op_params;
    const uint32_t      IC     = (uint32_t) op[9];

    std::vector<std::string> defines;
    if (dst->type == GGML_TYPE_F16) {
        defines = { "DST_F16", "USE_16BIT" };
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "im2col_3d", glsl_im2col_3d, defines);
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      N  = (uint32_t) (src->ne[3] / IC);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[3] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[1] / 4),
        (uint32_t) op[0], (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4],
        (uint32_t) op[5], (uint32_t) op[6], (uint32_t) op[7], (uint32_t) op[8],
        IC, (uint32_t) src->ne[2], (uint32_t) src->ne[1], (uint32_t) src->ne[0],
        (uint32_t) kernel->ne[2], (uint32_t) kernel->ne[1], (uint32_t) kernel->ne[0],
        (uint32_t) (dst->ne[3] / N), (uint32_t) dst->ne[2], (uint32_t) dst->ne[1], ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_conv_3d(gl_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (knl->type == GGML_TYPE_F16) {
        defines = { "KNL_F16", "USE_16BIT" };
    }
    gl_pipeline & pipeline =
        ggml_opengl_get_pipeline(dev, knl->type == GGML_TYPE_F16 ? "conv_3d_f16" : "conv_3d", glsl_conv_3d, defines);
    const gl_binding bk = ggml_opengl_bind_tensor(dev, knl);
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const int32_t * op = (const int32_t *) dst->op_params;
    const uint32_t  ne = (uint32_t) ggml_nelements(dst);
    std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[1], (uint32_t) knl->ne[2],
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) op[9], (uint32_t) op[11],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) op[0], (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4],
        (uint32_t) op[5], (uint32_t) op[6], (uint32_t) op[7], (uint32_t) op[8],
        ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bk, bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// WIN_PART / WIN_UNPART: index remap between an image and its window tiling
static void ggml_opengl_win_part(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst, bool unpart) {
    std::vector<std::string> defines;
    if (unpart) {
        defines.push_back("UNPART");
    }
    gl_pipeline & pipeline =
        ggml_opengl_get_pipeline(dev, unpart ? "win_unpart" : "win_part", glsl_win_part, defines);
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    uint32_t w, windows_across;
    if (unpart) {
        w = (uint32_t) ggml_get_op_params_i32(dst, 0);
        // npx: how many windows span a padded row, which is the stride between window rows in src
        const uint32_t pad = (w - (uint32_t) dst->ne[1] % w) % w;
        windows_across = (pad + (uint32_t) dst->ne[1]) / w;
    } else {
        windows_across = (uint32_t) ggml_get_op_params_i32(dst, 0);
        w              = (uint32_t) ggml_get_op_params_i32(dst, 2);
    }
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        ne, windows_across, w,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// GET_REL_POS: f16 relative position lookup
static void ggml_opengl_get_rel_pos(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    gl_pipeline & pipeline =
        ggml_opengl_get_pipeline(dev, "get_rel_pos", glsl_get_rel_pos, { "USE_16BIT" });
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) src->ne[0], (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// ADD_REL_POS: both biases added in one gather, so no copy pass is needed
static void ggml_opengl_add_rel_pos(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                   ggml_tensor * src2, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "add_rel_pos", glsl_add_rel_pos, {});
    const gl_binding b0 = ggml_opengl_bind_tensor(dev, src0);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, src1);
    const gl_binding b2 = ggml_opengl_bind_tensor(dev, src2);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, b2.elem_offset, bd.elem_offset,
        (uint32_t) src1->ne[0], ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { b0, b1, b2, bd },
                        CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_col2im_1d(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const bool f16  = src->type == GGML_TYPE_F16;
    const bool bf16 = src->type == GGML_TYPE_BF16;
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, bf16 ? "col2im_1d_bf16" : f16 ? "col2im_1d_f16" : "col2im_1d", glsl_col2im_1d,
                                                      bf16 ? std::vector<std::string>{ "COL_BF16" } :
                                                      f16 ? std::vector<std::string>{ "COL_F16" } : std::vector<std::string>{});
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t k_oc = (uint32_t) src->ne[0];
    const uint32_t oc   = (uint32_t) ggml_get_op_params_i32(dst, 1);
    const uint32_t ne   = (uint32_t) ggml_nelements(dst);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        k_oc, (uint32_t) src->ne[1], k_oc / oc, (uint32_t) dst->ne[0],
        (uint32_t) ggml_get_op_params_i32(dst, 0), (uint32_t) ggml_get_op_params_i32(dst, 2),
        ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_get_rows_back(gl_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * src = dst->src[0];
    ggml_tensor * ids = dst->src[1];

    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "get_rows_back", glsl_get_rows_back, {});
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bi = ggml_opengl_bind_tensor(dev, ids);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) dst->ne[0], n_rows, (uint32_t) ggml_nelements(ids),
        (uint32_t) (src->nb[1] / 4), (uint32_t) (dst->nb[1] / 4),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bi, bd }, n_rows);
}

static void ggml_opengl_im2col_back(gl_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * src0 = dst->src[0];   // gradients of the im2col output
    ggml_tensor * src1 = dst->src[1];   // the convolution kernel, only its shape is used

    const int32_t s0 = ggml_get_op_params_i32(dst, 0);
    const int32_t s1 = ggml_get_op_params_i32(dst, 1);
    const int32_t p0 = ggml_get_op_params_i32(dst, 2);
    const int32_t p1 = ggml_get_op_params_i32(dst, 3);
    const int32_t d0 = ggml_get_op_params_i32(dst, 4);
    const int32_t d1 = ggml_get_op_params_i32(dst, 5);
    const bool is_2D = ggml_get_op_params_i32(dst, 6) == 1;

    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "im2col_back", glsl_im2col_back, {});
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src0);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    // in the 1D case the CPU pins ioh to 0 and ignores s1/p1/d1, so neutral values give the same result
    std::vector<uint32_t> params = {
        (uint32_t) (is_2D ? dst->ne[3] : dst->ne[2]),
        (uint32_t) (is_2D ? dst->ne[2] : dst->ne[1]),
        (uint32_t) (is_2D ? dst->ne[1] : 1),
        (uint32_t) dst->ne[0],
        (uint32_t) (is_2D ? src1->ne[1] : 1),
        (uint32_t) src1->ne[0],
        (uint32_t) (is_2D ? src0->ne[2] : 1),
        (uint32_t) src0->ne[1],
        (uint32_t) s0, (uint32_t) (is_2D ? s1 : 1),
        (uint32_t) p0, (uint32_t) (is_2D ? p1 : 0),
        (uint32_t) d0, (uint32_t) (is_2D ? d1 : 1),
        bs.elem_offset, bd.elem_offset, ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_rms_norm_back(gl_device_ctx & dev, ggml_tensor * dz, ggml_tensor * x, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "rms_norm_back", glsl_rms_norm_back, {});
    const gl_binding bz = ggml_opengl_bind_tensor(dev, dz);
    const gl_binding bx = ggml_opengl_bind_tensor(dev, x);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    std::vector<uint32_t> params = {
        bz.elem_offset, bx.elem_offset, bd.elem_offset,
        (uint32_t) (dz->nb[1] / 4), (uint32_t) (dz->nb[2] / 4), (uint32_t) (dz->nb[3] / 4),
        (uint32_t) (x->nb[1] / 4), (uint32_t) (x->nb[2] / 4), (uint32_t) (x->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], n_rows,
        ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bz, bx, bd }, n_rows);
}

static void ggml_opengl_silu_back(gl_device_ctx & dev, ggml_tensor * dy, ggml_tensor * x, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "silu_back", glsl_silu_back, {});
    const gl_binding bg = ggml_opengl_bind_tensor(dev, dy);
    const gl_binding bx = ggml_opengl_bind_tensor(dev, x);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    std::vector<uint32_t> params = { bg.elem_offset, bx.elem_offset, bd.elem_offset, ne };
    ggml_opengl_dispatch(dev, pipeline, params, { bg, bx, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_soft_max_back(gl_device_ctx & dev, ggml_tensor * dy, ggml_tensor * y, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "soft_max_back", glsl_soft_max_back, {});
    const gl_binding bg = ggml_opengl_bind_tensor(dev, dy);
    const gl_binding by = ggml_opengl_bind_tensor(dev, y);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    std::vector<uint32_t> params = {
        bg.elem_offset, by.elem_offset, bd.elem_offset, (uint32_t) dst->ne[0], n_rows,
        ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bg, by, bd }, n_rows);
}

static void ggml_opengl_repeat_back(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "repeat_back", glsl_repeat_back, {});
    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], (uint32_t) dst->ne[3],
        (uint32_t) (src->ne[0] / dst->ne[0]), (uint32_t) (src->ne[1] / dst->ne[1]),
        (uint32_t) (src->ne[2] / dst->ne[2]), (uint32_t) (src->ne[3] / dst->ne[3]),
        ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// the loss is a single scalar, so the whole reduction runs in one workgroup
static void ggml_opengl_cross_entropy_loss(gl_device_ctx & dev, ggml_tensor * s0, ggml_tensor * s1, ggml_tensor * dst) {
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "cross_entropy_loss", glsl_cross_entropy_loss, {});
    const gl_binding b0 = ggml_opengl_bind_tensor(dev, s0);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, s1);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset, (uint32_t) s0->ne[0], (uint32_t) ggml_nrows(s0),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { b0, b1, bd }, 1);
}

static void ggml_opengl_cross_entropy_loss_back(gl_device_ctx & dev, ggml_tensor * dst) {
    gl_pipeline & pipeline =
        ggml_opengl_get_pipeline(dev, "cross_entropy_loss_back", glsl_cross_entropy_loss_back, {});
    const gl_binding bg = ggml_opengl_bind_tensor(dev, dst->src[0]);
    const gl_binding b0 = ggml_opengl_bind_tensor(dev, dst->src[1]);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, dst->src[2]);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    std::vector<uint32_t> params = {
        bg.elem_offset, b0.elem_offset, b1.elem_offset, bd.elem_offset, (uint32_t) dst->ne[0], n_rows,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bg, b0, b1, bd }, n_rows);
}

// OPT_STEP_SGD / OPT_STEP_ADAMW: dst is a view of src0, so the update lands in src0's own buffer
static void ggml_opengl_opt_step(gl_device_ctx & dev, ggml_tensor * dst, bool adamw) {
    ggml_tensor * w = dst->src[0];
    ggml_tensor * g = dst->src[1];
    ggml_tensor * m = adamw ? dst->src[2] : g;
    ggml_tensor * v = adamw ? dst->src[3] : g;
    ggml_tensor * p = adamw ? dst->src[4] : dst->src[2];

    std::vector<std::string> defines;
    if (adamw) {
        defines.push_back("ADAMW");
    }
    gl_pipeline & pipeline =
        ggml_opengl_get_pipeline(dev, adamw ? "opt_step_adamw" : "opt_step_sgd", glsl_opt_step, defines);
    const gl_binding bw = ggml_opengl_bind_tensor(dev, w);
    const gl_binding bg = ggml_opengl_bind_tensor(dev, g);
    const gl_binding bm = ggml_opengl_bind_tensor(dev, m);
    const gl_binding bv = ggml_opengl_bind_tensor(dev, v);
    const gl_binding bp = ggml_opengl_bind_tensor(dev, p);
    const uint32_t ne = (uint32_t) ggml_nelements(w);
    std::vector<uint32_t> params = {
        bw.elem_offset, bg.elem_offset, bm.elem_offset, bv.elem_offset, bp.elem_offset, ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bw, bg, bm, bv, bp },
                        CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// SET / ACC: dst takes a copy of src0, then src1 lands in the view described by op_params.
// Two dispatches, because the copy has to be complete before the scatter overwrites part of it.
static void ggml_opengl_set_acc(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                               ggml_tensor * dst, bool acc) {
    if (src0->data != dst->data) {
        ggml_opengl_cpy(dev, src0, dst);
    }
    std::vector<std::string> defines;
    if (acc) {
        defines.push_back("ACC");
    }
    const bool raw = src1->type == GGML_TYPE_I32;
    if (raw) {
        defines.push_back("RAW");
    }
    gl_pipeline & pipeline =
        ggml_opengl_get_pipeline(dev, acc ? "set_acc_add" : raw ? "set_acc_raw" : "set_acc", glsl_set_acc, defines);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, src1);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(src1);
    // the view strides and offset are byte counts in op_params; the kernel indexes in elements
    std::vector<uint32_t> params = {
        b1.elem_offset, bd.elem_offset,
        (uint32_t) (src1->nb[1] / 4), (uint32_t) (src1->nb[2] / 4), (uint32_t) (src1->nb[3] / 4),
        (uint32_t) (ggml_get_op_params_i32(dst, 0) / 4), (uint32_t) (ggml_get_op_params_i32(dst, 1) / 4),
        (uint32_t) (ggml_get_op_params_i32(dst, 2) / 4), (uint32_t) (ggml_get_op_params_i32(dst, 3) / 4),
        (uint32_t) src1->ne[0], (uint32_t) src1->ne[1], (uint32_t) src1->ne[2],
        n_rows,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { b1, bd }, n_rows);
}

// SSM_SCAN, port of the D3D12 path: one thread per (sequence, head, dim); the token loop stays inside the thread
static void ggml_opengl_ssm_scan(gl_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * s0  = dst->src[0];
    ggml_tensor * x   = dst->src[1];
    ggml_tensor * dt  = dst->src[2];
    ggml_tensor * A   = dst->src[3];
    ggml_tensor * B   = dst->src[4];
    ggml_tensor * C   = dst->src[5];
    ggml_tensor * ids = dst->src[6];

    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "ssm_scan", glsl_ssm_scan, {});

    const gl_binding b0 = ggml_opengl_bind_tensor(dev, s0);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, x);
    const gl_binding b2 = ggml_opengl_bind_tensor(dev, dt);
    const gl_binding b3 = ggml_opengl_bind_tensor(dev, A);
    const gl_binding b4 = ggml_opengl_bind_tensor(dev, B);
    const gl_binding b5 = ggml_opengl_bind_tensor(dev, C);
    const gl_binding b6 = ggml_opengl_bind_tensor(dev, ids);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);

    const uint32_t nc     = (uint32_t) s0->ne[0];
    const uint32_t nr     = (uint32_t) s0->ne[1];
    const uint32_t nh     = (uint32_t) x->ne[1];
    const uint32_t ng     = (uint32_t) B->ne[1];
    const uint32_t nt     = (uint32_t) x->ne[2];
    const uint32_t ns     = (uint32_t) x->ne[3];
    const uint32_t n_jobs = ns * nh * nr;

    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, b2.elem_offset, b3.elem_offset,
        b4.elem_offset, b5.elem_offset, b6.elem_offset, bd.elem_offset,
        (uint32_t) (s0->nb[3] / 4),
        (uint32_t) (x->nb[2] / 4), (uint32_t) (x->nb[3] / 4),
        (uint32_t) (dt->nb[1] / 4), (uint32_t) (dt->nb[2] / 4),
        (uint32_t) (B->nb[2] / 4), (uint32_t) (B->nb[3] / 4),
        (uint32_t) (C->nb[2] / 4), (uint32_t) (C->nb[3] / 4),
        nc, nr, nh, ng, nt, ns,
        (uint32_t) ggml_get_op_params_i32(dst, 0),
        (uint32_t) ggml_nelements(x),          // s_off, in elements
        (uint32_t) (A->ne[0] == 1 ? 1 : 0),    // Mamba-2 has a scalar decay per head
        n_jobs,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { b0, b1, b2, b3, b4, b5, b6, bd },
                         CEIL_DIV(n_jobs, (uint32_t) GGML_GL_WG_SIZE));
}

// CONV_2D_DW (WHCN, f32 or f16 kernel), port of the D3D12 path: one thread per destination element
static void ggml_opengl_conv_2d_dw(gl_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (knl->type == GGML_TYPE_F16) {
        defines.push_back("KNL_F16");
    }
    const bool cwhn = !ggml_is_contiguous(src);
    if (cwhn) {
        defines.push_back("CWHN");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, cwhn ? (knl->type == GGML_TYPE_F16 ? "conv_2d_dw_f16_cwhn" : "conv_2d_dw_cwhn") : (knl->type == GGML_TYPE_F16 ? "conv_2d_dw_f16" : "conv_2d_dw"),
                                                      glsl_conv_2d_dw, defines);

    const gl_binding bk   = ggml_opengl_bind_tensor(dev, knl);
    const gl_binding bs   = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd   = ggml_opengl_bind_tensor(dev, dst);
    const int32_t *  opts = (const int32_t *) dst->op_params;
    const uint32_t   ne   = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1],
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[1],
        (uint32_t) src->ne[2],
        (uint32_t) opts[0], (uint32_t) opts[1], (uint32_t) opts[2],
        (uint32_t) opts[3], (uint32_t) opts[4], (uint32_t) opts[5],
        ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bk, bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static bool ggml_opengl_unary_supported(ggml_unary_op op) {
    switch (op) {
        case GGML_UNARY_OP_ABS: case GGML_UNARY_OP_SGN: case GGML_UNARY_OP_NEG: case GGML_UNARY_OP_STEP:
        case GGML_UNARY_OP_TANH: case GGML_UNARY_OP_ELU: case GGML_UNARY_OP_RELU: case GGML_UNARY_OP_SIGMOID:
        case GGML_UNARY_OP_GELU: case GGML_UNARY_OP_GELU_QUICK: case GGML_UNARY_OP_GELU_ERF: case GGML_UNARY_OP_SILU:
        case GGML_UNARY_OP_HARDSWISH: case GGML_UNARY_OP_HARDSIGMOID: case GGML_UNARY_OP_EXP: case GGML_UNARY_OP_SOFTPLUS:
        case GGML_UNARY_OP_EXPM1: case GGML_UNARY_OP_FLOOR: case GGML_UNARY_OP_CEIL: case GGML_UNARY_OP_ROUND:
        case GGML_UNARY_OP_TRUNC: case GGML_UNARY_OP_XIELU:
            return true;
        default:
            return false;
    }
}

// GGML_OP_UNARY and the standalone element-wise ops (CLAMP, SQR, SQRT, SIN, COS, LOG): the op name is the define
static void ggml_opengl_unary(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const char *  op_define = dst->op == GGML_OP_UNARY ? ggml_unary_op_name(ggml_get_unary_op(dst)) : ggml_op_name(dst->op);
    gl_pipeline & pipeline  = ggml_opengl_get_pipeline(dev, "unary", glsl_unary, { ggml_opengl_type_define(dst->type, "TYPE"), op_define });
    const bool    clamp     = dst->op == GGML_OP_CLAMP;
    const bool    xielu     = dst->op == GGML_OP_UNARY && ggml_get_unary_op(dst) == GGML_UNARY_OP_XIELU;
    const bool    leaky     = dst->op == GGML_OP_LEAKY_RELU;
    const int     po        = xielu ? 1 : 0;   // XIELU keeps its four parameters at op_params 1..4

    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const size_t     ts = ggml_type_size(src->type);
    const uint32_t   ne = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        ne, bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[0] / ts), (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        clamp || xielu || leaky ? ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, po)) : 0u,   // clamp min / slope
        clamp || xielu ? ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, po + 1)) : 0u,   // clamp max
        xielu ? ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 3)) : 0u,
        xielu ? ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 4)) : 0u,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_repeat(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const size_t  ts       = ggml_type_size(dst->type);
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "repeat", glsl_repeat, { ts == 2 ? "ELEM16" : "ELEM32" });

    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   ne = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[0] / ts), (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (dst->nb[0] / ts), (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) src->ne[3],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], ne,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// one workgroup per state row (see gated_delta_net.comp), all tokens in one dispatch
// gate_raw != nullptr: the post weights are gate_out * sigmoid(gate_in * gate_raw) (fused chain, exp1387), dst->src[2] is not read
static void ggml_opengl_hc_post(gl_device_ctx & dev, ggml_tensor * dst, ggml_tensor * gate_raw = nullptr, float gate_in = 1.0f,
                                float gate_out = 1.0f) {
    ggml_tensor * x    = dst->src[0];
    ggml_tensor * r    = dst->src[1];
    ggml_tensor * post = gate_raw ? gate_raw : dst->src[2];
    ggml_tensor * comb = dst->src[3];

    std::vector<std::string> hc_defines = { comb ? "HAS_COMB" : "NO_COMB" };
    if (gate_raw) {
        hc_defines.push_back("GATE");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, gate_raw ? "hc_post_gate" : "hc_post", glsl_hc_post, hc_defines);

    const ggml_tensor * c     = comb ? comb : r;   // without comb the slot is unused; bind residual again
    const gl_binding    bx    = ggml_opengl_bind_tensor(dev, x);
    const gl_binding    br    = ggml_opengl_bind_tensor(dev, r);
    const gl_binding    bp    = ggml_opengl_bind_tensor(dev, post);
    const gl_binding    bc    = ggml_opengl_bind_tensor(dev, c);
    const gl_binding    bd    = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t      n_out = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        bx.elem_offset, br.elem_offset, bp.elem_offset, bc.elem_offset, bd.elem_offset,
        (uint32_t) (x->nb[1] / 4), (uint32_t) (r->nb[1] / 4), (uint32_t) (r->nb[2] / 4), (uint32_t) (post->nb[1] / 4),
        (uint32_t) (c->nb[1] / 4), (uint32_t) (c->nb[2] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        (uint32_t) x->ne[0], (uint32_t) r->ne[1], n_out, ggml_opengl_u32_from_f32(gate_in), ggml_opengl_u32_from_f32(gate_out),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bx, br, bp, bc, bd }, CEIL_DIV(n_out, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_hc_comb(gl_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * m = dst->src[0];
    ggml_tensor * s = dst->src[1];
    ggml_tensor * b = dst->src[2];

    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "hc_comb", glsl_hc_comb, {});

    const gl_binding bm       = ggml_opengl_bind_tensor(dev, m);
    const gl_binding bs       = ggml_opengl_bind_tensor(dev, s);
    const gl_binding bb       = ggml_opengl_bind_tensor(dev, b);
    const gl_binding bd       = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   n_tokens = (uint32_t) m->ne[1];

    std::vector<uint32_t> params = {
        bm.elem_offset, bs.elem_offset, bb.elem_offset, bd.elem_offset,
        (uint32_t) (m->nb[1] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        n_tokens, ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 0)), (uint32_t) ggml_get_op_params_i32(dst, 1),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bm, bs, bb, bd }, CEIL_DIV(n_tokens, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_hc_pre(gl_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * x     = dst->src[0];
    ggml_tensor * w     = dst->src[1];
    const bool    gated = ggml_get_op_params_i32(dst, 1) != 0;

    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "hc_pre", glsl_hc_pre, { gated ? "GATED" : "PLAIN" });

    const gl_binding bx    = ggml_opengl_bind_tensor(dev, x);
    const gl_binding bw    = ggml_opengl_bind_tensor(dev, w);
    const gl_binding bd    = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   n_out = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        bx.elem_offset, bw.elem_offset, bd.elem_offset,
        (uint32_t) (x->nb[1] / 4), (uint32_t) (x->nb[2] / 4), (uint32_t) (w->nb[1] / 4), (uint32_t) (w->nb[2] / 4),
        (uint32_t) (dst->nb[1] / 4),
        (uint32_t) x->ne[0], (uint32_t) x->ne[1], n_out, ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bx, bw, bd }, CEIL_DIV(n_out, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_lightning_indexer(gl_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * q = dst->src[0];
    ggml_tensor * k = dst->src[1];
    ggml_tensor * w = dst->src[2];
    ggml_tensor * m = dst->src[3];

    std::vector<std::string> defines;
    std::string name = "lightning_indexer";
    if (k->type != GGML_TYPE_F32) {
        std::string t = ggml_type_name(k->type);
        for (auto & ch : t) {
            ch = (char) toupper((unsigned char) ch);
        }
        defines.push_back("K_" + t);
        name += "_" + t;
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, name.c_str(), glsl_lightning_indexer, defines);

    const gl_binding bq    = ggml_opengl_bind_tensor(dev, q);
    const gl_binding bk    = ggml_opengl_bind_tensor(dev, k);
    const gl_binding bw    = ggml_opengl_bind_tensor(dev, w);
    const gl_binding bm    = ggml_opengl_bind_tensor(dev, m);
    const gl_binding bd    = ggml_opengl_bind_tensor(dev, dst);
    const size_t     tk    = ggml_type_size(k->type);
    const uint32_t   n_out = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        bq.elem_offset, bk.elem_offset, bw.elem_offset, bm.elem_offset, bd.elem_offset,
        (uint32_t) (q->nb[1] / 4), (uint32_t) (q->nb[2] / 4), (uint32_t) (q->nb[3] / 4),
        (uint32_t) (k->nb[2] / tk), (uint32_t) (k->nb[3] / tk),
        (uint32_t) (w->nb[1] / 4), (uint32_t) (w->nb[3] / 4),
        (uint32_t) (m->nb[1] / 2), (uint32_t) (m->nb[3] / 2),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) q->ne[0], (uint32_t) q->ne[1], (uint32_t) k->ne[2], (uint32_t) q->ne[2], (uint32_t) m->ne[3], n_out,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bq, bk, bw, bm, bd }, CEIL_DIV(n_out, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_gated_delta_net(gl_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * q = dst->src[0];
    ggml_tensor * k = dst->src[1];
    ggml_tensor * v = dst->src[2];
    ggml_tensor * g = dst->src[3];
    ggml_tensor * b = dst->src[4];
    ggml_tensor * s = dst->src[5];

    const uint32_t S_v      = (uint32_t) v->ne[0];
    const uint32_t H        = (uint32_t) v->ne[1];
    const uint32_t n_tokens = (uint32_t) v->ne[2];
    const uint32_t n_seqs   = (uint32_t) v->ne[3];
    const uint32_t K        = (uint32_t) ggml_get_op_params_i32(dst, 0);
    uint32_t       red      = 1;
    while (red < S_v) {
        red *= 2;
    }

    std::vector<std::string> defines = { "S_V=" + std::to_string(S_v), "RED=" + std::to_string(red) };
    if (g->ne[0] == S_v) {
        defines.push_back("KDA");
    }
    // exp1623: pending words to run before the new ones; with keep the state after them is the state output
    const bool replay = dst->src[6] != nullptr;
    const bool keep   = replay && ggml_get_op_params_i32(dst, 2) != 0;
    if (replay) {
        defines.push_back("REPLAY");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "gated_delta_net", glsl_gated_delta_net, defines);

    const gl_binding bq = ggml_opengl_bind_tensor(dev, q);
    const gl_binding bk = ggml_opengl_bind_tensor(dev, k);
    const gl_binding bv = ggml_opengl_bind_tensor(dev, v);
    const gl_binding bg = ggml_opengl_bind_tensor(dev, g);
    const gl_binding bb = ggml_opengl_bind_tensor(dev, b);
    const gl_binding bs = ggml_opengl_bind_tensor(dev, s);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   n_rows = n_seqs * H * S_v;

    std::vector<uint32_t> params = {
        bq.elem_offset, bk.elem_offset, bv.elem_offset, bg.elem_offset, bb.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (q->nb[1] / 4), (uint32_t) (q->nb[2] / 4), (uint32_t) (q->nb[3] / 4),
        (uint32_t) (k->nb[1] / 4), (uint32_t) (k->nb[2] / 4), (uint32_t) (k->nb[3] / 4),
        (uint32_t) (v->nb[1] / 4), (uint32_t) (v->nb[2] / 4), (uint32_t) (v->nb[3] / 4),
        (uint32_t) (g->nb[1] / 4), (uint32_t) (g->nb[2] / 4), (uint32_t) (g->nb[3] / 4),
        (uint32_t) (b->nb[1] / 4), (uint32_t) (b->nb[2] / 4), (uint32_t) (b->nb[3] / 4),
        H, n_tokens, (uint32_t) q->ne[1], (uint32_t) k->ne[1],
        (uint32_t) (v->ne[3] / q->ne[3]), (uint32_t) (v->ne[3] / k->ne[3]),
        (uint32_t) (s->nb[3] / 4), K,
        n_rows, ggml_opengl_u32_from_f32(1.0f / sqrtf((float) S_v)),
        bd.elem_offset + S_v * H * n_tokens * n_seqs, S_v * S_v * H * n_seqs,   // offset_st, st_slot_stride
    };
    std::array<gl_binding, 4> brep = {};   // pending k, v, gates + betas, number of words to replay per sequence
    if (replay) {
        for (int i = 0; i < 4; i++) {
            brep[i] = ggml_opengl_bind_tensor(dev, dst->src[6 + i]);
            params.push_back(brep[i].elem_offset);
        }
        for (int i = 6; i < 9; i++) {
            for (int d = 1; d < 4; d++) {
                params.push_back((uint32_t) (dst->src[i]->nb[d] / 4));
            }
        }
        params.push_back((uint32_t) ggml_get_op_params_i32(dst, 1));
        params.push_back(keep ? 1u : 0u);
    }
    std::vector<gl_binding> bufs = { bq, bk, bv, bg, bb, bs, bd };
    if (replay) {
        bufs.insert(bufs.end(), brep.begin(), brep.end());
    }
    ggml_opengl_dispatch(dev, pipeline, params, bufs, n_rows);
}

// RMS_NORM, and with the op name as define L2_NORM, NORM, SUM_ROWS, MEAN (all one workgroup per row).
// With w, an RMS_NORM fused with the following MUL by one f32 weight row: dst is the MUL's output.
static void ggml_opengl_rms_norm(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst, ggml_tensor * norm = nullptr,
                                 ggml_tensor * w = nullptr) {
    norm = norm ? norm : dst;   // the node that holds the op and eps
    std::vector<std::string> defines;
    if (norm->op != GGML_OP_RMS_NORM) {
        defines.push_back(ggml_op_name(norm->op));
    }
    if (w) {
        defines.push_back("MUL_W");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "rms_norm", glsl_rms_norm, defines);

    const gl_binding bs     = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd     = ggml_opengl_bind_tensor(dev, dst);
    const gl_binding bw     = w ? ggml_opengl_bind_tensor(dev, w) : bs;
    const uint32_t   n_rows = (uint32_t) ggml_nrows(src);

    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], n_rows,
        ggml_opengl_u32_from_f32(ggml_get_op_params_f32(norm, 0)),   // eps
        bw.elem_offset, (uint32_t) (src->nb[0] / 4),
    };
    // one workgroup per row
    if (w) {
        ggml_opengl_dispatch(dev, pipeline, params, { bs, bd, bw }, n_rows);
    } else {
        ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, n_rows);
    }
}

static void ggml_opengl_glu(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    std::vector<std::string> defines = { ggml_opengl_type_define(dst->type, "TYPE"),
                                         std::string("OP_") + ggml_glu_op_name(ggml_get_glu_op(dst)) };
    if (!src1) {
        defines.push_back("NO_SPLIT");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "glu", glsl_glu, defines);

    const gl_binding    b0 = ggml_opengl_bind_tensor(dev, src0);
    const ggml_tensor * s1 = src1 ? src1 : src0;
    // NO_SPLIT reads only src0; bind it again in the unused slot
    const gl_binding    b1 = ggml_opengl_bind_tensor(dev, s1);
    const gl_binding    bd = ggml_opengl_bind_tensor(dev, dst);
    const size_t        ts = ggml_type_size(dst->type);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[1] / ts), (uint32_t) (src0->nb[2] / ts), (uint32_t) (src0->nb[3] / ts),
        (uint32_t) (s1->nb[1] / ts), (uint32_t) (s1->nb[2] / ts), (uint32_t) (s1->nb[3] / ts),
        (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        ne, (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) ((int32_t *) dst->op_params)[1],                  // swapped
        ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 2)),   // alpha
        ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 3)),   // limit
    };
    ggml_opengl_dispatch(dev, pipeline, params, { b0, b1, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

// f32 rows quantized into a q4_0 / q4_1 / q5_0 / q5_1 / q8_0 dst (quantized KV cache); two dispatches by dst row
// parity, so no two threads write the same word (set_rows_q.comp)
static void ggml_opengl_set_rows_q(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst) {
    std::vector<std::string> defines = { ggml_opengl_type_define(dst->type, "QT") };
    if (!idx) {
        defines.push_back("IDENT");   // CPY: row i goes to row i, idx unused
    } else if (idx->type == GGML_TYPE_I64) {
        defines.push_back("I64_IDX");
    }
    if (src->type == GGML_TYPE_F16) {
        defines.push_back("SRC_F16");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, idx ? "set_rows_q" : "set_rows_q_cpy", glsl_set_rows_q, defines);

    const gl_binding bs     = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bi     = ggml_opengl_bind_tensor(dev, idx ? idx : src);
    const gl_binding bd     = ggml_opengl_bind_tensor(dev, dst);
    const size_t     ts     = ggml_type_size(src->type);
    const size_t     ti     = idx ? ggml_type_size(idx->type) : 4;
    const size_t     td     = ggml_type_size(dst->type);
    const uint32_t   n_rows = (uint32_t) (src->ne[1] * src->ne[2] * src->ne[3]);

    std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        idx ? (uint32_t) (idx->nb[0] / ti) : 0u, idx ? (uint32_t) (idx->nb[1] / ti) : 0u, idx ? (uint32_t) (idx->nb[2] / ti) : 0u,
        (uint32_t) (dst->nb[1] / td), (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) src->ne[3],
        idx ? (uint32_t) idx->ne[1] : 1u, idx ? (uint32_t) idx->ne[2] : 1u, 0,
    };
    for (uint32_t parity = 0; parity < 2; parity++) {
        params.back() = parity;
        ggml_opengl_dispatch(dev, pipeline, params, { bs, bi, bd }, CEIL_DIV(n_rows, (uint32_t) GGML_GL_WG_SIZE));
    }
}

static void ggml_opengl_set_rows(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst) {
    if (ggml_is_empty(src) || ggml_is_empty(idx)) {
        return;
    }
    if (ggml_is_quantized(dst->type)) {
        ggml_opengl_set_rows_q(dev, src, idx, dst);
        return;
    }
    std::vector<std::string> defines = { ggml_opengl_type_define(dst->type, "DST") };
    if (idx->type == GGML_TYPE_I64) {
        defines.push_back("I64_IDX");
    }
    if (src->type == GGML_TYPE_F16) {
        defines.push_back("SRC_F16");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "set_rows", glsl_set_rows, defines);

    const gl_binding bs = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bi = ggml_opengl_bind_tensor(dev, idx);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const size_t     ts = ggml_type_size(src->type);
    const size_t     ti = ggml_type_size(idx->type);
    const size_t     td = ggml_type_size(dst->type);
    const uint32_t   ne = (uint32_t) ggml_nelements(src);

    std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (idx->nb[0] / ti), (uint32_t) (idx->nb[1] / ti), (uint32_t) (idx->nb[2] / ti),
        (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) src->ne[3],
        (uint32_t) idx->ne[1], (uint32_t) idx->ne[2],
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bi, bd }, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_soft_max(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * src2, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (src1) {
        defines.push_back("HAS_MASK");
        defines.push_back(src1->type == GGML_TYPE_F16 ? "MASK_F16" : "MASK_F32");
    }
    if (src2) {
        defines.push_back("HAS_SINK");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "soft_max", glsl_soft_max, defines);

    // a missing mask or sink tensor: src0 is bound in its slot and never read
    const gl_binding b0 = ggml_opengl_bind_tensor(dev, src0);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, src1 ? src1 : src0);
    const gl_binding b2 = ggml_opengl_bind_tensor(dev, src2 ? src2 : src0);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const size_t     t1 = src1 ? ggml_type_size(src1->type) : 4;

    const float    max_bias    = ggml_get_op_params_f32(dst, 1);
    const float    n_head_log2 = (float) (1u << (uint32_t) floor(log2((double) src0->ne[2])));
    const float    m0          = powf(2.0f, -(max_bias) / n_head_log2);
    const float    m1          = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
    const uint32_t n_rows      = (uint32_t) ggml_nrows(dst);

    std::vector<uint32_t> params = {
        b0.elem_offset, src1 ? b1.elem_offset : 0u, src2 ? b2.elem_offset : 0u, bd.elem_offset,
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src0->nb[3] / 4),
        src1 ? (uint32_t) (src1->nb[1] / t1) : 0u, src1 ? (uint32_t) (src1->nb[2] / t1) : 0u, src1 ? (uint32_t) (src1->nb[3] / t1) : 0u,
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2],
        src1 ? (uint32_t) src1->ne[2] : 1u, src1 ? (uint32_t) src1->ne[3] : 1u,
        ggml_opengl_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
        ggml_opengl_u32_from_f32(max_bias), ggml_opengl_u32_from_f32(n_head_log2),
        ggml_opengl_u32_from_f32(m0), ggml_opengl_u32_from_f32(m1),
        n_rows,
    };
    // one workgroup per row
    ggml_opengl_dispatch(dev, pipeline, params, { b0, b1, b2, bd }, n_rows);
}

static void ggml_opengl_rope(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * src2, ggml_tensor * dst) {
    std::vector<std::string> defines = { ggml_opengl_type_define(dst->type, "TYPE") };
    if (src2) {
        defines.push_back("FF_FUNC");
    }
    if (dst->op == GGML_OP_ROPE_BACK) {
        defines.push_back("BACKWARD");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "rope", glsl_rope, defines);

    const gl_binding b0 = ggml_opengl_bind_tensor(dev, src0);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, src1);
    // no frequency factors: src1 is bound in their slot and never read
    const gl_binding b2 = ggml_opengl_bind_tensor(dev, src2 ? src2 : src1);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const size_t     ts = ggml_type_size(src0->type);

    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const int n_offs     = ((int32_t *) dst->op_params)[15];
    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (int32_t *) dst->op_params + 5,  sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params + 6,  sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params + 7,  sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params + 8,  sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params + 9,  sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    int sections[4];
    memcpy(sections, (int32_t *) dst->op_params + 11, 4 * sizeof(int));
    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(dst), corr_dims);

    const uint32_t n_threads = (uint32_t) (ggml_nelements(src0) / 2);
    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, src2 ? b2.elem_offset : 0u, bd.elem_offset,
        (uint32_t) (src0->nb[1] / ts), (uint32_t) (src0->nb[2] / ts), (uint32_t) (src0->nb[3] / ts),
        (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        n_threads, (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2],
        (uint32_t) n_dims, (uint32_t) mode,
        ggml_opengl_u32_from_f32(theta_scale), ggml_opengl_u32_from_f32(attn_factor),
        ggml_opengl_u32_from_f32(freq_scale), ggml_opengl_u32_from_f32(ext_factor),
        ggml_opengl_u32_from_f32(corr_dims[0]), ggml_opengl_u32_from_f32(corr_dims[1]),
        (uint32_t) sections[0], (uint32_t) sections[1], (uint32_t) sections[2], (uint32_t) sections[3],
        (uint32_t) n_offs,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { b0, b1, b2, bd }, CEIL_DIV(n_threads, (uint32_t) GGML_GL_WG_SIZE));
}

// FLASH_ATTN_EXT in two passes (block results, then combine); see flash_attn.comp. Port of the D3D11 encoder
// without its work-per-submit chunking: rows are split only by the size of the block results buffer.
static void ggml_opengl_flash_attn_ext(gl_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * q     = dst->src[0];
    ggml_tensor * k     = dst->src[1];
    ggml_tensor * v     = dst->src[2];
    ggml_tensor * mask  = dst->src[3];
    ggml_tensor * sinks = dst->src[4];
    ggml_tensor * rows  = dst->src[5];   // ggml_flash_attn_ext_rows: K/V row list per q slice

    float       scale         = ggml_get_op_params_f32(dst, 0);
    const float max_bias      = ggml_get_op_params_f32(dst, 1);
    const float logit_softcap = ggml_get_op_params_f32(dst, 2);
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    std::vector<std::string> defines = {
        "DK=" + std::to_string(k->ne[0]), "DV=" + std::to_string(v->ne[0]),
        ggml_opengl_type_define(k->type, "K"), ggml_opengl_type_define(v->type, "V"),
    };
    if (mask) {
        defines.push_back("HAS_MASK");
    }
    if (sinks) {
        defines.push_back("HAS_SINKS");
    }
    if (logit_softcap != 0.0f) {
        defines.push_back("SOFTCAP");
    }
    if (rows) {
        defines.push_back("KV_ROWS");
    }
    // pass 1 runs a workgroup per row and block of WG_SIZE KV entries: a thread per row with DV/4 vec4
    // accumulators each was wrong at head size >= 128 on the AMD GL compiler (exp27) or crashed it (exp28-exp30)
    const uint32_t blk = GGML_GL_WG_SIZE;
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "flash_attn", glsl_flash_attn, defines);
    // prompts: 4 query rows of one head per workgroup share each K / V load (MQ4 in flash_attn.comp)
    const uint32_t n_q_rows = (uint32_t) q->ne[1];
    // head sizes below 40 (not in the test-backend-ops FA list) stay on the one-row pass: the MQ4 pass at DK = DV = 32
    // makes the MTT S80 driver abort the process at dispatch ("LLVM ERROR: barrierOp in dynamic branch", exp1309/exp1310)
    const bool     mq4      = n_q_rows >= 4 && n_q_rows % 4 == 0 && k->ne[0] >= 40 && v->ne[0] >= 40 && k->ne[0] <= 256 && v->ne[0] <= 256;
    std::vector<std::string> mq4_defines = defines;
    mq4_defines.push_back("MQ4");
    gl_pipeline * pipeline_mq4 = mq4 ? &ggml_opengl_get_pipeline(dev, "flash_attn", glsl_flash_attn, mq4_defines) : nullptr;

    std::vector<std::string> combine_defines = { "DV=" + std::to_string(v->ne[0]), "COMBINE" };
    if (sinks) {
        combine_defines.push_back("HAS_SINKS");
    }
    // exp1387: pass 2 with a thread per (row, vec4 of the output row); GGML_OPENGL_FA_COMBINE_PAR=0 = one thread per row
    static const char * par_env = getenv("GGML_OPENGL_FA_COMBINE_PAR");
    const bool          combine_par = par_env ? atoi(par_env) != 0 : true;
    if (combine_par) {
        combine_defines.push_back("COMBINE_PAR");
    }
    gl_pipeline & combine = ggml_opengl_get_pipeline(dev, "flash_attn", glsl_flash_attn, combine_defines);

    // a missing mask or sinks tensor: q is bound in its slot and never read
    const gl_binding bq = ggml_opengl_bind_tensor(dev, q);
    const gl_binding bk = ggml_opengl_bind_tensor(dev, k);
    const gl_binding bv = ggml_opengl_bind_tensor(dev, v);
    const gl_binding bm = ggml_opengl_bind_tensor(dev, mask ? mask : q);
    const gl_binding bs = ggml_opengl_bind_tensor(dev, sinks ? sinks : q);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const gl_binding br = rows ? ggml_opengl_bind_tensor(dev, rows) : gl_binding{};
    const size_t     tk = ggml_type_size(k->type);
    const size_t     tv = ggml_type_size(v->type);

    const uint32_t n_head      = (uint32_t) q->ne[2];
    const float    n_head_log2 = (float) (1u << (uint32_t) floor(log2((double) n_head)));
    const float    m0          = powf(2.0f, -(max_bias) / n_head_log2);
    const float    m1          = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
    const uint32_t n_kv        = (uint32_t) (rows ? rows->ne[0] : k->ne[1]);   // mask columns
    const uint32_t n_blocks    = CEIL_DIV(n_kv, blk);

    std::vector<uint32_t> params = {
        bq.elem_offset, bk.elem_offset, bv.elem_offset, mask ? bm.elem_offset : 0u, sinks ? bs.elem_offset : 0u, bd.elem_offset,
        (uint32_t) (q->nb[1] / 4), (uint32_t) (q->nb[2] / 4), (uint32_t) (q->nb[3] / 4),
        (uint32_t) (k->nb[1] / tk), (uint32_t) (k->nb[2] / tk), (uint32_t) (k->nb[3] / tk),
        (uint32_t) (v->nb[1] / tv), (uint32_t) (v->nb[2] / tv), (uint32_t) (v->nb[3] / tv),
        mask ? (uint32_t) (mask->nb[1] / 2) : 0u, mask ? (uint32_t) (mask->nb[2] / 2) : 0u, mask ? (uint32_t) (mask->nb[3] / 2) : 0u,
        mask ? (uint32_t) mask->ne[2] : 1u, mask ? (uint32_t) mask->ne[3] : 1u,
        (uint32_t) q->ne[1], n_head, n_kv,
        (uint32_t) (q->ne[2] / k->ne[2]), (uint32_t) (q->ne[3] / k->ne[3]),
        (uint32_t) (q->ne[2] / v->ne[2]), (uint32_t) (q->ne[3] / v->ne[3]),
        ggml_opengl_u32_from_f32(scale), ggml_opengl_u32_from_f32(max_bias), ggml_opengl_u32_from_f32(logit_softcap),
        ggml_opengl_u32_from_f32(n_head_log2), ggml_opengl_u32_from_f32(m0), ggml_opengl_u32_from_f32(m1),
        rows ? br.elem_offset : 0u, rows ? (uint32_t) (rows->nb[1] / sizeof(int32_t)) : 0u,
        blk, n_blocks, 0, 0,   // blk_size, n_blocks, row0, n_rows
    };
    const size_t row0_idx = params.size() - 2;

    const uint64_t n_rows    = (uint64_t) ggml_nrows(dst);   // dst is [DV, n_head, n_q, n_batch]
    const uint64_t row_bytes = (uint64_t) n_blocks * (uint64_t) (v->ne[0] + 1) * sizeof(float);
    uint64_t       tmp_rows  = std::max<uint64_t>(1, GGML_GL_FLASH_ATTN_TMP_MAX / row_bytes);
    // MQ4 groups must not cross a dispatch: rows are split in multiples of 4 heads' rows
    const uint64_t mq4_span  = 4ull * n_head;
    const bool     use_mq4   = mq4 && tmp_rows >= mq4_span;
    if (use_mq4) {
        tmp_rows -= tmp_rows % mq4_span;
    }
    const size_t   tmp_need  = (size_t) (std::min(tmp_rows, n_rows) * row_bytes);
    if (dev.fa_tmp_size < tmp_need) {
        // GL keeps a deleted buffer alive until the dispatches that use it are done
        if (dev.fa_tmp) {
            p_glDeleteBuffers(1, &dev.fa_tmp);
            dev.cur_bind.clear();
        }
        size_t size = 1ull << 20;
        while (size < tmp_need) {
            size *= 2;
        }
        p_glGenBuffers(1, &dev.fa_tmp);
        p_glBindBuffer(E_COPY_WRITE_BUFFER, dev.fa_tmp);
        p_glBufferData(E_COPY_WRITE_BUFFER, (ptrdiff_t) size, nullptr, E_DYNAMIC_COPY);
        dev.fa_tmp_size = size;
    }
    const gl_binding bt = { dev.fa_tmp, 0, dev.fa_tmp_size, 0 };
    std::vector<gl_binding> binds = { bq, bk, bv, bm, bs, bd, bt };
    if (rows) {
        binds.push_back(br);
    }

    for (uint64_t row0 = 0, n = 0; row0 < n_rows; row0 += n) {
        n = std::min(n_rows - row0, tmp_rows);
        params[row0_idx]     = (uint32_t) row0;
        params[row0_idx + 1] = (uint32_t) n;
        if (use_mq4) {
            ggml_opengl_dispatch(dev, *pipeline_mq4, params, binds, (uint32_t) (n / 4) * n_blocks);
        } else {
            ggml_opengl_dispatch(dev, pipeline, params, binds, (uint32_t) n * n_blocks);
        }
        ggml_opengl_dispatch(dev, combine, params, { bq, bk, bv, bm, bs, bd, bt },
                             CEIL_DIV((uint32_t) n * (combine_par ? (uint32_t) (v->ne[0] / 4) : 1u), (uint32_t) GGML_GL_WG_SIZE));
    }
}

// GET_ROWS of a quantized source: the dequant paths of the matrix-vector kernel, TPR threads per row
static void ggml_opengl_get_rows_quant(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst, bool cpyq) {
    const uint32_t tpr      = 16;
    std::vector<std::string> defs = { ggml_opengl_type_define(src->type, "SRC0"), "TPR=" + std::to_string(tpr) };
    if (cpyq) {
        defs.push_back("CPYQ");
    }
    gl_pipeline &  pipeline = ggml_opengl_get_pipeline(dev, cpyq ? "get_rows_q_cpy" : "get_rows_q", glsl_get_rows_q, defs);

    const gl_binding bs     = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bi     = ggml_opengl_bind_tensor(dev, cpyq ? dst : idx);
    const gl_binding bd     = ggml_opengl_bind_tensor(dev, dst);
    const size_t     ts     = ggml_type_size(src->type);
    const size_t     td     = ggml_type_size(dst->type);
    const uint32_t   n_rows = (uint32_t) ggml_nrows(dst);

    std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        cpyq ? 0u : (uint32_t) (idx->nb[0] / 4), cpyq ? 0u : (uint32_t) (idx->nb[1] / 4), cpyq ? 0u : (uint32_t) (idx->nb[2] / 4),
        (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        (uint32_t) dst->ne[0], (uint32_t) (cpyq ? src->ne[1] : idx->ne[0]), (uint32_t) (cpyq ? src->ne[2] : idx->ne[1]), n_rows,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bi, bd }, CEIL_DIV(n_rows * tpr, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_get_rows(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst) {
    if (ggml_is_quantized(src->type)) {
        ggml_opengl_get_rows_quant(dev, src, idx, dst, false);
        return;
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "get_rows", glsl_get_rows, { ggml_opengl_type_define(src->type, "SRC") });

    const gl_binding bs      = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bi      = ggml_opengl_bind_tensor(dev, idx);
    const gl_binding bd      = ggml_opengl_bind_tensor(dev, dst);
    const size_t     ts      = ggml_type_size(src->type);
    const size_t     td      = ggml_type_size(dst->type);
    const uint32_t   n_units = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (idx->nb[0] / 4), (uint32_t) (idx->nb[1] / 4), (uint32_t) (idx->nb[2] / 4),
        (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        (uint32_t) dst->ne[0], (uint32_t) idx->ne[0], (uint32_t) idx->ne[1], n_units,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bi, bd }, CEIL_DIV(n_units, (uint32_t) GGML_GL_WG_SIZE));
}

// dst = src0 * src1 with a TILE_M x 32 tile of dst per workgroup; see mul_mat_tiled.comp
static void ggml_opengl_mul_mat_tiled(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    std::vector<std::string> defines = { ggml_opengl_type_define(src0->type, "SRC0") };
    if (src1->type == GGML_TYPE_F16) {
        defines.push_back("SRC1_F16");
    }
    if (src0->ne[0] % 32 != 0) {
        defines.push_back("K_TAIL");   // exp686: last K tile guarded (F32 / F16 weights only, see ggml_opengl_mul_mat_use_tiled_tail)
    }
    if (dev.tile_m != 64) {
        defines.push_back("TILE_M=" + std::to_string(dev.tile_m));
    }
    // a short batch keeps the narrow tile: half of a wide one would stay empty
    const uint32_t tile_n = dst->ne[1] > 32 ? dev.tile_n : 32u;
    if (tile_n != 32) {
        defines.push_back("TILE_N=" + std::to_string(tile_n));
    }
    if (dev.q5k_stage && src0->type == GGML_TYPE_Q5_K) {
        defines.push_back("Q5K_STAGE");
    }
    if (dev.q3k_stage && src0->type == GGML_TYPE_Q3_K) {
        defines.push_back("Q3K_STAGE");
    }

    const gl_binding b0 = ggml_opengl_bind_tensor(dev, src0);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, src1);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const size_t     t0 = ggml_type_size(src0->type);
    const size_t     t1 = ggml_type_size(src1->type);

    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) src0->ne[0],
        (uint32_t) (src0->nb[1] / t0), (uint32_t) (src0->nb[2] / t0), (uint32_t) (src0->nb[3] / t0),
        (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        (uint32_t) dst->ne[2], (uint32_t) (src1->ne[2] / src0->ne[2]), (uint32_t) (src1->ne[3] / src0->ne[3]),
        (uint32_t) (dst->ne[2] * dst->ne[3]),
    };
    // tile sizes must match TILE_M and TILE_N in mul_mat_tiled.comp
    const uint32_t tiles_m = CEIL_DIV((uint32_t) dst->ne[0], dev.tile_m);
    const uint32_t tiles_n = CEIL_DIV((uint32_t) dst->ne[1], tile_n);
    const uint32_t batches = (uint32_t) (dst->ne[2] * dst->ne[3]);
    if (dev.tiled_ksplit == 0) {
        gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "mul_mat_tiled", glsl_mul_mat_tiled, defines);
        ggml_opengl_dispatch(dev, pipeline, params, { b1, b0, bd }, tiles_m * tiles_n * batches);
        return;
    }
    // no loop around barriers (MTT S80): one dispatch per tiled_ksplit tiles of k, single tiles for the rest; the
    // passes after the first add to dst
    const uint32_t k = (uint32_t) src0->ne[0];
    defines.push_back("KSPLIT");
    for (uint32_t k0 = 0; k0 < k;) {
        const uint32_t steps = k - k0 >= dev.tiled_ksplit * 32 ? dev.tiled_ksplit : 1;
        std::vector<std::string> d = defines;
        d.push_back("K_STEPS=" + std::to_string(steps));
        gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "mul_mat_tiled", glsl_mul_mat_tiled, d);
        std::vector<uint32_t> p = params;
        p.push_back(k0);
        ggml_opengl_dispatch(dev, pipeline, p, { b1, b0, bd }, tiles_m * tiles_n * batches);
        k0 += steps * 32;
    }
}

// long prompts go to the tiled kernel; it needs k in whole tiles of 32
static bool ggml_opengl_mul_mat_use_tiled(const gl_device_ctx & dev, const ggml_tensor * src0, const ggml_tensor * dst) {
    const uint32_t t_cols = (uint32_t) src0->type < (uint32_t) GGML_TYPE_COUNT ? dev.tiled_type_cols[src0->type] : 0;
    const uint32_t gate   = t_cols != 0 ? t_cols : dev.tiled_min_cols;
    return gate != 0 && (uint32_t) dst->ne[1] >= gate && src0->ne[0] % 32 == 0;
}

// exp686: float weights whose K is not a multiple of 32 (K % 4 != 0 by default, every K with GGML_OPENGL_TILED_TAIL=2) and enough columns for the tiled kernel
static bool ggml_opengl_mul_mat_use_tiled_tail(const gl_device_ctx & dev, const ggml_tensor * src0, const ggml_tensor * dst) {
    static const char * env = getenv("GGML_OPENGL_TILED_TAIL");
    const int mode = env ? atoi(env) : 1;
    if (mode == 0 || src0->ne[0] % 32 == 0 || (mode == 1 && src0->ne[0] % 4 == 0)) {
        return false;
    }
    const uint32_t t_cols = (uint32_t) src0->type < (uint32_t) GGML_TYPE_COUNT ? dev.tiled_type_cols[src0->type] : 0;
    const uint32_t gate   = t_cols != 0 ? t_cols : dev.tiled_min_cols;
    return gate != 0 && (uint32_t) dst->ne[1] >= gate && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
}

// with bias: MUL_MAT fused with the following ADD of one f32 row (mat-vec path only); dst is the ADD's output
static void ggml_opengl_mul_mat(gl_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst,
                                ggml_tensor * bias = nullptr) {
    const bool quant = ggml_is_quantized(src0->type);
    if (!bias && ggml_opengl_mul_mat_use_tiled_tail(dev, src0, dst)) {
        ggml_opengl_mul_mat_tiled(dev, src0, src1, dst);
        return;
    }
    if (ggml_opengl_mul_mat_use_tiled(dev, src0, dst)) {
        GGML_ASSERT(!bias);
        ggml_opengl_mul_mat_tiled(dev, src0, src1, dst);
        return;
    }
    // threads per row: one unit (4 floats or one 32-wide block) per thread, power of two, at most WG_SIZE
    const uint32_t units = (uint32_t) (quant ? src0->ne[0] / 32 : src0->ne[0] / 4);
    uint32_t       tpr   = 1;
    while (tpr < units && tpr < dev.max_tpr) {
        tpr *= 2;
    }
    std::vector<std::string> defines = { ggml_opengl_type_define(src0->type, "SRC0"), "TPR=" + std::to_string(tpr) };
    if (src1->type == GGML_TYPE_F16) {
        defines.push_back("SRC1_F16");
    }
    if (bias) {
        defines.push_back("ADD_BIAS");
    }
    if (dst->ne[1] == 1) {
        defines.push_back("MAX_COLS=1");
    }
    // 5..8 columns in one dispatch: src0 is read once instead of once per group of 4 (exp351)
    const uint32_t mv_step = dst->ne[1] > 4 && dev.mv_cols == 8 ? 8 : 4;
    if (mv_step == 8) {
        defines.push_back("MAX_COLS=8");
    }
    bool split = false;
    // single column, F32 src1 read as vec4s: needs 16-byte aligned columns (Q4_0 / Q8_0 / Q4_K / Q5_K / Q6_K src0 only)
    // exp355: 2..15 columns of Q4_0 / Q8_0 take the same word-window kernel with MAX_COLS = 4 accumulators
    const bool one_col_type = dst->ne[1] == 1 && (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q8_0 ||
         src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K);
    const bool multi_type   = dev.mv_multi && dst->ne[1] > 1 && mv_step == 4 && (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q8_0);
    if ((one_col_type || multi_type) && src1->type == GGML_TYPE_F32 &&
        src0->ne[0] % 32 == 0 && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 && src1->nb[3] % 16 == 0) {
        const gl_binding b1a = ggml_opengl_bind_tensor(dev, src1);
        if (b1a.offset % 16 == 0 && b1a.elem_offset % 4 == 0) {
            defines.push_back("ONE_COL");
            split = dev.mv_split && one_col_type && src0->type != GGML_TYPE_Q8_0;
        }
    }
    // exp1549 (DX12 exp1536): the blocks of a row split over split_s groups of 128 threads, split_m rows per thread that share the src1 values
    const uint32_t split_m = dst->ne[0] <= 2048 ? 1 : 2;
    if (split) {
        defines.push_back(dst->ne[0] <= 2048 ? "SPLIT_S=4" : "SPLIT_S=2");
        defines.push_back("SPLIT_M=" + std::to_string(split_m));
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "mul_mat_vec", glsl_mul_mat_vec, defines);

    const gl_binding b0 = ggml_opengl_bind_tensor(dev, src0);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, src1);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const gl_binding bb = bias ? ggml_opengl_bind_tensor(dev, bias) : bd;
    const size_t     t0 = ggml_type_size(src0->type);   // block size in bytes for quant types
    const size_t     t1 = ggml_type_size(src1->type);

    std::vector<uint32_t> params = {
        b1.elem_offset, (uint32_t) dst->ne[1], (uint32_t) src0->ne[0],
        (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        (uint32_t) src0->ne[2], (uint32_t) src0->ne[3],
        (uint32_t) (src1->ne[2] / src0->ne[2]), (uint32_t) (src1->ne[3] / src0->ne[3]),
        0,   // col0, set per chunk below
        b0.elem_offset, bd.elem_offset, (uint32_t) dst->ne[0],
        (uint32_t) (src0->nb[1] / t0), (uint32_t) (src0->nb[2] / t0), (uint32_t) (src0->nb[3] / t0),
    };
    if (bias) {
        params.push_back(bb.elem_offset);
    }
    const size_t   col0_idx = 10;
    const uint32_t total_wg = CEIL_DIV((uint32_t) dst->ne[0], split ? 16 * split_m : GGML_GL_WG_SIZE / tpr) * (uint32_t) (dst->ne[2] * dst->ne[3]);
    // columns are processed mv_step (4 or 8, MAX_COLS in mul_mat_vec.comp) at a time; every chunk re-reads src0
    for (uint32_t col0 = 0; col0 < (uint32_t) dst->ne[1]; col0 += mv_step) {
        params[col0_idx] = col0;
        if (bias) {
            ggml_opengl_dispatch(dev, pipeline, params, { b1, b0, bd, bb }, total_wg);
        } else {
            ggml_opengl_dispatch(dev, pipeline, params, { b1, b0, bd }, total_wg);
        }
    }
}

// MUL_MAT_ID: the matrix-vector kernel with MMID, one (id slot, token) pair per group of workgroups
// mul_mat_id for long prompts (port of the D3D11 plan): group the (token, slot) pairs by expert, then one tiled
// product per expert tile, as mm_ids_helper + mmq in the CUDA backend. Returns false when not eligible.
static bool ggml_opengl_mul_mat_id_tiled(gl_device_ctx & dev, ggml_tensor * as, ggml_tensor * src1, ggml_tensor * ids,
                                         ggml_tensor * dst) {
    const uint32_t n_used    = (uint32_t) ids->ne[0];
    const uint32_t n_tokens  = (uint32_t) ids->ne[1];
    const uint32_t n_experts = (uint32_t) as->ne[2];
    // MAX_EXPERTS in mul_mat_id_prep.comp
    if (dev.tiled_mmid_min_cols == 0 || dev.tiled_ksplit != 0 || n_tokens < dev.tiled_mmid_min_cols || n_experts > 1024 || as->ne[3] != 1 ||
        as->ne[0] % 32 != 0 || src1->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    const uint32_t n_pairs   = n_used * n_tokens;
    const uint32_t max_tiles = CEIL_DIV(n_pairs, 32u) + std::min(n_experts + 1, n_pairs);
    const uint32_t list_base = 1 + 3 * max_tiles;
    const size_t   need      = (size_t) (list_base + n_pairs) * 4;
    if (dev.mmid_scratch_size < need) {
        // GL keeps a deleted buffer alive until the dispatches that use it are done
        if (dev.mmid_scratch) {
            p_glDeleteBuffers(1, &dev.mmid_scratch);
            dev.cur_bind.clear();
        }
        size_t size = 1ull << 16;
        while (size < need) {
            size *= 2;
        }
        p_glGenBuffers(1, &dev.mmid_scratch);
        p_glBindBuffer(E_COPY_WRITE_BUFFER, dev.mmid_scratch);
        p_glBufferData(E_COPY_WRITE_BUFFER, (ptrdiff_t) size, nullptr, E_DYNAMIC_COPY);
        dev.mmid_scratch_size = size;
    }
    const gl_binding bs = { dev.mmid_scratch, 0, dev.mmid_scratch_size, 0 };

    const gl_binding bi   = ggml_opengl_bind_tensor(dev, ids);
    gl_pipeline &    prep = ggml_opengl_get_pipeline(dev, "mul_mat_id_prep", glsl_mul_mat_id_prep, {});
    ggml_opengl_dispatch(dev, prep, { bi.elem_offset, (uint32_t) (ids->nb[1] / 4), n_used, n_tokens, n_experts, list_base },
                         { bi, bs }, 1);

    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "mul_mat_tiled", glsl_mul_mat_tiled,
                                                      dev.tile_m != 64 ? std::vector<std::string>{ ggml_opengl_type_define(as->type, "SRC0"), "MMID", "TILE_M=" + std::to_string(dev.tile_m) }
                                                                                : std::vector<std::string>{ ggml_opengl_type_define(as->type, "SRC0"), "MMID" });
    const gl_binding b0 = ggml_opengl_bind_tensor(dev, as);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, src1);
    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const size_t     t0 = ggml_type_size(as->type);

    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) dst->ne[0], 0u, (uint32_t) as->ne[0],
        (uint32_t) (as->nb[1] / t0), (uint32_t) (as->nb[2] / t0), 0u,
        (uint32_t) (src1->nb[1] / 4), (uint32_t) (src1->nb[2] / 4), 0u,
        1u, 1u, 1u, 1u,
        n_used, (uint32_t) src1->ne[1], (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), list_base,
    };
    // TILE_M in mul_mat_tiled.comp; workgroups past the real tile count do nothing
    const uint32_t tiles_m = CEIL_DIV((uint32_t) dst->ne[0], dev.tile_m);
    ggml_opengl_dispatch(dev, pipeline, params, { b1, b0, bd, bs }, tiles_m * max_tiles);
    return true;
}

static void ggml_opengl_mul_mat_id(gl_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor *  as    = dst->src[0];
    ggml_tensor *  src1  = dst->src[1];
    ggml_tensor *  ids   = dst->src[2];
    if (ggml_opengl_mul_mat_id_tiled(dev, as, src1, ids, dst)) {
        return;
    }
    const bool     quant = ggml_is_quantized(as->type);
    const uint32_t units = (uint32_t) (quant ? as->ne[0] / 32 : as->ne[0] / 4);
    uint32_t       tpr   = 1;
    while (tpr < units && tpr < dev.max_tpr) {
        tpr *= 2;
    }
    std::vector<std::string> defines = { ggml_opengl_type_define(as->type, "SRC0"), "TPR=" + std::to_string(tpr), "MMID" };
    const gl_binding b0 = ggml_opengl_bind_tensor(dev, as);
    const gl_binding b1 = ggml_opengl_bind_tensor(dev, src1);
    // exp1680: every workgroup has one column, so the one-column kernels fit; same conditions as in ggml_opengl_mul_mat.
    // GGML_OPENGL_MMID_FAST=1/0 forces it on/off; on by default where it was measured (Intel, Moore Threads)
    static const char * fast_env = ggml_opengl_getenv("MMID_FAST");
    const bool fast = fast_env ? atoi(fast_env) != 0 : (dev.desc.find("Intel") != std::string::npos || dev.desc.find("Moore Threads") != std::string::npos);
    if (fast && (as->type == GGML_TYPE_Q4_0 || as->type == GGML_TYPE_Q8_0 || as->type == GGML_TYPE_Q4_K || as->type == GGML_TYPE_Q5_K || as->type == GGML_TYPE_Q6_K) &&
        src1->type == GGML_TYPE_F32 && as->ne[0] % 32 == 0 && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 && b1.offset % 16 == 0 && b1.elem_offset % 4 == 0) {
        defines.push_back("ONE_COL");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "mul_mat_vec", glsl_mul_mat_vec, defines);

    const gl_binding bd = ggml_opengl_bind_tensor(dev, dst);
    const gl_binding bi = ggml_opengl_bind_tensor(dev, ids);
    const size_t     t0 = ggml_type_size(as->type);
    const size_t     t1 = ggml_type_size(src1->type);

    std::vector<uint32_t> params = {
        b1.elem_offset, 1, (uint32_t) as->ne[0],
        (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        1, 1, 1, 1, 0,
        b0.elem_offset, bd.elem_offset, (uint32_t) as->ne[1],
        (uint32_t) (as->nb[1] / t0), (uint32_t) (as->nb[2] / t0), (uint32_t) (as->nb[3] / t0),
        bi.elem_offset, (uint32_t) (ids->nb[1] / 4), (uint32_t) ids->ne[0], (uint32_t) ids->ne[1],
        (uint32_t) src1->ne[1], (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
    };
    const uint32_t total_wg = CEIL_DIV((uint32_t) as->ne[1], GGML_GL_WG_SIZE / tpr) * (uint32_t) (ids->ne[0] * ids->ne[1]);
    ggml_opengl_dispatch(dev, pipeline, params, { b1, b0, bd, bi }, total_wg);
}

// ARGSORT and TOP_K: rows up to 1024 one workgroup per row (rank kernel), longer rows a bitonic network
static void ggml_opengl_argsort(gl_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const bool desc = dst->op == GGML_OP_TOP_K || (ggml_sort_order) ggml_get_op_params_i32(dst, 0) == GGML_SORT_ORDER_DESC;
    std::vector<std::string> defines;
    if (desc) {
        defines.push_back("SORT_DESC");
    }
    const gl_binding bs     = ggml_opengl_bind_tensor(dev, src);
    const gl_binding bd     = ggml_opengl_bind_tensor(dev, dst);
    const uint32_t   n_rows = (uint32_t) ggml_nrows(src);

    if (src->ne[0] > 1024) {
        // the index array is sorted in dst (ARGSORT) or in a scratch buffer from which the first k indices of
        // every row are then copied to dst (TOP_K)
        const bool     topk = dst->op == GGML_OP_TOP_K;
        const uint32_t ne0  = (uint32_t) src->ne[0];
        uint32_t       np2  = 1;
        while (np2 < ne0) {
            np2 <<= 1;
        }
        gl_pipeline & bp = ggml_opengl_get_pipeline(dev, "argsort_bitonic", glsl_argsort_bitonic, defines);
        gl_binding    out = bd;
        if (topk) {
            const size_t need = (size_t) n_rows * ne0 * 4;
            if (!dev.collecting && dev.topk_scratch_size < need) {
                // GL keeps a deleted buffer alive until the dispatches that use it are done
                if (dev.topk_scratch) {
                    p_glDeleteBuffers(1, &dev.topk_scratch);
                    dev.cur_bind.clear();
                }
                const size_t size = std::max(need, dev.topk_scratch_size * 2);
                p_glGenBuffers(1, &dev.topk_scratch);
                p_glBindBuffer(E_COPY_WRITE_BUFFER, dev.topk_scratch);
                p_glBufferData(E_COPY_WRITE_BUFFER, (ptrdiff_t) size, nullptr, E_DYNAMIC_COPY);
                dev.topk_scratch_size = size;
            }
            out = { dev.topk_scratch, 0, dev.topk_scratch_size, 0 };
        }
        auto run = [&](uint32_t h, uint32_t flip, uint32_t mode, uint32_t total) {
            const std::vector<uint32_t> prm = { bs.elem_offset, out.elem_offset, (uint32_t) (src->nb[1] / 4), ne0,
                                                np2 / 2, h, flip, mode, total };
            ggml_opengl_dispatch(dev, bp, prm, { bs, out }, CEIL_DIV(total, (uint32_t) GGML_GL_WG_SIZE));
        };
        run(1, 0, 0, n_rows * ne0);
        for (uint32_t k = 2; k <= np2; k <<= 1) {
            for (uint32_t h = k / 2; h >= 1; h >>= 1) {
                run(h, h == k / 2 ? 1u : 0u, 1, n_rows * (np2 / 2));
            }
        }
        if (topk) {
            // dst[r, i] = scratch[r, i] for i < k: a raw 4-byte copy of a k-wide view of the scratch rows
            const uint32_t k = (uint32_t) dst->ne[0];
            gl_pipeline & cp = ggml_opengl_get_pipeline(dev, "cpy_raw_CH4_4", glsl_cpy_raw, { "CH4", "TS=4" });
            const uint32_t n_out = (uint32_t) ggml_nelements(dst);
            const std::vector<uint32_t> prm = {
                n_out, 0u, bd.elem_offset,
                1u, ne0, ne0 * (uint32_t) src->ne[1], ne0 * (uint32_t) (src->ne[1] * src->ne[2]),
                (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
                k, (uint32_t) src->ne[1], (uint32_t) src->ne[2],
                k, (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
            };
            ggml_opengl_dispatch(dev, cp, prm, { out, bd }, CEIL_DIV(n_out, (uint32_t) GGML_GL_WG_SIZE));
        }
        return;
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "argsort", glsl_argsort, defines);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset, (uint32_t) (src->nb[1] / 4), (uint32_t) src->ne[0], (uint32_t) dst->ne[0], n_rows,
    };
    ggml_opengl_dispatch(dev, pipeline, params, { bs, bd }, n_rows);
}

// the weight scale of a product that is already in node (ggml_mul_mat_ext, ggml_mul_mat_id_ext; NVFP4 models): node *= scale.
// The scale of src1 only matters to kernels that quantize src1 with it; ours do not.
static void ggml_opengl_product_scale(gl_device_ctx & dev, ggml_tensor * node) {
    const bool    mmid  = node->op == GGML_OP_MUL_MAT_ID;
    ggml_tensor * scale = mmid ? node->src[3] : node->src[2];

    if (!scale) {
        return;
    }
    std::vector<std::string> defines;
    if (mmid) {
        defines.push_back("MMID");
    }
    gl_pipeline & pipeline = ggml_opengl_get_pipeline(dev, "mul_mat_scale", glsl_mul_mat_scale, defines);

    const ggml_tensor * ids = mmid ? node->src[2] : scale;
    const gl_binding bd  = ggml_opengl_bind_tensor(dev, node);
    const gl_binding bs  = ggml_opengl_bind_tensor(dev, scale);
    const gl_binding bi  = ggml_opengl_bind_tensor(dev, ids);
    const uint32_t      ne  = (uint32_t) ggml_nelements(node);

    uint32_t s_ne[4], s_st[4];
    for (int d = 0; d < 4; d++) {
        s_ne[d] = (uint32_t) scale->ne[d];
        s_st[d] = (uint32_t) (scale->nb[d] / sizeof(float));
    }
    if (mmid) {
        const int64_t n_as   = node->src[0]->ne[2];
        const bool    per_ch = scale->ne[0] == node->ne[0] && scale->ne[1] == n_as;
        s_ne[0] = per_ch ? 1 : 0;
        s_st[1] = per_ch ? s_st[1] : ggml_nelements(scale) == n_as ? s_st[0] : 0;
    }
    std::vector<uint32_t> params = {
        bd.elem_offset, bs.elem_offset, bi.elem_offset,
        ne, (uint32_t) node->ne[0], (uint32_t) node->ne[1], (uint32_t) node->ne[2],
        (uint32_t) (node->nb[1] / sizeof(float)), (uint32_t) (node->nb[2] / sizeof(float)), (uint32_t) (node->nb[3] / sizeof(float)),
        s_ne[0], s_ne[1], s_ne[2], s_ne[3], s_st[0], s_st[1], s_st[2], s_st[3],
        (uint32_t) (ids->nb[0] / 4), (uint32_t) (ids->nb[1] / 4),
    };
    std::vector<gl_binding> bindings = { bd, bs };
    if (mmid) {
        bindings.push_back(bi);
    }
    ggml_opengl_dispatch(dev, pipeline, params, bindings, CEIL_DIV(ne, (uint32_t) GGML_GL_WG_SIZE));
}

static void ggml_opengl_encode_node(gl_device_ctx & dev, ggml_tensor * node) {
    if (ggml_is_empty(node)) {
        return;
    }
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_RESHAPE:
            return;
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
            ggml_opengl_cpy(dev, node->src[0], node);
            return;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            ggml_opengl_binary_op(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_SCALE:
            ggml_opengl_scale(dev, node->src[0], node);
            return;
        case GGML_OP_FILL:
            ggml_opengl_fill(dev, node);
            return;
        case GGML_OP_GET_ROWS:
            ggml_opengl_get_rows(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_NORM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            ggml_opengl_rms_norm(dev, node->src[0], node);
            return;
        case GGML_OP_CONCAT:
            ggml_opengl_concat(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_UNARY:
        case GGML_OP_CLAMP:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            ggml_opengl_unary(dev, node->src[0], node);
            return;
        case GGML_OP_REPEAT:
            ggml_opengl_repeat(dev, node->src[0], node);
            return;
        case GGML_OP_GATED_DELTA_NET:
            ggml_opengl_gated_delta_net(dev, node);
            return;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_opengl_lightning_indexer(dev, node);
            return;
        case GGML_OP_DSV4_HC_PRE:
            ggml_opengl_hc_pre(dev, node);
            return;
        case GGML_OP_DSV4_HC_POST:
            ggml_opengl_hc_post(dev, node);
            return;
        case GGML_OP_DSV4_HC_COMB:
            ggml_opengl_hc_comb(dev, node);
            return;
        case GGML_OP_PAD:
            ggml_opengl_pad(dev, node->src[0], node);
            return;
        case GGML_OP_ROLL:
            ggml_opengl_roll(dev, node->src[0], node);
            return;
        case GGML_OP_IM2COL:
            ggml_opengl_im2col(dev, node);
            return;
        case GGML_OP_UPSCALE:
            ggml_opengl_upscale(dev, node->src[0], node);
            return;
        case GGML_OP_POOL_1D:
            ggml_opengl_pool_1d(dev, node->src[0], node);
            return;
        case GGML_OP_POOL_2D:
            ggml_opengl_pool_2d(dev, node->src[0], node);
            return;
        case GGML_OP_SSM_CONV:
            ggml_opengl_ssm_conv(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_GROUP_NORM:
            ggml_opengl_group_norm(dev, node->src[0], node);
            return;
        case GGML_OP_ADD_ID:
            ggml_opengl_add_id(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_CONV_2D_DW:
            ggml_opengl_conv_2d_dw(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_SSM_SCAN:
            ggml_opengl_ssm_scan(dev, node);
            return;
        case GGML_OP_COL2IM_1D:
            ggml_opengl_col2im_1d(dev, node->src[0], node);
            return;
        case GGML_OP_GET_ROWS_BACK:
            ggml_opengl_get_rows_back(dev, node);
            return;
        case GGML_OP_IM2COL_BACK:
            ggml_opengl_im2col_back(dev, node);
            return;
        case GGML_OP_RMS_NORM_BACK:
            ggml_opengl_rms_norm_back(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_SILU_BACK:
            ggml_opengl_silu_back(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_opengl_soft_max_back(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_REPEAT_BACK:
            ggml_opengl_repeat_back(dev, node->src[0], node);
            return;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_opengl_cross_entropy_loss(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_opengl_cross_entropy_loss_back(dev, node);
            return;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_opengl_opt_step(dev, node, true);
            return;
        case GGML_OP_OPT_STEP_SGD:
            ggml_opengl_opt_step(dev, node, false);
            return;
        case GGML_OP_SET:
            ggml_opengl_set_acc(dev, node->src[0], node->src[1], node, false);
            return;
        case GGML_OP_ACC:
            ggml_opengl_set_acc(dev, node->src[0], node->src[1], node, true);
            return;
        case GGML_OP_RWKV_WKV6:
            ggml_opengl_rwkv_wkv6(dev, node);
            return;
        case GGML_OP_RWKV_WKV7:
            ggml_opengl_rwkv_wkv7(dev, node);
            return;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_opengl_gated_linear_attn(dev, node);
            return;
        case GGML_OP_CONV_2D:
            ggml_opengl_conv_2d(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_opengl_conv_transpose_2d(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_COUNT_EQUAL:
            ggml_opengl_count_equal(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_DIAG:
            ggml_opengl_diag(dev, node->src[0], node);
            return;
        case GGML_OP_OUT_PROD:
            ggml_opengl_out_prod(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_IM2COL_3D:
            ggml_opengl_im2col_3d(dev, node);
            return;
        case GGML_OP_CONV_3D:
            ggml_opengl_conv_3d(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_WIN_PART:
            ggml_opengl_win_part(dev, node->src[0], node, false);
            return;
        case GGML_OP_WIN_UNPART:
            ggml_opengl_win_part(dev, node->src[0], node, true);
            return;
        case GGML_OP_GET_REL_POS:
            ggml_opengl_get_rel_pos(dev, node->src[0], node);
            return;
        case GGML_OP_ADD_REL_POS:
            ggml_opengl_add_rel_pos(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_ARGMAX:
            ggml_opengl_argmax(dev, node->src[0], node);
            return;
        case GGML_OP_CUMSUM:
            ggml_opengl_cumsum(dev, node->src[0], node);
            return;
        case GGML_OP_TRI:
            ggml_opengl_tri(dev, node->src[0], node);
            return;
        case GGML_OP_SOLVE_TRI:
            ggml_opengl_solve_tri(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_ARANGE:
            ggml_opengl_arange(dev, node);
            return;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_opengl_timestep_embedding(dev, node->src[0], node);
            return;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_opengl_pad_reflect_1d(dev, node->src[0], node);
            return;
        case GGML_OP_LEAKY_RELU:
            ggml_opengl_leaky_relu(dev, node->src[0], node);
            return;
        case GGML_OP_SUM:
            ggml_opengl_sum(dev, node->src[0], node);
            return;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_opengl_conv_transpose_1d(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_GLU:
            ggml_opengl_glu(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            ggml_opengl_rope(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_SOFT_MAX:
            ggml_opengl_soft_max(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_SET_ROWS:
            ggml_opengl_set_rows(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_MUL_MAT:
            ggml_opengl_mul_mat(dev, node->src[0], node->src[1], node);
            ggml_opengl_product_scale(dev, node);
            return;
        case GGML_OP_MUL_MAT_ID:
            ggml_opengl_mul_mat_id(dev, node);
            ggml_opengl_product_scale(dev, node);
            return;
        case GGML_OP_TOP_K_MASK:
            ggml_opengl_top_k_mask(dev, node);
            return;
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            ggml_opengl_argsort(dev, node->src[0], node);
            return;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_opengl_flash_attn_ext(dev, node);
            return;
        default:
            GGML_ABORT("ggml_opengl: unsupported op %s", ggml_op_name(node->op));
    }
}

/* GGML Backend Interface */

static const char * ggml_backend_opengl_name(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_opengl_context *) backend->context;
    return ctx->name.c_str();
}

static void ggml_opengl_read_queries(gl_device_ctx & dev) {
    for (auto & p : dev.q_pending) {
        unsigned long long ns = 0;
        p_glGetQueryObjectui64v(p.first, E_QUERY_RESULT, &ns);
        auto & e = dev.prof[p.second];
        e.ns += ns;
        e.n++;
        dev.q_free.push_back(p.first);
    }
    dev.q_pending.clear();
}

// exp1632: GGML_OPENGL_MANY_READBACKS=0 = one glGetBufferSubData and one wait per read
#define GGML_GL_TAIL_SIZE (16u * 1024 * 1024)

// graphs of the same shape at the same place read back the same places; a wrong guess costs one copy, never a wrong value
static uint64_t ggml_opengl_graph_key(const ggml_cgraph * cgraph) {
    if (cgraph->n_nodes == 0) {
        return 0;
    }
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    mix((uint64_t) cgraph->n_nodes);
    for (const ggml_tensor * t : { cgraph->nodes[0], cgraph->nodes[cgraph->n_nodes - 1] }) {
        mix((uint64_t) (uintptr_t) t->buffer);
        mix((uint64_t) (uintptr_t) t->data);
        mix((uint64_t) t->op);
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            mix((uint64_t) t->ne[i]);
        }
    }
    return h ? h : 1;
}

// before a graph: drop the places nobody read last time, take the list for this graph
static void ggml_opengl_tail_begin(gl_device_ctx & dev, const ggml_cgraph * cgraph) {
    dev.tail_valid = false;
    dev.tail_reads.clear();
    if (!dev.tail_map) {
        return;
    }
    auto it = dev.graph_reads.find(dev.graph_key);
    if (it != dev.graph_reads.end()) {
        auto & v = it->second;
        v.erase(std::remove_if(v.begin(), v.end(), [](const gl_device_ctx::host_read & r) { return !r.used; }), v.end());
    }
    if (dev.graph_reads.size() > 1024) {
        dev.graph_reads.clear();
    }
    dev.graph_key = ggml_opengl_graph_key(cgraph);
    it = dev.graph_reads.find(dev.graph_key);
    if (it != dev.graph_reads.end()) {
        dev.tail_reads = it->second;
        for (auto & r : it->second) {
            r.used = false;
        }
    }
}

// behind a graph: the copies and a fence
static void ggml_opengl_tail_end(gl_device_ctx & dev) {
    if (dev.tail_reads.empty()) {
        return;
    }
    p_glBindBuffer(E_COPY_WRITE_BUFFER, dev.tail_buf);
    for (const auto & r : dev.tail_reads) {
        p_glBindBuffer(E_COPY_READ_BUFFER, r.buf);
        p_glCopyBufferSubData(E_COPY_READ_BUFFER, E_COPY_WRITE_BUFFER, (ptrdiff_t) r.off, (ptrdiff_t) r.dst, (ptrdiff_t) r.size);
    }
    if (dev.tail_fence) {
        p_glDeleteSync(dev.tail_fence);
    }
    dev.tail_fence = p_glFenceSync(E_SYNC_GPU_COMMANDS_COMPLETE, 0);
    dev.tail_valid = dev.tail_fence != nullptr;
}

// true when the bytes came from the copies; otherwise the place is remembered for the next graph of this kind
static bool ggml_opengl_tail_read(gl_device_ctx & dev, GLuint buf, size_t off, size_t size, void * data) {
    if (dev.graph_key == 0) {
        return false;
    }
    auto & reads = dev.graph_reads[dev.graph_key];
    size_t end   = 0;
    for (size_t i = 0; i < reads.size(); i++) {
        auto & r = reads[i];
        end      = std::max(end, r.dst + r.size);
        if (r.buf != buf || off < r.off || off + size > r.off + r.size) {
            continue;
        }
        r.used = true;
        if (!dev.tail_valid || i >= dev.tail_reads.size()) {
            return false;
        }
        if (dev.tail_fence) {
            GLenum w;
            while ((w = p_glClientWaitSync(dev.tail_fence, E_SYNC_FLUSH_COMMANDS_BIT, 1000000000ull)) == E_TIMEOUT_EXPIRED) {
            }
            p_glDeleteSync(dev.tail_fence);
            dev.tail_fence = nullptr;
            if (w == E_WAIT_FAILED) {
                dev.tail_valid = false;
                return false;
            }
        }
        memcpy(data, dev.tail_map + r.dst + (off - r.off), size);
        dev.n_tail_hit++;
        return true;
    }
    end = (end + 255) & ~(size_t) 255;
    if (reads.size() < 64 && end + size <= GGML_GL_TAIL_SIZE) {
        reads.push_back({ buf, off, size, end, true });
    }
    return false;
}

static void ggml_opengl_print_stats(gl_device_ctx & dev) {
    fprintf(stderr, "ggml_opengl stats [%s]: graphs %llu, nodes %llu, dispatches %llu, barriers %llu | graph_compute %.1f ms "
                    "| shader compile %.1f ms (%llu from source, %llu from the disk cache) | set_tensor %llu calls %.1f MB %.1f ms "
                    "| get_tensor %llu calls %.1f MB %.1f ms, %llu of them copied behind their graph | params %s\n",
            dev.name.c_str(), (unsigned long long) dev.n_graphs, (unsigned long long) dev.n_nodes,
            (unsigned long long) dev.n_dispatches, (unsigned long long) dev.n_barriers, dev.t_graph_us / 1000.0,
            dev.t_compile_us / 1000.0, (unsigned long long) dev.n_compiles, (unsigned long long) dev.n_cache_hits,
            (unsigned long long) dev.n_set_tensor, dev.bytes_set / 1e6, dev.t_set_us / 1000.0,
            (unsigned long long) dev.n_get_tensor, dev.bytes_get / 1e6, dev.t_get_us / 1000.0, (unsigned long long) dev.n_tail_hit,
            dev.ubo_map ? "mapped" : "subdata");
    if (dev.profile) {
        std::vector<std::pair<std::string, gl_device_ctx::prof_entry>> v(dev.prof.begin(), dev.prof.end());
        std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.second.ns > b.second.ns; });
        uint64_t total = 0, n = 0;
        for (const auto & e : v) {
            total += e.second.ns;
            n += e.second.n;
        }
        fprintf(stderr, "ggml_opengl profile [%s]: GPU time %.1f ms in %llu timed dispatches (the last graph is not counted)\n",
                dev.name.c_str(), total / 1e6, (unsigned long long) n);
        for (const auto & e : v) {
            fprintf(stderr, "  %7.1f ms %5.1f%% %8llu x %8.1f us  %s\n", e.second.ns / 1e6, total ? 100.0 * e.second.ns / total : 0.0,
                    (unsigned long long) e.second.n, e.second.n ? e.second.ns / 1e3 / e.second.n : 0.0, e.first.c_str());
        }
    }
    fflush(stderr);
}

static void ggml_backend_opengl_free(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_opengl_context *) backend->context;
    delete ctx;
    delete backend;
}

// [SCALE ->] SIGMOID -> SCALE feeding DSV4_HC_POST src[2] (qwen4exp hc_combine; port of exp1383, upstream CUDA fusion.cu): one dispatch.
// GGML_OPENGL_NO_FUSE=1 / GGML_OPENGL_HC_GATE=0 encode every node on its own. Returns the nodes used, 0 = no match.
static int ggml_opengl_try_fuse_hc_post_gate(gl_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    static const char * hg_env = getenv("GGML_OPENGL_HC_GATE");
    if (hg_env && atoi(hg_env) == 0) {
        return 0;
    }
    const bool four = cgraph->nodes[i]->op == GGML_OP_SCALE;
    const int  n    = four ? 4 : 3;
    if (four) {
        if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { i + 3 }) ||
            !ggml_check_edges(cgraph, i, { { 1, 0, 0 }, { 2, 0, 1 }, { 3, 2, 2 } })) {
            return 0;
        }
    } else {
        if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { i + 2 }) ||
            !ggml_check_edges(cgraph, i, { { 1, 0, 0 }, { 2, 2, 1 } })) {
            return 0;
        }
    }
    const ggml_tensor * scale_in  = four ? cgraph->nodes[i] : nullptr;
    const ggml_tensor * sigmoid   = cgraph->nodes[four ? i + 1 : i];
    const ggml_tensor * scale_out = cgraph->nodes[i + n - 2];
    ggml_tensor *       hc_post   = cgraph->nodes[i + n - 1];
    ggml_tensor *       raw       = four ? scale_in->src[0] : sigmoid->src[0];
    if (ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID || ggml_get_op_params_f32(scale_out, 1) != 0.0f ||
        (scale_in != nullptr && ggml_get_op_params_f32(scale_in, 1) != 0.0f) || raw->type != GGML_TYPE_F32 ||
        raw->nb[0] != sizeof(float) || scale_out->type != GGML_TYPE_F32 || !ggml_are_same_shape(raw, scale_out) ||
        hc_post->type != GGML_TYPE_F32) {
        return 0;
    }
    // the allocator may reuse the memory of the dead raw weights for hc_post's output: the fused kernel still reads them
    // while other threads write, so the two byte ranges must not overlap (upstream: ggml_cuda_check_fusion_memory_ranges)
    const char * ra = (const char *) raw->data;
    const char * da = (const char *) hc_post->data;
    if (ra < da + ggml_nbytes(hc_post) && da < ra + ggml_nbytes(raw)) {
        return 0;
    }
    ggml_opengl_hc_post(dev, hc_post, raw, scale_in ? ggml_get_op_params_f32(scale_in, 0) : 1.0f, ggml_get_op_params_f32(scale_out, 0));
    return n;
}

// RMS_NORM followed by a MUL with one f32 weight row of the same width, or a mat-vec MUL_MAT followed by an ADD
// of one f32 bias row -> one dispatch; returns the nodes used
static int ggml_opengl_try_fuse(gl_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    if (dev.no_fuse) {
        return 0;
    }
    if (cgraph->nodes[i]->op == GGML_OP_SCALE || cgraph->nodes[i]->op == GGML_OP_UNARY) {
        return ggml_opengl_try_fuse_hc_post_gate(dev, cgraph, i);
    }
    ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op == GGML_OP_MUL_MAT && !mm->src[2] && !mm->src[3] && ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD })) {
        ggml_tensor * add  = cgraph->nodes[i + 1];
        ggml_tensor * bias = add->src[0] == mm ? add->src[1] : add->src[0];
        if (mm->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(add, mm) || !ggml_is_contiguous(add) || ggml_nrows(bias) != 1 ||
            bias == mm->src[1] || add->data == mm->src[1]->data ||   // b += mul_mat(a, b): src1 would be overwritten while read
            bias->ne[0] != mm->ne[0] || bias->nb[0] != sizeof(float) || ggml_is_empty(mm) ||
            ggml_opengl_mul_mat_use_tiled(dev, mm->src[0], mm)) {
            return 0;
        }
        ggml_opengl_mul_mat(dev, mm->src[0], mm->src[1], add, bias);
        return 2;
    }
    ggml_tensor * rms = cgraph->nodes[i];
    if (rms->op != GGML_OP_RMS_NORM || !ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL })) {
        return 0;
    }
    ggml_tensor * mul = cgraph->nodes[i + 1];
    ggml_tensor * w   = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    if (rms->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        rms->src[0]->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, rms) || ggml_nrows(w) != 1 ||
        w->ne[0] != rms->ne[0] || w->nb[0] != sizeof(float) || ggml_is_empty(rms)) {
        return 0;
    }
    ggml_opengl_rms_norm(dev, rms->src[0], mul, rms, w);
    return 2;
}

static void ggml_opengl_encode_graph(gl_device_ctx & dev, const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (dev.trace && !dev.collecting) {
            const ggml_tensor * n = cgraph->nodes[i];
            fprintf(stderr, "gl-trace: node %d/%d %s %s %s ne [%lld %lld %lld %lld] src0 %s src1 %s\n", i, cgraph->n_nodes,
                    ggml_op_desc(n), n->name, ggml_type_name(n->type), (long long) n->ne[0], (long long) n->ne[1],
                    (long long) n->ne[2], (long long) n->ne[3], n->src[0] ? ggml_type_name(n->src[0]->type) : "-",
                    n->src[1] ? ggml_type_name(n->src[1]->type) : "-");
            fflush(stderr);
        }
        // a node that is not marked for compute belongs to a branch ggml_build_forward_select did not pick, or an
        // inactive branch a model leaves for allocation only (Clover delta-net decode/prefill): running it reads unset
        // inputs and can overwrite state (exp1022)
        if ((cgraph->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        const int used = ggml_opengl_try_fuse(dev, cgraph, i);
        if (dev.trace && !dev.collecting) {
            glFinish();
        }
        if (used > 0) {
            i += used - 1;
            continue;
        }
        ggml_opengl_encode_node(dev, cgraph->nodes[i]);
        if (dev.trace && !dev.collecting) {
            glFinish();
            fprintf(stderr, "gl-trace: node %d done\n", i);
            fflush(stderr);
        }
    }
}

static ggml_status ggml_backend_opengl_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    auto *          ctx = (ggml_backend_opengl_context *) backend->context;
    gl_device_ctx & dev = *ctx->dev;
    gl_scope        scope(dev);
    if (dev.trace) {
        fprintf(stderr, "gl-trace: graph_compute %d nodes\n", cgraph->n_nodes);
        fflush(stderr);
    }
    const double    t0 = ggml_opengl_time_us();
    ggml_opengl_read_queries(dev);
    ggml_opengl_tail_begin(dev, cgraph);
    if (dev.n_graphs < 4 || cgraph->n_nodes != dev.last_graph_nodes) {
        // a graph of a new shape: find the programs it needs first and build the missing ones together
        dev.collecting = true;
        ggml_opengl_encode_graph(dev, cgraph);
        dev.collecting = false;
        ggml_opengl_build_pipeline_jobs(dev);
    }
    dev.last_graph_nodes = cgraph->n_nodes;
    // buffers and programs may have been deleted (and their names reused) since the last graph
    dev.cur_prog = 0;
    dev.cur_bind.clear();
    ggml_opengl_encode_graph(dev, cgraph);
    // later buffer reads, writes and copies see what the kernels wrote
    p_glMemoryBarrier(E_ALL_BARRIER_BITS);
    dev.n_barriers++;
    ggml_opengl_tail_end(dev);
    glFlush();
    dev.n_graphs++;
    dev.n_nodes += cgraph->n_nodes;
    dev.t_graph_us += ggml_opengl_time_us() - t0;
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_opengl_synchronize(ggml_backend_t backend) {
    auto *   ctx = (ggml_backend_opengl_context *) backend->context;
    gl_scope scope(*ctx->dev);
    glFinish();
}

static ggml_backend_i ggml_backend_opengl_i = {
    /* .get_name                = */ ggml_backend_opengl_name,
    /* .free                    = */ ggml_backend_opengl_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ ggml_backend_opengl_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_opengl_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static ggml_guid_t ggml_backend_opengl_guid(void) {
    static ggml_guid guid = { 0x0e, 0x6c, 0x4a, 0x31, 0x9d, 0x52, 0x4f, 0x08,
                              0xb3, 0x7e, 0x15, 0xc2, 0x60, 0x4d, 0xa9, 0x87 };
    return &guid;
}

/* GGML Backend Buffer Interface */

static void ggml_backend_opengl_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_opengl_buffer_context *) buffer->context;
    {
        gl_scope scope(*ctx->dev);
        ctx->dev->graph_reads.clear();   // exp1632: they name the buffer that goes away
        ctx->dev->tail_reads.clear();
        ctx->dev->graph_key  = 0;
        ctx->dev->tail_valid = false;
        p_glDeleteBuffers(1, &ctx->buf);
    }
    delete ctx;
}

static void * ggml_backend_opengl_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return gl_ptr_base;
}

static void ggml_opengl_buffer_memset(ggml_backend_opengl_buffer_context * ctx, size_t offset, size_t size, uint8_t value) {
    if (size == 0) {
        return;
    }
    gl_scope scope(*ctx->dev);
    ctx->dev->tail_valid = false;   // exp1632
    p_glBindBuffer(E_COPY_WRITE_BUFFER, ctx->buf);
    p_glClearBufferSubData(E_COPY_WRITE_BUFFER, E_R8UI, (ptrdiff_t) offset, (ptrdiff_t) size, E_RED_INTEGER,
                           GL_UNSIGNED_BYTE, &value);
}

static void ggml_backend_opengl_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value,
                                                     size_t offset, size_t size) {
    auto * ctx = (ggml_backend_opengl_buffer_context *) buffer->context;
    ggml_opengl_buffer_memset(ctx, ggml_opengl_tensor_offset(tensor) + offset, size, value);
}

static void ggml_backend_opengl_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data,
                                                  size_t offset, size_t size) {
    auto *          ctx = (ggml_backend_opengl_buffer_context *) buffer->context;
    gl_device_ctx & dev = *ctx->dev;
    if (size == 0) {
        return;
    }
    gl_scope     scope(dev);
    if (dev.trace) {
        fprintf(stderr, "gl-trace: set_tensor %s %s offset %zu size %zu buf %zu\n", tensor->name, ggml_type_name(tensor->type),
                (size_t) ggml_opengl_tensor_offset(tensor) + offset, size, ctx->size);
        fflush(stderr);
    }
    const double t0 = ggml_opengl_time_us();
    dev.tail_valid = false;   // exp1632
    p_glBindBuffer(E_COPY_WRITE_BUFFER, ctx->buf);
    p_glBufferSubData(E_COPY_WRITE_BUFFER, (ptrdiff_t) (ggml_opengl_tensor_offset(tensor) + offset), (ptrdiff_t) size, data);
    dev.n_set_tensor++;
    dev.bytes_set += size;
    dev.t_set_us += ggml_opengl_time_us() - t0;
}

static void ggml_backend_opengl_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data,
                                                  size_t offset, size_t size) {
    auto *          ctx = (ggml_backend_opengl_buffer_context *) buffer->context;
    gl_device_ctx & dev = *ctx->dev;
    if (size == 0) {
        return;
    }
    gl_scope     scope(dev);
    if (dev.trace) {
        fprintf(stderr, "gl-trace: get_tensor %s offset %zu size %zu buf %zu\n", tensor->name,
                (size_t) ggml_opengl_tensor_offset(tensor) + offset, size, ctx->size);
        fflush(stderr);
    }
    const double t0 = ggml_opengl_time_us();
    if (!ggml_opengl_tail_read(dev, ctx->buf, ggml_opengl_tensor_offset(tensor) + offset, size, data)) {   // exp1632
        p_glBindBuffer(E_COPY_READ_BUFFER, ctx->buf);
        p_glGetBufferSubData(E_COPY_READ_BUFFER, (ptrdiff_t) (ggml_opengl_tensor_offset(tensor) + offset), (ptrdiff_t) size, data);
    }
    if (dev.debug) {
        ggml_opengl_check_error("get_tensor");
    }
    dev.n_get_tensor++;
    dev.bytes_get += size;
    dev.t_get_us += ggml_opengl_time_us() - t0;
}

static bool ggml_backend_buffer_is_opengl(ggml_backend_buffer_t buffer);

static bool ggml_backend_opengl_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_buffer_is_opengl(src->buffer)) {
        return false;
    }
    auto * src_ctx = (ggml_backend_opengl_buffer_context *) src->buffer->context;
    auto * dst_ctx = (ggml_backend_opengl_buffer_context *) buffer->context;
    if (src_ctx->dev != dst_ctx->dev) {
        return false;
    }
    gl_scope scope(*dst_ctx->dev);
    dst_ctx->dev->tail_valid = false;   // exp1632
    p_glBindBuffer(E_COPY_READ_BUFFER, src_ctx->buf);
    p_glBindBuffer(E_COPY_WRITE_BUFFER, dst_ctx->buf);
    p_glCopyBufferSubData(E_COPY_READ_BUFFER, E_COPY_WRITE_BUFFER, (ptrdiff_t) ggml_opengl_tensor_offset(src),
                          (ptrdiff_t) ggml_opengl_tensor_offset(dst), (ptrdiff_t) ggml_nbytes(src));
    return true;
}

static void ggml_backend_opengl_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (ggml_backend_opengl_buffer_context *) buffer->context;
    ggml_opengl_buffer_memset(ctx, 0, ctx->size, value);
}

static ggml_backend_buffer_i ggml_backend_opengl_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_opengl_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_opengl_buffer_get_base,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ ggml_backend_opengl_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_opengl_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_opengl_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_opengl_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_opengl_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static bool ggml_backend_buffer_is_opengl(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_opengl_buffer_free_buffer;
}

/* GGML Backend Buffer Type Interface */

static const char * ggml_backend_opengl_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    auto * dev = (gl_device_ctx *) buft->context;
    return dev->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_opengl_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto *   dev = (gl_device_ctx *) buft->context;
    gl_scope scope(*dev);

    // slack past the end: kernels read unaligned values as two whole words
    const size_t alloc_size = std::max(dev->bind_align, (size + dev->bind_align - 1) & ~(dev->bind_align - 1)) + GGML_GL_BUFFER_SLACK;
    if (dev->trace) {
        fprintf(stderr, "gl-trace: alloc_buffer %zu bytes (alloc %zu)\n", size, alloc_size);
        fflush(stderr);
    }
    while (glGetError() != GL_NO_ERROR) {}
    GLuint buf = 0;
    p_glGenBuffers(1, &buf);
    p_glBindBuffer(E_COPY_WRITE_BUFFER, buf);
    p_glBufferData(E_COPY_WRITE_BUFFER, (ptrdiff_t) alloc_size, nullptr, E_DYNAMIC_COPY);
    const GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        GGML_LOG_ERROR("ggml_opengl: allocating %zu bytes failed with GL error 0x%04x\n", alloc_size, (unsigned) err);
        p_glDeleteBuffers(1, &buf);
        return nullptr;
    }
    auto * ctx = new ggml_backend_opengl_buffer_context();
    ctx->dev   = ggml_opengl_shared_dev(dev);
    ctx->buf   = buf;
    ctx->size  = alloc_size;
    return ggml_backend_buffer_init(buft, ggml_backend_opengl_buffer_interface, ctx, size);
}

static size_t ggml_backend_opengl_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    auto * dev = (gl_device_ctx *) buft->context;
    return dev->bind_align;
}

static size_t ggml_backend_opengl_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    auto * dev = (gl_device_ctx *) buft->context;
    return dev->max_alloc;
}

/* GGML Backend Device Interface */

static const char * ggml_backend_opengl_device_get_name(ggml_backend_dev_t dev) {
    auto * ctx = (gl_device_ctx *) dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_opengl_device_get_description(ggml_backend_dev_t dev) {
    auto * ctx = (gl_device_ctx *) dev->context;
    return ctx->desc.c_str();
}

static void ggml_backend_opengl_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    auto *   ctx = (gl_device_ctx *) dev->context;
    gl_scope scope(*ctx);
    // GL core has no memory query; vendor extensions report KiB. Without one, report 4 GiB so the
    // device is still used (an assumption, not a measurement).
    *free  = 4ull << 30;
    *total = 4ull << 30;
    // Mesa's software renderers expose both extensions with made-up values (llvmpipe: NVX dedicated ~1.8 TiB,
    // avail and ATI free 32767 KiB), which would make llama.cpp fit almost nothing on the device
    if (ctx->desc.find("llvmpipe") != std::string::npos || ctx->desc.find("softpipe") != std::string::npos) {
        return;
    }
    GLint dedicated = 0, avail = 0;
    if (ctx->nvx_meminfo) {
        glGetIntegerv(E_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX, &dedicated);
        glGetIntegerv(E_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX, &avail);
    }
    // KiB: 64 MiB .. 1 TiB, available within dedicated
    if (dedicated >= (64 << 10) && dedicated <= (1 << 30) && avail >= 0 && avail <= dedicated) {
        *total = (size_t) dedicated * 1024;
        *free  = (size_t) avail * 1024;
    } else if (ctx->ati_meminfo) {
        GLint m[4] = {};
        glGetIntegerv(E_VBO_FREE_MEMORY_ATI, m);
        *free  = (size_t) m[0] * 1024;
        *total = *free;
    }
}

static enum ggml_backend_dev_type ggml_backend_opengl_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_opengl_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_opengl_device_get_name(dev);
    props->description = ggml_backend_opengl_device_get_description(dev);
    props->type        = ggml_backend_opengl_device_get_type(dev);
    ggml_backend_opengl_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
    };
}

static ggml_backend_t ggml_backend_opengl_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    auto * dev_ctx = (gl_device_ctx *) dev->context;

    auto * ctx = new ggml_backend_opengl_context();
    ctx->dev   = ggml_opengl_shared_dev(dev_ctx);
    ctx->name  = dev_ctx->name;

    auto * backend = new ggml_backend();
    *backend       = {
        /* .guid      = */ ggml_backend_opengl_guid(),
        /* .interface = */ ggml_backend_opengl_i,
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };
    return backend;
}

static ggml_backend_buffer_type_t ggml_backend_opengl_device_get_buffer_type(ggml_backend_dev_t dev) {
    auto * ctx = (gl_device_ctx *) dev->context;
    return &ctx->buft;
}

static bool ggml_backend_opengl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_opengl_buffer_type_get_name && buft->device == dev;
}

// weight scale of a product: full precision, f32 result. GGML_OPENGL_NO_MM_SCALE=1 leaves such products to the CPU
static bool ggml_opengl_scale_ok(const ggml_tensor * op) {
    static const bool no_scale = getenv("GGML_OPENGL_NO_MM_SCALE") != nullptr;
    const ggml_tensor * scale = ggml_get_src_scale(op, 0);
    if (!scale && !ggml_get_src_scale(op, 1)) {
        return true;
    }
    return !no_scale && op->type == GGML_TYPE_F32 && ggml_nelements(op) <= UINT32_MAX && (!scale || scale->type == GGML_TYPE_F32);
}

static bool ggml_backend_opengl_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    auto type_ok = [](ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_I32;
    };
    // element types the plain data movers (CONCAT, REPEAT) copy as raw 16- or 32-bit values
    auto raw_ok = [](ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_I32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_I16;
    };
    // kernels index elements with 32-bit integers
    if (ggml_nelements(op) > UINT32_MAX) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_RESHAPE:
            return true;
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
            // CONT/DUP/CPY of one type to itself also covers i8, i16, i64 and quantised blocks (cpy_raw)
            return (type_ok(op->type) && type_ok(src0->type)) || ggml_opengl_cpy_quantize_type(src0, op) ||
                   ggml_opengl_cpy_dequant_type(src0, op) || ggml_opengl_cpy_raw_type(src0, op);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                   src0->type == op->type && src1->type == op->type &&
                   (ggml_is_contiguous(op) || (op->type == GGML_TYPE_F32 && ggml_are_same_stride(src0, op)));
        case GGML_OP_SCALE:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32;
        case GGML_OP_FILL:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && ggml_is_contiguous(op);
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_DSV4_HC_COMB:
            // f32, element 0 contiguous, strides in whole floats (comb of HC_POST may be absent)
            for (int i = 0; i < 4; i++) {
                const ggml_tensor * t = op->src[i];
                if (t && (t->type != GGML_TYPE_F32 || t->nb[0] != 4 || t->nb[1] % 4 != 0 || t->nb[2] % 4 != 0)) {
                    return false;
                }
            }
            return op->type == GGML_TYPE_F32 && op->nb[0] == 4 && op->nb[1] % 4 == 0 && op->nb[2] % 4 == 0;
        case GGML_OP_DSV4_HC_PRE:
            // f32, element 0 contiguous, strides in whole floats
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[0]->nb[0] == 4 && op->src[1]->nb[0] == 4 && op->nb[0] == 4 &&
                   op->src[0]->nb[1] % 4 == 0 && op->src[0]->nb[2] % 4 == 0 &&
                   op->src[1]->nb[1] % 4 == 0 && op->src[1]->nb[2] % 4 == 0 && op->nb[1] % 4 == 0;
        case GGML_OP_LIGHTNING_INDEXER:
            // rows of q, k, w, mask contiguous (element 0 stride = type size, as the CPU op asserts)
            return (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_BF16 ||
                    ((op->src[1]->type == GGML_TYPE_Q8_0 || op->src[1]->type == GGML_TYPE_Q4_0 || op->src[1]->type == GGML_TYPE_Q4_1 ||
                      op->src[1]->type == GGML_TYPE_Q5_0 || op->src[1]->type == GGML_TYPE_Q5_1 || op->src[1]->type == GGML_TYPE_IQ4_NL) &&
                     op->src[1]->ne[0] % 32 == 0)) &&
                   op->src[0]->nb[0] == 4 && op->src[1]->nb[0] == ggml_type_size(op->src[1]->type) &&
                   op->src[2]->nb[0] == 4 && op->src[3]->nb[0] == 2 && op->nb[0] == 4;
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_NORM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            // src rows may be strided (nb[0] in whole floats), dst rows are packed
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src0->nb[0] % sizeof(float) == 0 &&
                   op->nb[0] == sizeof(float);
        case GGML_OP_CLAMP:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return src0->type == op->type && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                   ggml_is_contiguous(op);
        case GGML_OP_CONCAT:
            return (raw_ok(op->type) || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_I8 || op->type == GGML_TYPE_I16 ||
                    op->type == GGML_TYPE_I64 || op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 ||
                    op->type == GGML_TYPE_Q5_0 || op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0) &&
                   src0->type == op->type && src1->type == op->type && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_UNARY:
            // the kernel writes dst by flat index
            return ggml_opengl_unary_supported(ggml_get_unary_op(op)) && src0->type == op->type &&
                   (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && ggml_is_contiguous(op);
        case GGML_OP_REPEAT:
            return raw_ok(op->type) && src0->type == op->type;
        case GGML_OP_GATED_DELTA_NET:
            {
                // replay of pending words (op param 1 = n_pend, src[6..8] + n_rep, speculative decoding): exp1623
                static const bool no_replay = getenv("GGML_OPENGL_NO_GDN_REPLAY") != nullptr;
                if (op->src[6]) {
                    for (int i = 6; i < 9; i++) {
                        if (no_replay || ((gl_device_ctx *) dev->context)->max_ssbo < 11 || op->src[i]->type != GGML_TYPE_F32 || op->src[i]->nb[0] != sizeof(float)) {
                            return false;
                        }
                    }
                    if (op->src[9]->type != GGML_TYPE_I32) {
                        return false;
                    }
                }
                // f32 everywhere, rows of S_v (<= 512, one workgroup) elements, q/k head size equal to S_v
                const ggml_tensor * v = op->src[2];
                bool ok = op->type == GGML_TYPE_F32 && v->ne[0] <= 512 &&
                          op->src[0]->ne[0] == v->ne[0] && op->src[1]->ne[0] == v->ne[0];
                for (int i = 0; i < 6; i++) {
                    ok = ok && op->src[i]->type == GGML_TYPE_F32 && op->src[i]->nb[0] == sizeof(float);
                }
                return ok;
            }
        case GGML_OP_ROLL:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_are_same_shape(src0, op);
        case GGML_OP_PAD:
            // dst is addressed by a flat index, as the CPU does; src keeps its strides
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
        case GGML_OP_IM2COL:
            // src0 (the kernel) only gives the shape; the f32 image keeps its strides, dst is contiguous
            return src1->type == GGML_TYPE_F32 && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                   ggml_is_contiguous(op);
        case GGML_OP_UPSCALE:
            {
                const int32_t mode_flags = ggml_get_op_params_i32(op, 0);
                const int32_t mode       = mode_flags & 0xFF;
                return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                       (mode == GGML_SCALE_MODE_NEAREST || mode == GGML_SCALE_MODE_BILINEAR || mode == GGML_SCALE_MODE_BICUBIC);
            }
        case GGML_OP_POOL_1D:
            {
                const ggml_op_pool pool = (ggml_op_pool) ggml_get_op_params_i32(op, 0);
                return op->type == GGML_TYPE_F32 && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                       (pool == GGML_OP_POOL_AVG || pool == GGML_OP_POOL_MAX) &&
                       src0->nb[0] == ggml_type_size(src0->type) && op->nb[0] == sizeof(float);
            }
        case GGML_OP_POOL_2D:
            {
                const ggml_op_pool pool = (ggml_op_pool) ggml_get_op_params_i32(op, 0);
                return op->type == GGML_TYPE_F32 && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                       (pool == GGML_OP_POOL_AVG || pool == GGML_OP_POOL_MAX) && ggml_is_contiguous(op) &&
                       src0->nb[0] == ggml_type_size(src0->type);
            }
        case GGML_OP_GROUP_NORM:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) && ggml_are_same_shape(src0, op);
        case GGML_OP_ADD_ID:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_I32 && ggml_is_contiguous(src1) && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_CONV_2D_DW:
            {
                // WHCN (all contiguous) or CWHN (channels-last: element stride C, packed rows and batches, kernel [C, KW, KH])
                const bool types_ok = op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                                      (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                                      ggml_nelements(op) <= UINT32_MAX;
                if (ggml_is_contiguous(src1)) {
                    return types_ok && ggml_is_contiguous(src0) && ggml_is_contiguous(op);
                }
                auto cwhn_packed = [](const ggml_tensor * t, int64_t c) {
                    const size_t ts = ggml_type_size(t->type);
                    return t->nb[2] == ts && t->nb[0] == c * ts && t->nb[1] == t->ne[0] * t->nb[0] &&
                           (t->ne[3] == 1 || t->nb[3] == t->ne[1] * t->nb[1]);
                };
                const int64_t ch = src1->ne[2];
                const size_t  ks = ggml_type_size(src0->type);
                return types_ok && ggml_is_contiguous_channels(src1) && cwhn_packed(src1, ch) && cwhn_packed(op, ch) &&
                       src0->ne[3] == ch && src0->nb[3] == ks && src0->nb[0] == ch * ks && src0->nb[1] == src0->ne[0] * src0->nb[0];
            }
        case GGML_OP_SSM_SCAN:
            {
                // one thread per (sequence, head, dim); the rows it indexes directly must be packed
                const ggml_tensor * dt  = op->src[2];
                const ggml_tensor * A   = op->src[3];
                const ggml_tensor * B   = op->src[4];
                const ggml_tensor * C   = op->src[5];
                const ggml_tensor * ids = op->src[6];
                const int64_t nc = src0->ne[0];
                const int64_t nr = src0->ne[1];
                const int64_t nh = src1->ne[1];
                const int64_t ng = B->ne[1];
                bool ok = op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                          dt->type == GGML_TYPE_F32 && A->type == GGML_TYPE_F32 && B->type == GGML_TYPE_F32 &&
                          C->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32;
                ok = ok && ggml_is_contiguous(src0) && src1->nb[0] == sizeof(float) && dt->nb[0] == sizeof(float) &&
                     src1->nb[1] == nr * sizeof(float) && A->nb[1] == A->ne[0] * sizeof(float) &&
                     B->nb[1] == nc * sizeof(float) && C->nb[1] == nc * sizeof(float);
                // every stride is passed in float units, and the flat job index is 32 bit
                ok = ok && ng != 0 && nh % ng == 0 && ggml_nelements(op) <= UINT32_MAX;
                return ok;
            }
        case GGML_OP_ARGMAX:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous_rows(src0) && ggml_is_contiguous(op);
        case GGML_OP_CUMSUM:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        case GGML_OP_TRI:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        case GGML_OP_SOLVE_TRI:
            // A, B and X are indexed with n and k directly, so their rows must be packed
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(op);
        case GGML_OP_ARANGE:
            return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_TIMESTEP_EMBEDDING:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        case GGML_OP_PAD_REFLECT_1D:
            // reflection may not read past the far edge of the source row
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_get_op_params_i32(op, 0) < src0->ne[0] && ggml_get_op_params_i32(op, 1) < src0->ne[0];
        case GGML_OP_LEAKY_RELU:
            if (src0->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F16) {
                return ggml_is_contiguous(src0) && ggml_is_contiguous(op);   // unary.comp path
            }
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        case GGML_OP_SUM:
            // one scalar out; the kernel accumulates in f32 where the CPU uses f64
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_scalar(op) &&
                   ggml_is_contiguous_rows(src0) && ggml_nelements(src0) <= UINT32_MAX;
        case GGML_OP_CONV_TRANSPOSE_1D:
            // the gather walks Cin across both inputs, so the kernel's Cin count must match src1's rows
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   src0->ne[2] == src1->ne[1] && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                // every tensor is indexed flat, exactly as the CPU kernels do
                const int n_src  = op->op == GGML_OP_RWKV_WKV7 ? 7 : (op->op == GGML_OP_RWKV_WKV6 ? 6 : 5);
                const ggml_tensor * state = op->src[n_src - 1];
                const int64_t T      = op->src[1]->ne[2];
                const int64_t heads  = op->src[1]->ne[1];
                const int64_t n_seqs = state->ne[1];
                bool ok = op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
                for (int i = 0; i < n_src; i++) {
                    ok = ok && op->src[i] && op->src[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[i]);
                }
                ok = ok && heads > 0 && n_seqs > 0 && op->ne[0] % heads == 0 && T % n_seqs == 0 &&
                     ggml_nelements(op) <= UINT32_MAX;
                return ok;
            }
        case GGML_OP_CONV_2D:
            return op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                   src0->nb[0] % ggml_type_size(src0->type) == 0 && src1->nb[0] % sizeof(float) == 0 &&
                   op->nb[0] == sizeof(float) && src0->ne[2] == src1->ne[2] && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_CONV_TRANSPOSE_2D:
            // Cin is walked across both inputs, so the kernel's ne[3] must match src1's ne[2]
            return op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                   src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(float) && src0->ne[3] == src1->ne[2] &&
                   ggml_get_op_params_i32(op, 0) > 0 && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_COUNT_EQUAL:
            // the count goes into the low word of the i64 result, so it must fit in 32 bits
            return src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32 &&
                   op->type == GGML_TYPE_I64 && ggml_is_scalar(op) &&
                   ggml_are_same_shape(src0, src1) && ggml_is_contiguous_rows(src0) &&
                   ggml_is_contiguous_rows(src1) && ggml_nelements(src0) <= UINT32_MAX;
        case GGML_OP_DIAG:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        case GGML_OP_OUT_PROD:
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_IM2COL_3D:
            {
                // IC comes from op_params, not from a shape, so it has to be sane before N is derived from it
                const int32_t ic = ggml_get_op_params_i32(op, 9);
                if (ggml_nelements(op) == 0) {
                    return true;   // N = 0 (fewer than IC input channels): an empty result, like Vulkan
                }
                return src1->type == GGML_TYPE_F32 && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                       src1->nb[0] == sizeof(float) && ggml_is_contiguous(op) &&
                       ic > 0 && src1->ne[3] % ic == 0 &&
                       ggml_nelements(op) <= UINT32_MAX && ggml_nelements(src1) <= UINT32_MAX;
            }
        case GGML_OP_CONV_3D:
            {
                // C and OC come from op_params rather than a shape, so check them against the tensors
                const int32_t c_in  = ggml_get_op_params_i32(op, 9);
                const int32_t c_out = ggml_get_op_params_i32(op, 11);
                return op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                       (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                       ggml_is_contiguous(src0) && src1->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                       c_in > 0 && c_out > 0 && src0->ne[3] == (int64_t) c_in * c_out &&
                       src1->ne[3] % c_in == 0 && op->ne[3] % c_out == 0 &&
                       ggml_nelements(op) <= UINT32_MAX;
            }
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_GET_REL_POS:
            return src0->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F16 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_ADD_REL_POS:
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
                   ggml_is_contiguous(op->src[2]) && ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_COL2IM_1D:
            // f32, f16 or bf16 (16-bit access emulated)
            return op->type == src0->type && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
                   ggml_get_op_params_i32(op, 1) > 0 && ggml_get_op_params_i32(op, 0) > 0 &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(op) && src0->nb[0] == sizeof(float) &&
                   src0->ne[0] == op->ne[0] && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_IM2COL_BACK:
            // src1 is only read for its shape, so its type does not matter here
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
                   ggml_get_op_params_i32(op, 0) > 0 && ggml_get_op_params_i32(op, 1) > 0 &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_RMS_NORM_BACK:
            // rows are addressed by nb[1..3], so only the rows themselves have to be packed
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_are_same_shape(src0, op) && ggml_are_same_shape(src0, src1);
        case GGML_OP_SILU_BACK:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(op) &&
                   ggml_are_same_shape(src1, op) && ggml_are_same_shape(src1, src0) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_SOFT_MAX_BACK:
            {
                // the kernel indexes rows flat, and it has no ALiBi slope
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
                return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                       max_bias == 0.0f &&
                       ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(op) &&
                       ggml_are_same_shape(src0, op) && ggml_are_same_shape(src1, op);
            }
        case GGML_OP_REPEAT_BACK:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   // dst is what repeats up to src0, the same direction the CPU asserts
                   ggml_can_repeat(op, src0) && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_scalar(op) &&
                   ggml_are_same_shape(src0, src1);
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->src[2] && op->src[2]->type == GGML_TYPE_F32 && ggml_is_scalar(src0) &&
                   ggml_is_contiguous(src1) && ggml_is_contiguous(op->src[2]) && ggml_is_contiguous(op) &&
                   ggml_are_same_shape(src1, op->src[2]) && ggml_are_same_shape(src1, op);
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_OPT_STEP_ADAMW:
            {
                // the update is indexed flat, so every operand must be contiguous and the same shape
                const bool adamw = op->op == GGML_OP_OPT_STEP_ADAMW;
                const ggml_tensor * p = adamw ? op->src[4] : op->src[2];
                bool ok = src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                          p && p->type == GGML_TYPE_F32 &&
                          ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(p) &&
                          ggml_are_same_shape(src0, src1) &&
                          ggml_nelements(p) == (adamw ? 7 : 2) && ggml_nelements(src0) <= UINT32_MAX;
                if (ok && adamw) {
                    for (int i = 2; i <= 3; i++) {
                        ok = ok && op->src[i] && op->src[i]->type == GGML_TYPE_F32 &&
                             ggml_is_contiguous(op->src[i]) && ggml_are_same_shape(src0, op->src[i]);
                    }
                }
                return ok;
            }
        case GGML_OP_SET:
        case GGML_OP_ACC:
            // the CPU asserts the same: src0 and dst are contiguous and the same shape; SET also takes i32 (raw copy)
            if (op->op == GGML_OP_SET && src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32) {
                return ggml_is_contiguous(src0) && ggml_is_contiguous(op) && ggml_are_same_shape(src0, op) &&
                       src1->nb[0] == sizeof(int32_t);
            }
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) && ggml_are_same_shape(src0, op) &&
                   src1->nb[0] == sizeof(float);
        case GGML_OP_SSM_CONV:
            // same layout requirements as the CPU kernel
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) &&
                   src0->nb[1] == src0->ne[0] * sizeof(float) && src1->nb[1] == src1->ne[0] * sizeof(float);
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU: case GGML_GLU_OP_GEGLU: case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_GEGLU_ERF: case GGML_GLU_OP_GEGLU_QUICK: case GGML_GLU_OP_SWIGLU_CLAMP:
                    return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                           src0->type == op->type && (!src1 || src1->type == op->type);
                case GGML_GLU_OP_SWIGLU_OAI:
                    return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && (!src1 || src1->type == GGML_TYPE_F32);
                default:
                    return false;
            }
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && src0->type == op->type &&
                   src1->type == GGML_TYPE_I32 && src0->ne[0] % 2 == 0 &&
                   (!op->src[2] || op->src[2]->type == GGML_TYPE_F32);
        case GGML_OP_SOFT_MAX:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                   (!src1 || src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) &&
                   (!op->src[2] || op->src[2]->type == GGML_TYPE_F32);
        case GGML_OP_FLASH_ATTN_EXT:
            {
                // K/V row lists (ggml_flash_attn_ext_rows): contiguous I32 [n_cols, n_slices]
                if (op->src[5] != nullptr && (op->src[5]->type != GGML_TYPE_I32 || !ggml_is_contiguous(op->src[5]))) {
                    return false;
                }
                // attention bias, dense or indexed (ggml_flash_attn_ext_set_bias: src[6] bias, src[7] indices) is not implemented
                if (ggml_flash_attn_ext_has_bias(op)) {
                    return false;
                }
                // f32/f16/bf16 and q8_0/q4_0/q4_1/q5_0/q5_1/iq4_nl KV, f16 mask, head sizes up to 576 and multiples of 4
                // (32 for the block types); contiguous
                // rows and a contiguous dst
                const ggml_tensor * k = op->src[1];
                const ggml_tensor * v = op->src[2];
                const ggml_tensor * m = op->src[3];
                const ggml_tensor * s = op->src[4];
                auto kv_ok = [](const ggml_tensor * t) {
                    if (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_0 || t->type == GGML_TYPE_Q4_1 ||
                        t->type == GGML_TYPE_Q5_0 || t->type == GGML_TYPE_Q5_1 || t->type == GGML_TYPE_IQ4_NL) {
                        return t->ne[0] <= 576 && t->ne[0] % 32 == 0 && t->nb[1] % ggml_type_size(t->type) == 0 &&
                               t->nb[2] % ggml_type_size(t->type) == 0 && t->nb[3] % ggml_type_size(t->type) == 0;
                    }
                    return (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) &&
                           t->nb[0] == ggml_type_size(t->type) &&
                           t->ne[0] <= 576 && t->ne[0] % 4 == 0;
                };
                return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src0->nb[0] == sizeof(float) &&
                       kv_ok(k) && kv_ok(v) && (!m || (m->type == GGML_TYPE_F16 && m->nb[0] == 2)) &&
                       (!s || s->type == GGML_TYPE_F32) && ggml_is_contiguous(op);
            }
        case GGML_OP_SET_ROWS:
            {
                const uint32_t qk = op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 ||
                                    op->type == GGML_TYPE_Q5_0 || op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_IQ4_NL ? 32 :
                                    op->type == GGML_TYPE_Q2_0 ? 64 : op->type == GGML_TYPE_Q1_0 ? 128 : 0;
                if (qk != 0) {
                    // rows quantized in place (set_rows_q.comp): contiguous dst, contiguous f32 or f16 source rows
                    return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                           (src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32) &&
                           ggml_is_contiguous(op) && src0->nb[0] == ggml_type_size(src0->type) && op->ne[0] % qk == 0 &&
                           ggml_nbytes(op) < (1ull << 31);
                }
                // f32 or f16 rows into f32, f16 or bf16
                return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16) &&
                       (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                       (src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);
            }
        case GGML_OP_GET_ROWS:
            if (src1->type != GGML_TYPE_I32) {
                return false;
            }
            switch (src0->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_BF16:
                    return op->type == GGML_TYPE_F32;
                case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
                case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_TQ2_0: case GGML_TYPE_TQ1_0: case GGML_TYPE_PTQ1_0:
                case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ2_S:
                case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ1_S:
                case GGML_TYPE_IQ1_M: case GGML_TYPE_MXFP4: case GGML_TYPE_Q1_0: case GGML_TYPE_Q2_0:
                case GGML_TYPE_NVFP4:
                    // whole blocks per row, as the matrix-vector kernel reads them
                    return op->type == GGML_TYPE_F32 && src0->ne[0] % ggml_blck_size(src0->type) == 0 &&
                           src0->nb[1] % ggml_type_size(src0->type) == 0 && src0->nb[2] % ggml_type_size(src0->type) == 0 &&
                           src0->nb[3] % ggml_type_size(src0->type) == 0;
                case GGML_TYPE_I32:
                    return op->type == GGML_TYPE_I32;
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
            // weight / activation scales (ggml_mul_mat_ext: src[2] / src[3]; NVFP4 and F8_E4M3 always have one): exp1635
            if (!ggml_opengl_scale_ok(op)) {
                return false;
            }
            // contiguous rows. Float weights (f32 / f16 / bf16): any k, f32 or f16 columns. Q4_0 / Q4_1 / Q5_0 / Q5_1 /
            // Q8_0 / Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / IQ* / MXFP4 / NVFP4 / TQ2_0 / Q1_0 / Q2_0 weights: whole blocks, f32 columns
            if (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_1 || src0->type == GGML_TYPE_Q5_0 ||
                src0->type == GGML_TYPE_Q5_1 || src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_K ||
                src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K ||
                src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_IQ4_NL ||
                src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ2_S ||
                src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS || src0->type == GGML_TYPE_IQ3_XXS ||
                src0->type == GGML_TYPE_IQ1_S || src0->type == GGML_TYPE_IQ1_M || src0->type == GGML_TYPE_MXFP4 ||
                src0->type == GGML_TYPE_TQ2_0 || src0->type == GGML_TYPE_TQ1_0 || src0->type == GGML_TYPE_PTQ1_0 || src0->type == GGML_TYPE_Q1_0 ||
                src0->type == GGML_TYPE_Q2_0 || src0->type == GGML_TYPE_NVFP4) {
                return src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                       src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == ggml_type_size(src1->type) &&
                       src0->ne[0] % ggml_blck_size(src0->type) == 0;
            }
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
                   (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == ggml_type_size(src1->type);
        case GGML_OP_MUL_MAT_ID:
            if (!ggml_opengl_scale_ok(op)) {
                return false;
            }
            // same weight types as MUL_MAT, f32 columns, i32 ids
            if (op->src[2]->type != GGML_TYPE_I32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
                src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != 4 || op->nb[0] != 4) {
                return false;
            }
            switch (src0->type) {
                case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ2_S:
                case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ1_S:
                case GGML_TYPE_IQ1_M: case GGML_TYPE_MXFP4: case GGML_TYPE_TQ2_0: case GGML_TYPE_TQ1_0: case GGML_TYPE_PTQ1_0: case GGML_TYPE_Q1_0:
                case GGML_TYPE_Q2_0: case GGML_TYPE_NVFP4:
                    return src0->ne[0] % ggml_blck_size(src0->type) == 0;
                case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
                    return true;
                default:
                    return false;
            }
        case GGML_OP_TOP_K_MASK: {
            // exp1385: dst is a fresh f16/f32 tensor like the mask; the f16 cells are written through 32-bit atomics (any n_kv)
            const ggml_tensor * tk = op->src[1];
            const ggml_tensor * sc = op->src[2];
            const ggml_tensor * bl = op->src[3];
            const ggml_tensor * ex = op->src[4];
            return (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) && src0->type == op->type &&
                   src0->nb[0] == ggml_type_size(src0->type) && op->nb[0] == ggml_type_size(op->type) &&
                   tk->type == GGML_TYPE_I32 && (!sc || sc->type == GGML_TYPE_F32) && (!bl || bl->type == GGML_TYPE_I32) &&
                   (!ex || ex->type == GGML_TYPE_I32) && ggml_nelements(op) <= UINT32_MAX && ggml_nbytes(op) <= UINT32_MAX &&
                   ggml_nbytes(src0) <= UINT32_MAX && ggml_nbytes(tk) <= UINT32_MAX && (!sc || ggml_nbytes(sc) <= UINT32_MAX) &&
                   (!bl || ggml_nbytes(bl) <= UINT32_MAX) && (!ex || ggml_nbytes(ex) <= UINT32_MAX);
        }
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            // f32 rows, i32 indices, contiguous; rows over 1024 use the bitonic network (TOP_K needs a scratch of
            // one full index row per row)
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 && ggml_is_contiguous(src0) &&
                   ggml_is_contiguous(op) && src0->ne[0] <= (1 << 22) &&
                   (op->op != GGML_OP_TOP_K || src0->ne[0] <= 1024 || ggml_nbytes(src0) <= (1ull << 30));
        default:
            return false;
    }
}

static struct ggml_backend_device_i ggml_backend_opengl_device_i = {
    /* .get_name             = */ ggml_backend_opengl_device_get_name,
    /* .get_description      = */ ggml_backend_opengl_device_get_description,
    /* .get_memory           = */ ggml_backend_opengl_device_get_memory,
    /* .get_type             = */ ggml_backend_opengl_device_get_type,
    /* .get_props            = */ ggml_backend_opengl_device_get_props,
    /* .init_backend         = */ ggml_backend_opengl_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_opengl_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_opengl_device_supports_op,
    /* .supports_buft        = */ ggml_backend_opengl_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

/* Registry: context creation and device initialization */

struct ggml_backend_opengl_reg_context {
    std::vector<std::shared_ptr<gl_device_ctx>> devs;
    std::vector<ggml_backend_device>            devices;
};

static ggml_backend_opengl_reg_context * g_reg_ctx = nullptr;

static void ggml_opengl_atexit() {
    if (!g_reg_ctx) {
        return;
    }
    for (auto & dev : g_reg_ctx->devs) {
        if (dev->stats) {
            ggml_opengl_print_stats(*dev);
        }
    }
}

static std::shared_ptr<gl_device_ctx> ggml_opengl_shared_dev(gl_device_ctx * dev) {
    for (auto & d : g_reg_ctx->devs) {
        if (d.get() == dev) {
            return d;
        }
    }
    GGML_ABORT("ggml_opengl: unknown device context");
}

static void APIENTRY ggml_opengl_debug_cb(GLenum src, GLenum type, GLuint id, GLenum sev, GLsizei, const char * msg, const void *) {
    if (sev == E_DEBUG_SEVERITY_NOTIFICATION) {
        return;
    }
    GGML_LOG_WARN("ggml_opengl: [gl debug] src 0x%x type 0x%x id %u sev 0x%x: %s\n", src, type, id, sev, msg);
}

#ifndef _WIN32
static void ggml_opengl_destroy_context(gl_device_ctx & dev) {
    if (dev.dpy) {
        p_eglMakeCurrent(dev.dpy, nullptr, nullptr, nullptr);
        if (dev.ctx) {
            p_eglDestroyContext(dev.dpy, dev.ctx);
            dev.ctx = nullptr;
        }
        p_eglTerminate(dev.dpy);
        dev.dpy = nullptr;
    }
}

// Surfaceless EGL display (EGL_MESA_platform_surfaceless), core 4.6 .. 4.3 context without a config
// (EGL_KHR_no_config_context) and without a surface (EGL_KHR_surfaceless_context).
// Leaves the new context current on this thread.
static bool ggml_opengl_create_context(gl_device_ctx & dev) {
    if (!g_libegl) {
        g_libegl = dlopen("libEGL.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!g_libegl) {
            GGML_LOG_WARN("ggml_opengl: libEGL.so.1 not found, no OpenGL device\n");
            return false;
        }
#define GGML_EGL_LOAD(ret, name, args) p_##name = (ret (*) args) dlsym(g_libegl, #name);
        GGML_EGL_FUNCS(GGML_EGL_LOAD)
#undef GGML_EGL_LOAD
    }
#define GGML_EGL_CHECK(ret, name, args) \
    if (!p_##name) { GGML_LOG_WARN("ggml_opengl: libEGL has no %s, no OpenGL device\n", #name); return false; }
    GGML_EGL_FUNCS(GGML_EGL_CHECK)
#undef GGML_EGL_CHECK
    dev.dpy = p_eglGetPlatformDisplay(E_EGL_PLATFORM_SURFACELESS_MESA, nullptr, nullptr);
    EGLint major = 0, minor = 0;
    if (!dev.dpy || !p_eglInitialize(dev.dpy, &major, &minor)) {
        GGML_LOG_WARN("ggml_opengl: no surfaceless EGL display (error 0x%x), no OpenGL device\n", (unsigned) p_eglGetError());
        dev.dpy = nullptr;
        return false;
    }
    const char * exts = p_eglQueryString(dev.dpy, E_EGL_EXTENSIONS);
    if (!exts || !strstr(exts, "EGL_KHR_no_config_context") || !strstr(exts, "EGL_KHR_surfaceless_context") ||
        !p_eglBindAPI(E_EGL_OPENGL_API)) {
        GGML_LOG_WARN("ggml_opengl: EGL %d.%d lacks desktop GL, no_config or surfaceless contexts\n", major, minor);
        ggml_opengl_destroy_context(dev);
        return false;
    }
    const int vers[][2] = { { 4, 6 }, { 4, 5 }, { 4, 4 }, { 4, 3 } };
    for (const auto & v : vers) {
        const EGLint attr[] = { E_EGL_CONTEXT_MAJOR_VERSION, v[0], E_EGL_CONTEXT_MINOR_VERSION, v[1],
                                E_EGL_CONTEXT_OPENGL_PROFILE_MASK, E_EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                                E_EGL_CONTEXT_OPENGL_DEBUG, dev.debug ? 1 : 0, E_EGL_NONE };
        dev.ctx = p_eglCreateContext(dev.dpy, nullptr, nullptr, attr);
        if (dev.ctx) {
            break;
        }
    }
    if (!dev.ctx || !p_eglMakeCurrent(dev.dpy, nullptr, nullptr, dev.ctx)) {
        GGML_LOG_WARN("ggml_opengl: no core 4.3+ context (EGL error 0x%x)\n", (unsigned) p_eglGetError());
        ggml_opengl_destroy_context(dev);
        return false;
    }
    return true;
}
#else
static LRESULT CALLBACK ggml_opengl_wndproc(HWND h, UINT m, WPARAM w, LPARAM l) {
    return DefWindowProcA(h, m, w, l);
}

static void ggml_opengl_destroy_context(gl_device_ctx & dev) {
    wglMakeCurrent(nullptr, nullptr);
    if (dev.ctx) {
        wglDeleteContext(dev.ctx);
        dev.ctx = nullptr;
    }
    if (dev.dc) {
        ReleaseDC(dev.hwnd, dev.dc);
        dev.dc = nullptr;
    }
    if (dev.hwnd) {
        DestroyWindow(dev.hwnd);
        dev.hwnd = nullptr;
    }
}

// Hidden window, legacy context (to get wglCreateContextAttribsARB), then a core 4.6 .. 4.3 context.
// Leaves the new context current on this thread.
static bool ggml_opengl_create_context(gl_device_ctx & dev) {
    g_opengl32 = LoadLibraryA("opengl32.dll");
    HINSTANCE inst = nullptr;
    GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       (LPCSTR) &ggml_opengl_wndproc, &inst);
    WNDCLASSA wc     = {};
    wc.style         = CS_OWNDC;
    wc.lpfnWndProc   = ggml_opengl_wndproc;
    wc.hInstance     = inst;
    wc.lpszClassName = "ggml_opengl";
    if (!RegisterClassA(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
        GGML_LOG_WARN("ggml_opengl: RegisterClass failed (error %lu)\n", (unsigned long) GetLastError());
        return false;
    }
    dev.hwnd = CreateWindowA("ggml_opengl", "ggml_opengl", WS_OVERLAPPEDWINDOW, 0, 0, 64, 64, nullptr, nullptr, inst, nullptr);
    dev.dc   = dev.hwnd ? GetDC(dev.hwnd) : nullptr;
    if (!dev.dc) {
        GGML_LOG_WARN("ggml_opengl: hidden window creation failed (error %lu)\n", (unsigned long) GetLastError());
        ggml_opengl_destroy_context(dev);
        return false;
    }
    PIXELFORMATDESCRIPTOR pfd = {};
    pfd.nSize      = sizeof(pfd);
    pfd.nVersion   = 1;
    pfd.dwFlags    = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pfd.iPixelType = PFD_TYPE_RGBA;
    pfd.cColorBits = 32;
    const int pf = ChoosePixelFormat(dev.dc, &pfd);
    if (!pf || !SetPixelFormat(dev.dc, pf, &pfd)) {
        GGML_LOG_WARN("ggml_opengl: no pixel format (error %lu)\n", (unsigned long) GetLastError());
        ggml_opengl_destroy_context(dev);
        return false;
    }
    HGLRC legacy = wglCreateContext(dev.dc);
    if (!legacy || !wglMakeCurrent(dev.dc, legacy)) {
        GGML_LOG_WARN("ggml_opengl: wglCreateContext failed (error %lu)\n", (unsigned long) GetLastError());
        if (legacy) {
            wglDeleteContext(legacy);
        }
        ggml_opengl_destroy_context(dev);
        return false;
    }
    const char * renderer = (const char *) glGetString(GL_RENDERER);
    if (!renderer || strstr(renderer, "GDI Generic")) {
        // Microsoft's GL 1.1 software renderer: no vendor driver in this session
        GGML_LOG_WARN("ggml_opengl: only the GDI Generic software renderer is available, no OpenGL device\n");
        wglMakeCurrent(nullptr, nullptr);
        wglDeleteContext(legacy);
        ggml_opengl_destroy_context(dev);
        return false;
    }
    typedef HGLRC (WINAPI * create_attribs_t)(HDC, HGLRC, const int *);
    auto create_attribs = (create_attribs_t) (void *) ggml_opengl_get_proc("wglCreateContextAttribsARB");
    const int vers[][2] = { { 4, 6 }, { 4, 5 }, { 4, 4 }, { 4, 3 } };
    for (const auto & v : vers) {
        if (!create_attribs) {
            break;
        }
        const int attr[] = { E_WGL_CONTEXT_MAJOR_VERSION, v[0], E_WGL_CONTEXT_MINOR_VERSION, v[1],
                             E_WGL_CONTEXT_FLAGS, dev.debug ? E_WGL_CONTEXT_DEBUG_BIT : 0,
                             E_WGL_CONTEXT_PROFILE_MASK, E_WGL_CONTEXT_CORE_BIT, 0 };
        dev.ctx = create_attribs(dev.dc, nullptr, attr);
        if (dev.ctx) {
            break;
        }
    }
    wglMakeCurrent(nullptr, nullptr);
    wglDeleteContext(legacy);
    if (!dev.ctx || !wglMakeCurrent(dev.dc, dev.ctx)) {
        GGML_LOG_WARN("ggml_opengl: no core 4.3+ context on %s (%s)\n", renderer,
                      create_attribs ? "wglCreateContextAttribsARB failed" : "no wglCreateContextAttribsARB");
        ggml_opengl_destroy_context(dev);
        return false;
    }
    return true;
}
#endif

static bool ggml_opengl_init_device(gl_device_ctx & dev, ggml_backend_dev_t ggml_dev) {
    dev.debug = ggml_opengl_getenv("DEBUG") != nullptr;
    dev.stats = ggml_opengl_getenv("STATS") != nullptr;
    dev.profile = ggml_opengl_getenv("PROFILE") != nullptr;
    dev.trace   = ggml_opengl_getenv("TRACE") != nullptr;
#ifdef GGML_OPENGL_TRACE_DEFAULT
    // diagnostic builds for the test boxes, whose launcher cannot set environment variables
    dev.trace = true;
#endif
#ifdef GGML_OPENGL_PROFILE_DEFAULT
    // diagnostic builds for the test boxes, whose launcher cannot set environment variables
    dev.profile = true;
#endif
    dev.stats   = dev.stats || dev.profile;
    if (!ggml_opengl_create_context(dev)) {
        return false;
    }
    if (ggml_opengl_load_funcs() != 0) {
        GGML_LOG_WARN("ggml_opengl: required GL functions missing, no OpenGL device\n");
        ggml_opengl_destroy_context(dev);
        return false;
    }
    dev.desc    = (const char *) glGetString(GL_RENDERER);
    dev.version = (const char *) glGetString(GL_VERSION);
    // Moore Threads: the driver's compiler aborts on the tiled matmul's barriers inside a loop, with a runtime or a
    // constant bound ("LLVM ERROR: barrierOp in dynamic branch", exp43/exp44), so the tiled matmul runs its k loop
    // as one dispatch per 4 tiles there (exp91); mul_mat_id stays on the mat-vec kernel
    if (dev.desc.find("Moore Threads") != std::string::npos) {
        dev.tiled_ksplit = 4;
        dev.mv_split     = true;
    }
    // Intel Iris Xe: 4 threads per row instead of up to 256 write 49 to 55 % faster, 8 and 2 are slower than 4 (exp1674)
    if (dev.desc.find("Intel") != std::string::npos) {
        dev.max_tpr = 4;
    }
    if (const char * env = ggml_opengl_getenv("MV_SPLIT")) {
        dev.mv_split = atoi(env) != 0;
    }
    if (dev.desc.find("AMD") != std::string::npos || dev.desc.find("Radeon") != std::string::npos) {
        dev.tile_m = 128;
    }
    if (const char * env = ggml_opengl_getenv("TILE_M")) {
        dev.tile_m = atoi(env) == 128 ? 128u : 64u;
    }
    if (const char * env = ggml_opengl_getenv("TILE_N")) {
        dev.tile_n = atoi(env) == 64 ? 64u : 32u;
    }
    if (const char * env = ggml_opengl_getenv("Q5K_STAGE")) {
        dev.q5k_stage = atoi(env) != 0;
    }
    if (const char * env = ggml_opengl_getenv("Q3K_STAGE")) {
        dev.q3k_stage = atoi(env) != 0;
    }

    std::map<std::string, bool> exts;
    GLint n_ext = 0;
    glGetIntegerv(E_NUM_EXTENSIONS, &n_ext);
    for (GLint i = 0; i < n_ext; i++) {
        exts[(const char *) p_glGetStringi(GL_EXTENSIONS, (GLuint) i)] = true;
    }
    dev.ati_meminfo = exts.count("GL_ATI_meminfo") != 0;
    dev.nvx_meminfo = exts.count("GL_NVX_gpu_memory_info") != 0;

    GLint cflags = 0;
    glGetIntegerv(E_CONTEXT_FLAGS, &cflags);
    if (dev.debug && (cflags & E_CONTEXT_FLAG_DEBUG_BIT) && p_glDebugMessageCallback) {
        glEnable(E_DEBUG_OUTPUT);
        glEnable(E_DEBUG_OUTPUT_SYNCHRONOUS);
        p_glDebugMessageCallback(ggml_opengl_debug_cb, nullptr);
    }

    // parallel compilation: all cores, the driver decides how many threads that is
    if (p_glMaxShaderCompilerThreadsARB && exts.count("GL_ARB_parallel_shader_compile")) {
        p_glMaxShaderCompilerThreadsARB(0xFFFFFFFFu);
        dev.parallel = true;
    } else if (p_glMaxShaderCompilerThreadsKHR && exts.count("GL_KHR_parallel_shader_compile")) {
        p_glMaxShaderCompilerThreadsKHR(0xFFFFFFFFu);
        dev.parallel = true;
    }
    GLint n_formats = 0;
    glGetIntegerv(E_NUM_PROGRAM_BINARY_FORMATS, &n_formats);
    dev.prog_binary = n_formats > 0 && p_glGetProgramBinary && p_glProgramBinary;

    // one SSBO binding cannot be larger than MAX_SHADER_STORAGE_BLOCK_SIZE, so neither can one buffer
    long long max_block = 0;
    p_glGetInteger64v(E_MAX_SHADER_STORAGE_BLOCK_SIZE, &max_block);
    GLint max_bind = 0;
    glGetIntegerv(E_MAX_COMPUTE_SHADER_STORAGE_BLOCKS, &max_bind);
    dev.max_ssbo = std::max<int32_t>(8, max_bind);
    GLint ssbo_align = 0, ubo_align = 0;
    glGetIntegerv(E_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &ssbo_align);
    glGetIntegerv(E_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &ubo_align);
    // the tensor binding alignment is a power of two (mask arithmetic); drivers report powers of two
    while (dev.bind_align < (size_t) ssbo_align) {
        dev.bind_align *= 2;
    }
    GGML_ASSERT(ssbo_align <= 0 || dev.bind_align % (size_t) ssbo_align == 0);
    if (ubo_align > 0) {
        dev.param_slot = CEIL_DIV((size_t) GGML_GL_PARAM_SLOT_SIZE, (size_t) ubo_align) * (size_t) ubo_align;
    }
    dev.max_alloc = ((size_t) std::max(0ll, max_block) & ~(dev.bind_align - 1));
    dev.max_alloc = dev.max_alloc > GGML_GL_BUFFER_SLACK + dev.bind_align ? dev.max_alloc - GGML_GL_BUFFER_SLACK - dev.bind_align : 0;
    if (const char * env = ggml_opengl_getenv("MAX_ALLOC_MB")) {
        dev.max_alloc = std::min(dev.max_alloc, (size_t) atoll(env) * 1024 * 1024);
    }
    if (dev.max_alloc == 0) {
        GGML_LOG_WARN("ggml_opengl: MAX_SHADER_STORAGE_BLOCK_SIZE is %lld, no OpenGL device\n", max_block);
        ggml_opengl_destroy_context(dev);
        return false;
    }
    if (const char * env = ggml_opengl_getenv("TILED")) {
        dev.tiled_min_cols = (uint32_t) std::max(0, atoi(env));
        dev.tiled_mmid_min_cols = dev.tiled_min_cols;   // as before exp356: one switch for both gates
    }
    if (const char * env = ggml_opengl_getenv("MV_MULTI")) {
        dev.mv_multi = atoi(env) != 0;
    }
    // exp364: dense tiled gate per device x weight type, from the exp352/353/356/357/358 llama-bench sweeps (t/s, n = columns).
    // GGML_OPENGL_TILED (any value) switches the table off and sets one gate for every type as before.
    // Intel Iris Xe: tiled wins from 5 columns for Q4_0, Q8_0, Q4_K, Q6_K (granite +41..66%, LFM x8..17).
    // AMD (R9700): Q6_K and Q8_0 win from 5; with the multi-column mat-vec on Q8_0 crosses at 16 and Q4_0 only at ~40 (exp357);
    // Q4_0 and Q4_K without it lose to the mat-vec up to 15 columns. Other types keep the default gate (not measured).
    if (!ggml_opengl_getenv("TILED")) {
        const bool intel = dev.desc.find("Intel") != std::string::npos;
        const bool amd   = dev.desc.find("AMD") != std::string::npos || dev.desc.find("Radeon") != std::string::npos;
        if (intel) {
            for (ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
                dev.tiled_type_cols[t] = 5;
            }
        } else if (amd) {
            dev.tiled_type_cols[GGML_TYPE_Q6_K] = 5;
            dev.tiled_type_cols[GGML_TYPE_Q8_0] = dev.mv_multi ? 16 : 5;
            if (dev.mv_multi) {
                dev.tiled_type_cols[GGML_TYPE_Q4_0] = 40;
            }
        }
    }
    if (const char * env = ggml_opengl_getenv("TILED_MMID")) {
        dev.tiled_mmid_min_cols = (uint32_t) std::max(0, atoi(env));
    }
    if (const char * env = ggml_opengl_getenv("KSPLIT")) {
        const int v = atoi(env);
        dev.tiled_ksplit = v == 1 || v == 2 || v == 4 || v == 8 ? (uint32_t) v : 0;
    }
    if (const char * env = ggml_opengl_getenv("NO_FUSE")) {
        dev.no_fuse = atoi(env) != 0;
    }
    if (const char * env = ggml_opengl_getenv("MV_COLS")) {
        dev.mv_cols = atoi(env) == 8 ? 8 : 4;
    }
    if (const char * env = ggml_opengl_getenv("MAX_TPR")) {
        // power of two in 1..WG_SIZE
        const int v = atoi(env);
        dev.max_tpr = 1;
        while (dev.max_tpr * 2 <= (uint32_t) std::max(1, std::min(v, GGML_GL_WG_SIZE))) {
            dev.max_tpr *= 2;
        }
    }

    const char * many = ggml_opengl_getenv("MANY_READBACKS");
    if (p_glBufferStorage && p_glMapBufferRange && p_glFenceSync && p_glClientWaitSync && p_glDeleteSync && !(many && atoi(many) == 0)) {
        const GLbitfield flags = E_MAP_READ_BIT | E_MAP_PERSISTENT_BIT | E_MAP_COHERENT_BIT;
        p_glGenBuffers(1, &dev.tail_buf);
        p_glBindBuffer(E_COPY_WRITE_BUFFER, dev.tail_buf);
        p_glBufferStorage(E_COPY_WRITE_BUFFER, GGML_GL_TAIL_SIZE, nullptr, flags | E_CLIENT_STORAGE_BIT);
        if (glGetError() == GL_NO_ERROR) {
            dev.tail_map = (uint8_t *) p_glMapBufferRange(E_COPY_WRITE_BUFFER, 0, GGML_GL_TAIL_SIZE, flags);
        }
        while (glGetError() != GL_NO_ERROR) {
        }
    }

    p_glGenBuffers(1, &dev.ubo);
    p_glBindBuffer(E_UNIFORM_BUFFER, dev.ubo);
    const size_t ubo_size = dev.param_slot * GGML_GL_PARAM_SLOT_COUNT;
    const char * persist  = ggml_opengl_getenv("PARAM_PERSIST");
    if (p_glBufferStorage && p_glMapBufferRange && p_glFenceSync && p_glClientWaitSync && p_glDeleteSync &&
        !(persist && atoi(persist) == 0)) {
        const GLbitfield flags = E_MAP_WRITE_BIT | E_MAP_PERSISTENT_BIT | E_MAP_COHERENT_BIT;
        p_glBufferStorage(E_UNIFORM_BUFFER, (ptrdiff_t) ubo_size, nullptr, flags);
        if (glGetError() == GL_NO_ERROR) {
            dev.ubo_map = (uint8_t *) p_glMapBufferRange(E_UNIFORM_BUFFER, 0, (ptrdiff_t) ubo_size, flags);
        }
        if (!dev.ubo_map) {
            // storage is immutable once set: start over with a new buffer
            while (glGetError() != GL_NO_ERROR) {
            }
            p_glDeleteBuffers(1, &dev.ubo);
            p_glGenBuffers(1, &dev.ubo);
            p_glBindBuffer(E_UNIFORM_BUFFER, dev.ubo);
        }
    }
    if (!dev.ubo_map) {
        p_glBufferData(E_UNIFORM_BUFFER, (ptrdiff_t) ubo_size, nullptr, E_DYNAMIC_DRAW);
    }
    if (glGetError() != GL_NO_ERROR) {
        GGML_LOG_WARN("ggml_opengl: parameter buffer allocation failed, no OpenGL device\n");
        ggml_opengl_destroy_context(dev);
        return false;
    }

    if (dev.stats) {
        static bool registered = false;
        if (!registered) {
            registered = true;
            atexit(ggml_opengl_atexit);
        }
    }

    dev.buft = {
        /* .iface = */ {
            /* .get_name       = */ ggml_backend_opengl_buffer_type_get_name,
            /* .alloc_buffer   = */ ggml_backend_opengl_buffer_type_alloc_buffer,
            /* .alloc_buffer_n = */ NULL,
            /* .get_alignment  = */ ggml_backend_opengl_buffer_type_get_alignment,
            /* .get_max_size   = */ ggml_backend_opengl_buffer_type_get_max_size,
            /* .get_alloc_size = */ NULL,
            /* .get_alloc_size_n = */ NULL,
            /* .is_host        = */ NULL,
        },
        /* .device  = */ ggml_dev,
        /* .context = */ &dev,
    };

    ggml_opengl_prewarm(dev);
    if (dev.debug) {
        ggml_opengl_check_error("device init");
    }
    GGML_LOG_WARN("ggml_opengl: %s = %s | %s | GLSL %s | max buffer %zu MiB | SSBO align %d | parallel compile %s | "
                  "program binaries %s | build %s %s\n",
                  dev.name.c_str(), dev.desc.c_str(), dev.version.c_str(),
                  (const char *) glGetString(E_SHADING_LANGUAGE_VERSION), dev.max_alloc >> 20, ssbo_align,
                  dev.parallel ? "yes" : "no", dev.prog_binary ? "yes" : "no", __DATE__, __TIME__);
    {
        // raw vendor memory info (KiB), the source of get_memory; none -> get_memory reports 4 GiB
        GLint nvx_total = -1, nvx_avail = -1, ati[4] = { -1, -1, -1, -1 };
        if (dev.nvx_meminfo) {
            glGetIntegerv(E_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX, &nvx_total);
            glGetIntegerv(E_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX, &nvx_avail);
        }
        if (dev.ati_meminfo) {
            glGetIntegerv(E_VBO_FREE_MEMORY_ATI, ati);
        }
        GGML_LOG_INFO("ggml_opengl: %s meminfo: NVX %s dedicated %d KiB avail %d KiB | ATI %s vbo free %d KiB largest %d KiB\n",
                      dev.name.c_str(), dev.nvx_meminfo ? "yes" : "no", nvx_total, nvx_avail,
                      dev.ati_meminfo ? "yes" : "no", ati[0], ati[1]);
    }
    // other threads make the context current when they need it
    ggml_opengl_release_current(dev);
    return true;
}

#ifdef _WIN32
static int __cdecl ggml_opengl_process_exit() {
    if (g_reg_ctx) {
        for (auto & dev : g_reg_ctx->devs) {
            std::lock_guard<std::recursive_mutex> lock(dev->mutex);
            ggml_opengl_destroy_context(*dev);
        }
    }
    return 0;
}
#endif

static void ggml_opengl_enumerate(ggml_backend_opengl_reg_context & reg_ctx, ggml_backend_reg_t reg) {
    // WGL gives one context on the driver of the primary display: one device
    auto dev  = std::make_shared<gl_device_ctx>();
    dev->name = GGML_OPENGL_NAME "0";
    reg_ctx.devs.push_back(dev);
    reg_ctx.devices.reserve(1);
    reg_ctx.devices.push_back({
        /* .iface   = */ ggml_backend_opengl_device_i,
        /* .reg     = */ reg,
        /* .context = */ dev.get(),
    });
    if (!ggml_opengl_init_device(*dev, &reg_ctx.devices.back())) {
        reg_ctx.devices.clear();
        reg_ctx.devs.clear();
        return;
    }
    // At ExitProcess the loader detaches the ICD (loaded last) before OPENGL32, whose own detach then cleans up
    // live contexts through the detached ICD: a call to 0 on the MTT S80 (exp33). Delete the contexts in the
    // process exit handlers instead, which run before ExitProcess; a DLL's own atexit only runs at its detach.
    // Pin this DLL so the handler cannot outlive it.
#ifdef _WIN32
    HMODULE self = nullptr;
    auto crt_onexit = (_onexit_t (__cdecl *)(_onexit_t)) (void *) GetProcAddress(GetModuleHandleA("msvcrt.dll"), "_onexit");
    if (crt_onexit && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                                         (LPCSTR) &ggml_opengl_process_exit, &self)) {
        crt_onexit(ggml_opengl_process_exit);
    }
#endif
}

static const char * ggml_backend_opengl_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_OPENGL_NAME;
}

static size_t ggml_backend_opengl_reg_get_device_count(ggml_backend_reg_t reg) {
    auto * ctx = (ggml_backend_opengl_reg_context *) reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_opengl_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    auto * ctx = (ggml_backend_opengl_reg_context *) reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return &ctx->devices[index];
}

static const struct ggml_backend_reg_i ggml_backend_opengl_reg_i = {
    /* .get_name         = */ ggml_backend_opengl_reg_get_name,
    /* .get_device_count = */ ggml_backend_opengl_reg_get_device_count,
    /* .get_device       = */ ggml_backend_opengl_reg_get_device,
    /* .get_proc_address = */ NULL,
};

ggml_backend_reg_t ggml_backend_opengl_reg() {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    // leaked on purpose: GL objects must not be torn down during static destruction
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_opengl_reg_i,
        /* .context     = */ nullptr,
    };
    if (g_reg_ctx == nullptr) {
        g_reg_ctx   = new ggml_backend_opengl_reg_context();
        reg.context = g_reg_ctx;
        ggml_opengl_enumerate(*g_reg_ctx, &reg);
    }
    return &reg;
}

ggml_backend_t ggml_backend_opengl_init(int device) {
    ggml_backend_reg_t reg = ggml_backend_opengl_reg();
    if (device < 0 || (size_t) device >= ggml_backend_reg_dev_count(reg)) {
        return nullptr;
    }
    return ggml_backend_opengl_device_init_backend(ggml_backend_reg_dev_get(reg, device), nullptr);
}

GGML_BACKEND_DL_IMPL(ggml_backend_opengl_reg)
