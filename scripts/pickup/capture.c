/*
 * Offscreen recording adapter for ioquake3 renderer API 8 on Linux x86-64.
 * The standard renderer receives each original frame and draws the entire scene.
 * Capture the pixels after EndFrame on the same monotonic clock as the controllers.
 */
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

/* Prefix of the API 8 refexport table through EndFrame. All earlier callbacks
 * are untouched. Both the compiler and ioquake3 use the Linux x86-64 ABI. */
typedef void (*Callback)(void);
typedef void (*EndFrame)(int *, int *);
typedef struct {
    Callback before_end_frame[21];
    EndFrame end_frame;
} Renderer;
typedef Renderer *(*StartRenderer)(int, void *);
typedef void (*ReadPixels)(int, int, int, int, unsigned int, unsigned int, void *);
extern void *SDL_GL_GetProcAddress(const char *);

static const unsigned int GL_RGB_FORMAT = 0x1907;
static const unsigned int GL_BYTE_TYPE = 0x1401;
static const long CAPTURE_INTERVAL_NS = 22000000L;  /* 22 ms lower bound between reads */
static unsigned char image[WIDTH * HEIGHT * 3];
static EndFrame finish;
static ReadPixels pixels;
static FILE *video, *stamps;
static long next_frame;
static int stopped;

static void stop_capture(void) {
    if (video) fclose(video);
    if (stamps) fclose(stamps);
    stopped = 1;
}

static void record_frame(int *front_ms, int *back_ms) {
    finish(front_ms, back_ms);
    if (stopped) return;
    if (!video) {
        if (access("record", F_OK)) return;
        pixels = (ReadPixels)SDL_GL_GetProcAddress("glReadPixels");
        video = fopen("frames.rgb", "wb");
        stamps = fopen("stamps", "w");
        if (!pixels || !video || !stamps) {
            fputs("Unable to open native framebuffer capture.\n", stderr);
            stop_capture();
            return;
        }
    }
    if (!access("stop", F_OK)) {
        stop_capture();
        return;
    }

    struct timespec timestamp;
    if (clock_gettime(CLOCK_MONOTONIC, &timestamp)) return;
    long now = timestamp.tv_sec * 1000000000L + timestamp.tv_nsec;
    if (now < next_frame) return;
    next_frame = now + CAPTURE_INTERVAL_NS;
    pixels(0, 0, WIDTH, HEIGHT, GL_RGB_FORMAT, GL_BYTE_TYPE, image);
    if (fwrite(image, sizeof(image), 1, video) != 1 ||
        fprintf(stamps, "%ld\n", now) < 0 || fflush(stamps)) {
        fputs("Unable to write native framebuffer capture.\n", stderr);
        stop_capture();
    }
}

Renderer *GetRefAPI(int version, void *imports) {
    const char *path = getenv("LOOP_RENDERER");
    if (version != 8 || !path) return NULL;
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) return NULL;
    StartRenderer start = (StartRenderer)dlsym(lib, "GetRefAPI");
    if (!start) return NULL;
    Renderer *api = start(version, imports);
    if (!api || !api->end_frame) return NULL;
    finish = api->end_frame;
    api->end_frame = record_frame;
    return api;
}
