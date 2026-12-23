// abp_turbo: in-process control layer for Afterbirth+ v1.06.T1 Linux (isaac.x64,
// Steam build 22878971, original sha256 4cf33d83...1f0f15). Loaded with LD_PRELOAD;
// patches nothing on disk. Addresses come from the exported .dynsym of that build.
//
// Frame loop (main 0x4ef000): glfwGetTime -> IsaacUpdate -> IsaacRender -> limiter.
// The limiter nanosleeps (1/60 s - elapsed - 1 ms) at 0x4ef281 and then spins on
// glfwGetTime until 1/60 s has passed. Manager::Update runs game logic on every other
// iteration (counter g_Manager+0xf2d0), i.e. 30 logic frames per 60 loop iterations.
//
// ABP_TURBO=1       virtual clock: time reads made by game code (return address inside
//                   the executable's .text) see a frozen virtual CLOCK_MONOTONIC/REALTIME;
//                   it advances by exactly one loop period (16,666,667 ns) when main's
//                   limiter calls nanosleep, which then returns at once. Reads never advance
//                   it. Other threads/libraries (Steam, OpenAL, GL driver) keep real time.
//                   Safety valve: 200000 game reads without a tick (a spin outside the
//                   normal limiter, e.g. video playback) advance one period and are counted.
// ABP_RENDER_EVERY  N>0 renders every Nth loop iteration, 0 never, unset = every iteration.
//                   Implemented by redirecting main's `call IsaacRender` (0x4ef141).
// ABP_STATS=path    appends one counter line per ABP_STATS_MS real milliseconds (default 1000).
// ABP_PROF=path     SIGPROF sampler of the main thread (see prof_* below).
// ABP_FIXED_TIME=N  game-code calls of time() return N (InitRandomNumbers seeds the global
//                   MT19937 behind RandomU32 with it) and the virtual clock starts at N s, so two
//                   runs with the same inputs can be compared frame by frame.
// ABP_NULLGL=1      null drawing: the statically linked libepoxy dispatch pointers of calls that
//                   only produce pixels (draws, clears, sub-image/buffer updates, copies, blits,
//                   flush/finish, glXSwapBuffers) are replaced by a no-op before main(). The window,
//                   GL context, object creation, state, queries and read-backs stay real. Logic that
//                   runs inside render-to-texture passes (e.g. EntityList::Update removing floor
//                   decals after baking them) still runs; only the pixels are skipped.
// ABP_NULLGL_LIST   file of further GL names (no epoxy_ prefix) to replace by the no-op; only
//                   for functions that return void and write no output the game reads.
// ABP_GLCOUNT       GL call census per libepoxy entry, split outside / inside IsaacRender
//                   (see install_gl_hooks).
// getenv("ABP_RESEED:<n>") from game code (the Lua bridge's os.getenv) reseeds the global MT19937
//                   with init_genrand(n) and returns "1"; nothing is looked up. InitRandomNumbers
//                   seeds it only once, at startup, and Monstro's AI (Random/RandomU32/
//                   RandomUnitVector) and the render path draw from it, so an episode reset
//                   needs this to be reproducible. Always active in the game process.
//
// Build: gcc -shared -fPIC -O2 -Wall -o libabp_turbo.so abp_turbo.c -ldl

#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#define GAME_TEXT_LO 0x4ead80UL
#define GAME_TEXT_HI 0x94da04UL
#define GAME_MAIN 0x4ef000UL
#define MAIN_NANOSLEEP_RET 0x4ef286UL
#define MAIN_CALL_RENDER 0x4ef141UL
#define ISAAC_RENDER 0x71dcb0UL
#define G_GAME 0xdbafb0UL
#define G_MANAGER 0xdbc4b0UL
#define GAME_FRAMECOUNT 0x1f5db4UL
#define GAME_FRAMECOUNT2 0x1f5db8UL
#define MANAGER_LOOPCOUNT 0xf2d0UL
#define FRAME_NS 16666667ULL
#define VALVE_READS 200000UL
#define INIT_GENRAND 0x86aa90UL

typedef int (*clock_gettime_fn)(clockid_t, struct timespec *);
typedef int (*gettimeofday_fn)(struct timeval *, void *);
typedef int (*nanosleep_fn)(const struct timespec *, struct timespec *);
typedef time_t (*time_fn)(time_t *);
typedef int (*start_main_fn)(int (*)(int, char **, char **), int, char **,
                             void (*)(void), void (*)(void), void (*)(void), void *);

static clock_gettime_fn real_clock_gettime;
static gettimeofday_fn real_gettimeofday;
static nanosleep_fn real_nanosleep;
static time_fn real_time;
static long long fixed_time = -1;

static int turbo;
static long render_every = 1;
static const char *stats_path;
static volatile uint64_t v_mono_ns;
static int64_t realtime_offset_ns;
static uint64_t ticks, iterations, renders, valve_ticks, reads_since_tick;
static uint64_t real_start_ns, real_last_stats_ns;
static int render_patched;
static volatile uint64_t swaps_skipped;
static volatile uint64_t gl_bank;   // 0 outside IsaacRender, 8 inside (byte offset into census pairs)
static int x11_cache;
static volatile uint64_t x_gwa, x_tc, x_pending, x_cached;
static __thread int is_main_thread;
static uint64_t stats_interval_ns = 1000000000ULL;

// ABP_PROF=path: SIGPROF sampler (1 kHz of process CPU time). Main-thread RIPs are appended
// to path as raw little-endian uint64 on every stats write; path.maps is refreshed with
// /proc/self/maps at each write. The stats line's prof= field gives the sample index at that time.
#define PROF_CAP (1u << 20)
static const char *prof_path;
static uint64_t prof_samples[PROF_CAP];
static volatile uint32_t prof_count, prof_flushed;
static volatile uint64_t prof_other_threads;

static uint64_t real_ns(clockid_t id) {
    struct timespec ts;
    real_clock_gettime(id, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline int from_game(void *ret) {
    uintptr_t r = (uintptr_t)ret;
    return r >= GAME_TEXT_LO && r < GAME_TEXT_HI;
}

static void resolve(void) {
    if (!real_clock_gettime) {
        real_clock_gettime = (clock_gettime_fn)dlsym(RTLD_NEXT, "clock_gettime");
        real_gettimeofday = (gettimeofday_fn)dlsym(RTLD_NEXT, "gettimeofday");
        real_nanosleep = (nanosleep_fn)dlsym(RTLD_NEXT, "nanosleep");
        real_time = (time_fn)dlsym(RTLD_NEXT, "time");
    }
}

static uint32_t read_u32(uintptr_t global, uintptr_t field) {
    uintptr_t obj = *(volatile uintptr_t *)global;
    return obj ? *(volatile uint32_t *)(obj + field) : 0;
}

static void prof_flush(void);
static void prof_dump_maps(void);
static void glcount_flush(double real_s);

static void write_stats(int force) {
    if (!stats_path) {
        return;
    }
    uint64_t now = real_ns(CLOCK_MONOTONIC);
    if (!force && now - real_last_stats_ns < stats_interval_ns) {
        return;
    }
    real_last_stats_ns = now;
    prof_flush();
    glcount_flush((now - real_start_ns) / 1e9);
    char buf[512];
    int n = snprintf(buf, sizeof buf,
        "real_s=%.3f ticks=%llu iterations=%llu renders=%llu valve_ticks=%llu virtual_s=%.3f "
        "game_frames=%u game_frames2=%u manager_loops=%u turbo=%d render_every=%ld patched=%d "
        "prof=%u prof_other=%llu swaps_skipped=%llu x_gwa=%llu x_tc=%llu x_pending=%llu x_cached=%llu\n",
        (now - real_start_ns) / 1e9, (unsigned long long)ticks, (unsigned long long)iterations,
        (unsigned long long)renders, (unsigned long long)valve_ticks,
        turbo ? (double)(int64_t)(v_mono_ns - (fixed_time >= 0 ? (uint64_t)fixed_time * 1000000000ULL : real_start_ns)) / 1e9 : 0.0,
        read_u32(G_GAME, GAME_FRAMECOUNT), read_u32(G_GAME, GAME_FRAMECOUNT2),
        read_u32(G_MANAGER, MANAGER_LOOPCOUNT), turbo, render_every, render_patched,
        (unsigned)prof_count, (unsigned long long)prof_other_threads, (unsigned long long)swaps_skipped,
        (unsigned long long)x_gwa, (unsigned long long)x_tc, (unsigned long long)x_pending,
        (unsigned long long)x_cached);
    int fd = open(stats_path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
        if (write(fd, buf, (size_t)n) != n) {
            perror("ABP_TURBO stats");
        }
        close(fd);
    }
}

static void prof_handler(int sig, siginfo_t *info, void *ctx) {
    (void)sig; (void)info;
    if (!is_main_thread) {
        prof_other_threads++;
        return;
    }
    uint32_t i = prof_count;
    if (i < PROF_CAP) {
        prof_samples[i] = (uint64_t)((ucontext_t *)ctx)->uc_mcontext.gregs[REG_RIP];
        prof_count = i + 1;
    }
}

static void prof_flush(void) {
    if (!prof_path) {
        return;
    }
    uint32_t end = prof_count;
    if (end == prof_flushed) {
        return;
    }
    int fd = open(prof_path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
        size_t bytes = (size_t)(end - prof_flushed) * sizeof(uint64_t);
        if (write(fd, &prof_samples[prof_flushed], bytes) != (ssize_t)bytes) {
            perror("ABP_TURBO prof");
        }
        close(fd);
    }
    prof_flushed = end;
    prof_dump_maps();  // libraries dlopen'ed after start (GL driver) must resolve too
}

static void prof_dump_maps(void) {
    char maps[4096];
    snprintf(maps, sizeof maps, "%s.maps", prof_path);
    int in = open("/proc/self/maps", O_RDONLY), out = open(maps, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    char buf[65536];
    ssize_t n;
    while (in >= 0 && out >= 0 && (n = read(in, buf, sizeof buf)) > 0) {
        if (write(out, buf, (size_t)n) != n) break;
    }
    if (in >= 0) close(in);
    if (out >= 0) close(out);
}

static void prof_start(void) {
    prof_path = getenv("ABP_PROF");
    if (!prof_path) {
        return;
    }
    prof_dump_maps();
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = prof_handler;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGPROF, &sa, NULL);
    struct itimerval it = {{0, 1000}, {0, 1000}};
    setitimer(ITIMER_PROF, &it, NULL);
}

static void tick(void) {
    v_mono_ns += FRAME_NS;
    reads_since_tick = 0;
    ticks++;
    write_stats(0);
}

static void count_read(void) {
    if (!is_main_thread) {
        return;
    }
    if (++reads_since_tick >= VALVE_READS) {
        valve_ticks++;
        tick();
    }
}

int clock_gettime(clockid_t id, struct timespec *ts) {
    resolve();
    if (turbo && from_game(__builtin_return_address(0))
        && (id == CLOCK_MONOTONIC || id == CLOCK_MONOTONIC_RAW || id == CLOCK_REALTIME)) {
        count_read();
        uint64_t t = v_mono_ns + (id == CLOCK_REALTIME ? (uint64_t)realtime_offset_ns : 0);
        ts->tv_sec = (time_t)(t / 1000000000ULL);
        ts->tv_nsec = (long)(t % 1000000000ULL);
        return 0;
    }
    return real_clock_gettime(id, ts);
}

int gettimeofday(struct timeval *tv, void *tz) {
    resolve();
    if (turbo && from_game(__builtin_return_address(0))) {
        count_read();
        uint64_t t = v_mono_ns + (uint64_t)realtime_offset_ns;
        tv->tv_sec = (time_t)(t / 1000000000ULL);
        tv->tv_usec = (suseconds_t)((t % 1000000000ULL) / 1000);
        return 0;
    }
    return real_gettimeofday(tv, tz);
}

time_t time(time_t *t) {
    resolve();
    if (fixed_time >= 0 && from_game(__builtin_return_address(0))) {
        if (t) {
            *t = (time_t)fixed_time;
        }
        return (time_t)fixed_time;
    }
    return real_time(t);
}

int nanosleep(const struct timespec *req, struct timespec *rem) {
    resolve();
    if (turbo && (uintptr_t)__builtin_return_address(0) == MAIN_NANOSLEEP_RET) {
        tick();
        return 0;
    }
    return real_nanosleep(req, rem);
}

typedef char *(*getenv_fn)(const char *);
typedef void (*init_genrand_fn)(unsigned long);
static getenv_fn real_getenv;
static init_genrand_fn game_init_genrand;  // set in __libc_start_main after checking the export
static uint64_t reseeds;
extern char **environ;

char *getenv(const char *name) {
    if (game_init_genrand && strncmp(name, "ABP_RESEED:", 11) == 0 &&
        from_game(__builtin_return_address(0))) {
        game_init_genrand(strtoul(name + 11, NULL, 10));
        reseeds++;
        static char ok[] = "1";
        return ok;
    }
    if (real_getenv) {
        return real_getenv(name);
    }
    // Before __libc_start_main resolved the real one (other libraries' constructors).
    size_t n = strlen(name);
    for (char **e = environ; n && e && *e; e++) {
        if (strncmp(*e, name, n) == 0 && (*e)[n] == '=') {
            return *e + n + 1;
        }
    }
    return NULL;
}

static const char *const nullgl_names[] = {
    "glDrawArrays", "glDrawArraysInstanced", "glDrawElements", "glDrawElementsInstanced",
    "glClear", "glTexSubImage2D", "glBufferSubData", "glCopyTexImage2D", "glCopyTexSubImage2D",
    "glBlitFramebuffer", "glFlush", "glFinish", "glXSwapBuffers",
};
static int nullgl_default;          // ABP_NULLGL=1
static char (*null_extra)[64];      // ABP_NULLGL_LIST=file: "name" (void no-op), "name value"
static size_t null_extra_n;         //   (returns the constant, e.g. glCheckFramebufferStatus 0x8CD5)
                                    //   or "name *value" (writes it to the 3rd argument)
static void **null_extra_target;
static int nullgl_count;
static unsigned char *const_stub_mem;
static size_t const_stub_used;

static void abp_gl_noop(void) {
}

// GLFW (statically linked) swaps with a direct PLT call to libGL's glXSwapBuffers
// (_glfwPlatformSwapBuffers, VA 0x8fb9f0), bypassing the libepoxy slot, so the swap is
// interposed here. With ABP_NULLGL=1 no buffer is presented; swaps are only counted.
typedef void (*glxswap_fn)(void *, unsigned long);
static glxswap_fn real_glxswap;

void glXSwapBuffers(void *dpy, unsigned long drawable) {
    if (nullgl_default) {
        swaps_skipped++;
        return;
    }
    if (!real_glxswap) real_glxswap = (glxswap_fn)dlsym(RTLD_NEXT, "glXSwapBuffers");
    real_glxswap(dpy, drawable);
}

// X11 round trips made through GLFW every frame (window size / position queries, event
// polling) are counted. With ABP_X11CACHE=1, once the main loop runs, window-attribute and
// coordinate-translation replies are answered from the first real reply for the same
// arguments: the window is never moved or resized in these runs, so the answers are the
// same, only the server round trip is saved. XPending is counted, never changed.
#define XWA_SIZE 136  // sizeof(XWindowAttributes) on LP64 (no X11 headers on the host)
typedef int (*xgwa_fn)(void *, unsigned long, void *);
typedef int (*xtc_fn)(void *, unsigned long, unsigned long, int, int, int *, int *, unsigned long *);
typedef int (*xpending_fn)(void *);
static xgwa_fn real_xgwa;
static xtc_fn real_xtc;
static xpending_fn real_xpending;
static struct { unsigned long w; int ret; unsigned char attrs[XWA_SIZE]; } gwa_cache[4];
static int gwa_cache_n;
static struct { unsigned long src, dst; int x, y, ret, dx, dy; unsigned long child; } tc_cache[8];
static int tc_cache_n;

int XGetWindowAttributes(void *dpy, unsigned long w, void *attrs) {
    if (!real_xgwa) real_xgwa = (xgwa_fn)dlsym(RTLD_NEXT, "XGetWindowAttributes");
    x_gwa++;
    if (x11_cache && ticks > 0) {
        for (int i = 0; i < gwa_cache_n; i++) {
            if (gwa_cache[i].w == w) { memcpy(attrs, gwa_cache[i].attrs, XWA_SIZE); x_cached++; return gwa_cache[i].ret; }
        }
        int ret = real_xgwa(dpy, w, attrs);
        if (gwa_cache_n < 4) {
            gwa_cache[gwa_cache_n].w = w; gwa_cache[gwa_cache_n].ret = ret;
            memcpy(gwa_cache[gwa_cache_n].attrs, attrs, XWA_SIZE); gwa_cache_n++;
        }
        return ret;
    }
    return real_xgwa(dpy, w, attrs);
}

int XTranslateCoordinates(void *dpy, unsigned long src, unsigned long dst, int x, int y,
                          int *dx, int *dy, unsigned long *child) {
    if (!real_xtc) real_xtc = (xtc_fn)dlsym(RTLD_NEXT, "XTranslateCoordinates");
    x_tc++;
    if (x11_cache && ticks > 0) {
        for (int i = 0; i < tc_cache_n; i++) {
            if (tc_cache[i].src == src && tc_cache[i].dst == dst && tc_cache[i].x == x && tc_cache[i].y == y) {
                *dx = tc_cache[i].dx; *dy = tc_cache[i].dy; *child = tc_cache[i].child; x_cached++;
                return tc_cache[i].ret;
            }
        }
        int ret = real_xtc(dpy, src, dst, x, y, dx, dy, child);
        if (tc_cache_n < 8) {
            tc_cache[tc_cache_n].src = src; tc_cache[tc_cache_n].dst = dst; tc_cache[tc_cache_n].x = x;
            tc_cache[tc_cache_n].y = y; tc_cache[tc_cache_n].ret = ret; tc_cache[tc_cache_n].dx = *dx;
            tc_cache[tc_cache_n].dy = *dy; tc_cache[tc_cache_n].child = *child; tc_cache_n++;
        }
        return ret;
    }
    return real_xtc(dpy, src, dst, x, y, dx, dy, child);
}

int XPending(void *dpy) {
    if (!real_xpending) real_xpending = (xpending_fn)dlsym(RTLD_NEXT, "XPending");
    x_pending++;
    return real_xpending(dpy);
}

// "name render" list entries: a thunk that returns at once while IsaacRender runs (gl_bank != 0)
// and otherwise jumps to the driver entry, so logic-path users (texel read-back) are untouched.
static void *render_only_thunk(void *real) {
    unsigned char *mem = mmap(NULL, 64, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return NULL;
    uint64_t bank = (uint64_t)(uintptr_t)&gl_bank, tgt = (uint64_t)(uintptr_t)real;
    mem[0] = 0x48; mem[1] = 0xB8; memcpy(mem + 2, &bank, 8);      // movabs rax, &gl_bank
    mem[10] = 0x48; mem[11] = 0x83; mem[12] = 0x38; mem[13] = 0x00; // cmp qword [rax], 0
    mem[14] = 0x74; mem[15] = 0x01;                               // je +1 (outside render)
    mem[16] = 0xC3;                                               // ret (inside render)
    mem[17] = 0x48; mem[18] = 0xB8; memcpy(mem + 19, &tgt, 8);    // movabs rax, real
    mem[27] = 0xFF; mem[28] = 0xE0;                               // jmp rax
    return mem;
}

// ABP_GLCOUNT=path + ABP_GLCOUNT_LIST=file (GL names without the epoxy_ prefix): each listed
// libepoxy dispatch pointer is pointed at a thunk that counts the call in one of two banks
// (outside / inside IsaacRender) and jumps to the driver entry from glXGetProcAddressARB, or to
// the no-op for nulled names. Taking the driver entry directly means epoxy never re-resolves
// (and overwrites) the slot. Counts are rewritten with every stats line; ABP_GLCOUNT_SNAP_S=s
// keeps one copy (path.snap) from the first stats line at or after s real seconds.
typedef void *(*getproc_fn)(const unsigned char *);
static const char *glcount_path;
static double glcount_snap_s = -1;
static char (*gl_names)[64];
static size_t gl_n;
static uint64_t *gl_counts;

static size_t load_names(const char *path, char (**out)[64]) {
    FILE *f = fopen(path, "r");
    if (!f) {
        perror(path);
        return 0;
    }
    size_t cap = 256, n = 0;
    char (*names)[64] = malloc(cap * sizeof *names);
    char line[128];
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, " \t\r\n")] = 0;
        if (!line[0] || line[0] == '#') continue;
        if (n == cap) names = realloc(names, (cap *= 2) * sizeof *names);
        snprintf(names[n++], 64, "%s", line);
    }
    fclose(f);
    *out = names;
    return n;
}

// `mov eax, imm32; ret` for GL entries whose (int/enum) result the game reads, or, for
// out3 != 0, `mov dword [rdx], imm32; ret`: glGet*iv(target, pname, params) answered with a
// constant written to the third argument.
static void *const_stub(uint32_t value, int out3) {
    if (!const_stub_mem) {
        const_stub_mem = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (const_stub_mem == MAP_FAILED) { const_stub_mem = NULL; return NULL; }
    }
    if (const_stub_used + 8 > 4096) return NULL;
    unsigned char *p = const_stub_mem + const_stub_used;
    const_stub_used += 8;
    if (out3) {
        p[0] = 0xC7; p[1] = 0x02; memcpy(p + 2, &value, 4); p[6] = 0xC3;
    } else {
        p[0] = 0xB8; memcpy(p + 1, &value, 4); p[5] = 0xC3;
    }
    return p;
}

// Parses ABP_NULLGL_LIST entries ("name" or "name value") into names and targets.
static void load_null_extra(const char *path) {
    char (*lines)[64] = NULL;
    size_t n = load_names(path, &lines);  // load_names cut each line at the first blank
    FILE *f = fopen(path, "r");
    null_extra = malloc((n ? n : 1) * sizeof *null_extra);
    null_extra_target = calloc(n ? n : 1, sizeof *null_extra_target);
    char line[128];
    size_t i = 0;
    while (f && i < n && fgets(line, sizeof line, f)) {
        char name[64] = "", value[32] = "";
        if (sscanf(line, "%63s %31s", name, value) < 1 || name[0] == '#') continue;
        snprintf(null_extra[i], 64, "%s", name);
        if (!value[0]) {
            null_extra_target[i] = (void *)&abp_gl_noop;
        } else if (strcmp(value, "render") == 0) {
            getproc_fn getproc = (getproc_fn)dlsym(RTLD_DEFAULT, "glXGetProcAddressARB");
            void *real = getproc ? getproc((const unsigned char *)name) : NULL;
            null_extra_target[i] = real ? render_only_thunk(real) : NULL;
        } else if (value[0] == '*') {
            null_extra_target[i] = const_stub((uint32_t)strtoul(value + 1, NULL, 0), 1);
        } else {
            null_extra_target[i] = const_stub((uint32_t)strtoul(value, NULL, 0), 0);
        }
        i++;
    }
    if (f) fclose(f);
    null_extra_n = i;
    free(lines);
}

// Target replacing a GL entry, or NULL if the entry stays real.
static void *null_target(const char *name) {
    for (size_t i = 0; i < null_extra_n; i++) {
        if (strcmp(name, null_extra[i]) == 0) return null_extra_target[i];
    }
    if (nullgl_default) {
        for (size_t i = 0; i < sizeof nullgl_names / sizeof nullgl_names[0]; i++) {
            if (strcmp(name, nullgl_names[i]) == 0) return (void *)&abp_gl_noop;
        }
    }
    return NULL;
}

static void **epoxy_slot(const char *name) {
    char sym[80];
    snprintf(sym, sizeof sym, "epoxy_%s", name);
    void **slot = (void **)dlsym(RTLD_DEFAULT, sym);
    return (slot && (uintptr_t)slot >= 0xd67000UL && (uintptr_t)slot < 0xe07000UL) ? slot : NULL;
}

static void *count_thunk(unsigned char *p, uint64_t *pair, void *target) {
    uint64_t bank = (uint64_t)(uintptr_t)&gl_bank, cnt = (uint64_t)(uintptr_t)pair;
    uint64_t tgt = (uint64_t)(uintptr_t)target;
    p[0] = 0x48; p[1] = 0xB8; memcpy(p + 2, &bank, 8);            // movabs rax, &gl_bank
    p[10] = 0x48; p[11] = 0x8B; p[12] = 0x00;                     // mov rax, [rax]
    p[13] = 0x49; p[14] = 0xBB; memcpy(p + 15, &cnt, 8);          // movabs r11, pair
    p[23] = 0x4C; p[24] = 0x01; p[25] = 0xD8;                     // add rax, r11
    p[26] = 0xF0; p[27] = 0x48; p[28] = 0xFF; p[29] = 0x00;       // lock inc qword [rax]
    p[30] = 0x48; p[31] = 0xB8; memcpy(p + 32, &tgt, 8);          // movabs rax, target
    p[40] = 0xFF; p[41] = 0xE0;                                   // jmp rax (rax/r11 are scratch)
    return p;
}

static void install_gl_hooks(void) {
    const char *extra = getenv("ABP_NULLGL_LIST");
    if (extra) load_null_extra(extra);
    glcount_path = getenv("ABP_GLCOUNT");
    const char *list = getenv("ABP_GLCOUNT_LIST");
    const char *snap = getenv("ABP_GLCOUNT_SNAP_S");
    if (snap) glcount_snap_s = atof(snap);
    if (glcount_path && list && (gl_n = load_names(list, &gl_names)) > 0) {
        getproc_fn getproc = (getproc_fn)dlsym(RTLD_DEFAULT, "glXGetProcAddressARB");
        gl_counts = calloc(2 * gl_n, sizeof *gl_counts);
        unsigned char *mem = mmap(NULL, (gl_n * 48 + 4095) & ~4095UL, PROT_READ | PROT_WRITE | PROT_EXEC,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        for (size_t i = 0; mem != MAP_FAILED && getproc && i < gl_n; i++) {
            void **slot = epoxy_slot(gl_names[i]);
            void *nulled = null_target(gl_names[i]);
            void *target = nulled ? nulled : getproc((const unsigned char *)gl_names[i]);
            if (!slot || !target) continue;
            *slot = count_thunk(mem + i * 48, &gl_counts[2 * i], target);
            nullgl_count += nulled != NULL;
        }
        return;
    }
    if (nullgl_default) {
        for (size_t i = 0; i < sizeof nullgl_names / sizeof nullgl_names[0]; i++) {
            void **slot = epoxy_slot(nullgl_names[i]);
            if (slot) { *slot = (void *)&abp_gl_noop; nullgl_count++; }
            else fprintf(stderr, "ABP_TURBO nullgl: %s not found in the executable\n", nullgl_names[i]);
        }
    }
    for (size_t i = 0; i < null_extra_n; i++) {
        void **slot = epoxy_slot(null_extra[i]);
        if (slot && null_extra_target[i]) { *slot = null_extra_target[i]; nullgl_count++; }
        else fprintf(stderr, "ABP_TURBO nullgl: %s not found in the executable\n", null_extra[i]);
    }
}

static void glcount_write(const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "# iterations=%llu renders=%llu game_frames=%u\n", (unsigned long long)iterations,
            (unsigned long long)renders, read_u32(G_GAME, GAME_FRAMECOUNT));
    for (size_t i = 0; i < gl_n; i++) {
        if (gl_counts[2 * i] || gl_counts[2 * i + 1]) {
            fprintf(f, "%s %llu %llu\n", gl_names[i], (unsigned long long)gl_counts[2 * i],
                    (unsigned long long)gl_counts[2 * i + 1]);
        }
    }
    fclose(f);
}

static void glcount_flush(double real_s) {
    if (!glcount_path || !gl_counts) return;
    glcount_write(glcount_path);
    if (glcount_snap_s >= 0 && real_s >= glcount_snap_s) {
        char snap[4096];
        snprintf(snap, sizeof snap, "%s.snap", glcount_path);
        glcount_write(snap);
        glcount_snap_s = -1;
    }
}

static void render_gate(void) {
    iterations++;
    if (render_every > 0 && iterations % (uint64_t)render_every == 0) {
        renders++;
        gl_bank = 8;
        ((void (*)(void))ISAAC_RENDER)();
        gl_bank = 0;
    }
    if (!turbo) {
        write_stats(0);
    }
}

// Redirect main's 5-byte `call IsaacRender` to render_gate through a stub mapped within
// rel32 range of the executable. Refuses to patch unless the bytes are exactly the
// expected call, so a different build is left untouched.
static void patch_render_call(void) {
    unsigned char *site = (unsigned char *)MAIN_CALL_RENDER;
    int32_t rel;
    memcpy(&rel, site + 1, 4);
    if (site[0] != 0xE8 || MAIN_CALL_RENDER + 5 + (int64_t)rel != ISAAC_RENDER) {
        fprintf(stderr, "ABP_TURBO unexpected bytes at 0x%lx; render gate not installed\n", MAIN_CALL_RENDER);
        return;
    }
    unsigned char *stub = mmap((void *)0x20000000UL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                               MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (stub == MAP_FAILED) {
        perror("ABP_TURBO mmap stub");
        return;
    }
    uint64_t target = (uint64_t)(uintptr_t)&render_gate;
    stub[0] = 0x48; stub[1] = 0xB8;             // movabs rax, imm64
    memcpy(stub + 2, &target, 8);
    stub[10] = 0xFF; stub[11] = 0xE0;           // jmp rax
    mprotect(stub, 4096, PROT_READ | PROT_EXEC);
    int32_t new_rel = (int32_t)((int64_t)(uintptr_t)stub - (int64_t)(MAIN_CALL_RENDER + 5));
    uintptr_t page = MAIN_CALL_RENDER & ~0xFFFUL;
    if (mprotect((void *)page, 0x2000, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
        perror("ABP_TURBO mprotect text");
        return;
    }
    memcpy(site + 1, &new_rel, 4);
    mprotect((void *)page, 0x2000, PROT_READ | PROT_EXEC);
    render_patched = 1;
}

// ABP_STUB_LIST=file: lines "0xVA name-part [ret0]". The function starting at VA returns at once
// (`ret`, or `xor eax,eax; ret` with ret0). A line is applied only if dladdr() finds an exported
// symbol starting exactly at VA whose (mangled) name contains name-part; otherwise it is refused.
// Only for functions that merely prepare pixels (e.g. vertex batching) and whose callers already
// handle a zero result.
static int stubs_applied;

static void install_stubs(void) {
    const char *path = getenv("ABP_STUB_LIST");
    FILE *f = path ? fopen(path, "r") : NULL;
    char line[256];
    while (f && fgets(line, sizeof line, f)) {
        unsigned long va = 0;
        char part[128] = "", mode[16] = "";
        if (line[0] == '#' || sscanf(line, "%lx %127s %15s", &va, part, mode) < 2) continue;
        Dl_info info;
        if (!dladdr((void *)va, &info) || (unsigned long)info.dli_saddr != va || !info.dli_sname ||
            !strstr(info.dli_sname, part)) {
            fprintf(stderr, "ABP_TURBO stub refused: 0x%lx %s\n", va, part);
            continue;
        }
        unsigned char code[3] = {0x31, 0xC0, 0xC3};  // xor eax, eax; ret
        int ret0 = strcmp(mode, "ret0") == 0;
        uintptr_t page = va & ~0xFFFUL;
        if (mprotect((void *)page, 0x2000, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) continue;
        if (ret0) memcpy((void *)va, code, 3);
        else *(unsigned char *)va = 0xC3;
        mprotect((void *)page, 0x2000, PROT_READ | PROT_EXEC);
        stubs_applied++;
    }
    if (f) fclose(f);
}

int __libc_start_main(int (*main_fn)(int, char **, char **), int argc, char **argv,
                      void (*init)(void), void (*fini)(void), void (*rtld_fini)(void),
                      void *stack_end) {
    resolve();
    start_main_fn real = (start_main_fn)dlvsym(RTLD_NEXT, "__libc_start_main", "GLIBC_2.2.5");
    if (!real) {
        real = (start_main_fn)dlsym(RTLD_NEXT, "__libc_start_main");
    }
    if ((uintptr_t)main_fn != GAME_MAIN) {
        // Not the AB+ executable (e.g. a shell that inherited LD_PRELOAD): stay inert.
        return real(main_fn, argc, argv, init, fini, rtld_fini, stack_end);
    }
    // Runs after the DRM stub decrypted .text and before any game code.
    real_getenv = (getenv_fn)dlsym(RTLD_NEXT, "getenv");
    void *genrand = dlsym(RTLD_DEFAULT, "_Z12init_genrandm");
    if ((uintptr_t)genrand == INIT_GENRAND) {
        game_init_genrand = (init_genrand_fn)genrand;
    } else {
        fprintf(stderr, "ABP_TURBO reseed disabled: init_genrand at %p\n", genrand);
    }
    const char *t = getenv("ABP_TURBO");
    const char *r = getenv("ABP_RENDER_EVERY");
    stats_path = getenv("ABP_STATS");
    const char *ms = getenv("ABP_STATS_MS");
    if (ms && atol(ms) > 0) {
        stats_interval_ns = (uint64_t)atol(ms) * 1000000ULL;
    }
    is_main_thread = 1;
    turbo = t && atoi(t) != 0;
    if (r) {
        render_every = atol(r);
    }
    real_start_ns = real_ns(CLOCK_MONOTONIC);
    realtime_offset_ns = (int64_t)(real_ns(CLOCK_REALTIME) - real_start_ns);
    v_mono_ns = real_start_ns;
    const char *ft = getenv("ABP_FIXED_TIME");
    if (ft) {
        fixed_time = atoll(ft);
        if (turbo) {
            v_mono_ns = (uint64_t)fixed_time * 1000000000ULL;
            realtime_offset_ns = 0;
        }
    }
    patch_render_call();
    const char *ng = getenv("ABP_NULLGL");
    nullgl_default = ng && atoi(ng) != 0;
    const char *xc = getenv("ABP_X11CACHE");
    x11_cache = xc && atoi(xc) != 0;
    install_gl_hooks();
    install_stubs();
    prof_start();
    fprintf(stderr, "ABP_TURBO turbo=%d render_every=%ld render_gate=%d nullgl=%d stubs=%d\n", turbo,
            render_every, render_patched, nullgl_count, stubs_applied);
    return real(main_fn, argc, argv, init, fini, rtld_fini, stack_end);
}
