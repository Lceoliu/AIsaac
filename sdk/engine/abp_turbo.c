// AB+ Linux v1.06.T1 (Steam build 22878971) runtime for the Gym bridge.
// Controls the simulation clock, headless rendering and independent game branches.
// Use only with the matching executable; setup_runtime.sh checks the build.
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <malloc.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <stddef.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <sys/wait.h>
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

#define GAME_GHG_RESTORES 0x2a1568UL
#define MANAGER_LOOPCOUNT 0xf2d0UL
#define FRAME_NS 16666667ULL
#define VALVE_READS 200000UL
#define INIT_GENRAND 0x86aa90UL
#define RANDOM_U32 0x51d8e0UL        // RandomU32(): return genrand_int32()
#define START_SEED_CALL 0x863680UL   // Seeds::SetStartSeed(unsigned int), seed 0: call RandomU32
#define MT_STATE 0xdbc740UL          // genrand_int32's state: 624 x uint64
#define MT_INDEX 0xd691dcUL          // and its index (int)
#define MANAGER_SOUNDS 0xf020UL      // Manager: SoundEffects, a std::vector<SoundEffect> (begin, end at +8)
#define SOUND_SIZE 0x110UL           // sizeof(SoundEffect); +4 = frame until which it cannot play again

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
static int is_child;                // this process is a clone made by ABP_FORK
static int is_child_done;           // child_isolate has run in this process or an ancestor clone
static uint64_t forks, fork_failures, isolated_fds, fork_last_us;
#define MAX_CHILDREN 256
static pid_t children[MAX_CHILDREN];
static int n_children;
static uint64_t clones_exit0, clones_signalled, clones_other;   // how reaped clones ended
static int clone_last_signal;

static uint64_t ft_n, ft_total_ns, ft_hold_ns, ft_sys_ns, ft_collect_ns, ft_t0, ft_isolate_ns, ft_born_ns;
static uint64_t stats_interval_ns = 1000000000ULL;

// ABP_PROF=path: SIGPROF sampler (1 kHz of process CPU time). Main-thread RIPs are appended
// to path as raw little-endian uint64 on every stats write; path.maps is refreshed with
// /proc/self/maps at each write. The stats line's prof= field gives the sample index at that time.
#define PROF_CAP (1u << 20)
static const char *prof_path;
static uint64_t prof_samples[PROF_CAP];
static volatile uint32_t prof_count, prof_flushed;
static volatile uint64_t prof_other_threads;

#define PROF_STACK_MAX 64
static int prof_stack_depth;
static uint64_t *prof_stacks;
static uint32_t prof_stack_cap;
static volatile uint32_t prof_stack_count, prof_stack_flushed;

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
static int apply_stub_file(const char *path);
static char *fast_apply(unsigned mask);
static char *fast_status(void);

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
        "prof=%u prof_other=%llu swaps_skipped=%llu x_gwa=%llu x_tc=%llu x_pending=%llu x_cached=%llu stk=%u\n",
        (now - real_start_ns) / 1e9, (unsigned long long)ticks, (unsigned long long)iterations,
        (unsigned long long)renders, (unsigned long long)valve_ticks,
        turbo ? (double)(int64_t)(v_mono_ns - (fixed_time >= 0 ? (uint64_t)fixed_time * 1000000000ULL : real_start_ns)) / 1e9 : 0.0,
        read_u32(G_GAME, GAME_FRAMECOUNT), read_u32(G_GAME, GAME_FRAMECOUNT2),
        read_u32(G_MANAGER, MANAGER_LOOPCOUNT), turbo, render_every, render_patched,
        (unsigned)prof_count, (unsigned long long)prof_other_threads, (unsigned long long)swaps_skipped,
        (unsigned long long)x_gwa, (unsigned long long)x_tc, (unsigned long long)x_pending,
        (unsigned long long)x_cached, (unsigned)prof_stack_count);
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
    uint64_t rip = (uint64_t)((ucontext_t *)ctx)->uc_mcontext.gregs[REG_RIP];
    if (i < PROF_CAP) {
        prof_samples[i] = rip;
        prof_count = i + 1;
    }
    uint32_t s = prof_stack_count;
    if (prof_stacks && s < prof_stack_cap) {
        void *bt[PROF_STACK_MAX + 8];
        int n = backtrace(bt, prof_stack_depth + 8);
        uint64_t *rec = prof_stacks + (size_t)s * (size_t)(prof_stack_depth + 1);
        int k = 1, found = 0;
        rec[0] = rip;
        for (int j = 0; j < n && k <= prof_stack_depth; j++) {
            if (!found) {
                found = (uint64_t)(uintptr_t)bt[j] == rip;   // the signal frame's IP: the frames above it follow
                continue;
            }
            rec[k++] = (uint64_t)(uintptr_t)bt[j];
        }
        while (k <= prof_stack_depth) rec[k++] = 0;
        prof_stack_count = s + 1;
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
    uint32_t send = prof_stack_count;
    if (prof_stacks && send != prof_stack_flushed) {
        char stk[4096];
        snprintf(stk, sizeof stk, "%s.stk", prof_path);
        int sfd = open(stk, O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (sfd >= 0) {
            size_t w = (size_t)(prof_stack_depth + 1) * sizeof(uint64_t);
            const char *p = (const char *)(prof_stacks + (size_t)prof_stack_flushed * (size_t)(prof_stack_depth + 1));
            size_t bytes = (size_t)(send - prof_stack_flushed) * w;
            while (bytes > 0) {
                ssize_t r = write(sfd, p, bytes);
                if (r <= 0) break;
                p += r;
                bytes -= (size_t)r;
            }
            close(sfd);
        }
        prof_stack_flushed = send;
    }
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
    const char *sd = getenv("ABP_PROF_STACK");
    if (sd && atoi(sd) > 0 && !prof_stacks) {
        prof_stack_depth = atoi(sd) > PROF_STACK_MAX ? PROF_STACK_MAX : atoi(sd);
        prof_stack_cap = (uint32_t)((256u << 20) / ((unsigned)(prof_stack_depth + 1) * 8u));   // 256 MiB of records
        void *m = mmap(NULL, (size_t)prof_stack_cap * (size_t)(prof_stack_depth + 1) * 8, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        prof_stacks = m == MAP_FAILED ? NULL : (uint64_t *)m;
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

static void reap_children(void);
static void cs_tick(void);
static void *cs;   // (ABP_CLONE_STATS: struct cs_map *, see cs_*)

static void tick(void) {
    v_mono_ns += FRAME_NS;
    reads_since_tick = 0;
    ticks++;
    if (cs) cs_tick();
    if (n_children) {
        reap_children();
    }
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


#define AL_SOURCE_STATE_PARAM 0x1010
#define AL_STOPPED_VALUE 0x1014
typedef void (*al_get_sourcei_fn)(unsigned int, int, int *);
static al_get_sourcei_fn real_al_get_sourcei;
static int al_stopped;
static uint64_t al_stopped_answers;

void alGetSourcei(unsigned int source, int param, int *value) {
    if (is_child) {
        // No audio in a clone: every source reads as stopped with nothing queued or processed.
        if (value) *value = param == AL_SOURCE_STATE_PARAM ? AL_STOPPED_VALUE : 0;
        return;
    }
    if (!real_al_get_sourcei) {
        real_al_get_sourcei = (al_get_sourcei_fn)dlsym(RTLD_NEXT, "alGetSourcei");
    }
    real_al_get_sourcei(source, param, value);
    if (al_stopped && param == AL_SOURCE_STATE_PARAM && value && from_game(__builtin_return_address(0))) {
        *value = AL_STOPPED_VALUE;
        al_stopped_answers++;
    }
}

// The other OpenAL entries the game imports: passed through in the game itself, no-ops in a clone (ABP_FORK), where the
// mixer thread does not exist and the library's locks may have been held by it at the fork.
#define AL_PASS(name, params, args) \
    void name params { \
        static void (*real) params; \
        if (is_child) return; \
        if (!real) real = (void (*) params)dlsym(RTLD_NEXT, #name); \
        real args; \
    }
AL_PASS(alBufferData, (unsigned int b, int f, const void *d, int n, int hz), (b, f, d, n, hz))
AL_PASS(alcProcessContext, (void *c), (c))
AL_PASS(alDeleteBuffers, (int n, const unsigned int *b), (n, b))
AL_PASS(alDeleteSources, (int n, const unsigned int *b), (n, b))
AL_PASS(alListener3f, (int p, float x, float y, float z), (p, x, y, z))
AL_PASS(alListenerfv, (int p, const float *v), (p, v))
AL_PASS(alSource3f, (unsigned int s, int p, float x, float y, float z), (s, p, x, y, z))
AL_PASS(alSourcef, (unsigned int s, int p, float v), (s, p, v))
AL_PASS(alSourcei, (unsigned int s, int p, int v), (s, p, v))
AL_PASS(alSourcePause, (unsigned int s), (s))
AL_PASS(alSourcePlay, (unsigned int s), (s))
AL_PASS(alSourceStop, (unsigned int s), (s))
AL_PASS(alSourceQueueBuffers, (unsigned int s, int n, const unsigned int *b), (s, n, b))

void alSourceUnqueueBuffers(unsigned int s, int n, unsigned int *b) {
    static void (*real)(unsigned int, int, unsigned int *);
    if (is_child) {
        for (int i = 0; b && i < n; i++) b[i] = 0;
        return;
    }
    if (!real) real = (void (*)(unsigned int, int, unsigned int *))dlsym(RTLD_NEXT, "alSourceUnqueueBuffers");
    real(s, n, b);
}

// Names made in a clone are never given to the library; they only have to be distinct and non-zero.
static unsigned int clone_al_name = 0x7f000000u;

void alGenBuffers(int n, unsigned int *b) {
    static void (*real)(int, unsigned int *);
    if (is_child) {
        for (int i = 0; b && i < n; i++) b[i] = clone_al_name++;
        return;
    }
    if (!real) real = (void (*)(int, unsigned int *))dlsym(RTLD_NEXT, "alGenBuffers");
    real(n, b);
}

void alGenSources(int n, unsigned int *b) {
    static void (*real)(int, unsigned int *);
    if (is_child) {
        for (int i = 0; b && i < n; i++) b[i] = clone_al_name++;
        return;
    }
    if (!real) real = (void (*)(int, unsigned int *))dlsym(RTLD_NEXT, "alGenSources");
    real(n, b);
}

int alGetError(void) {
    static int (*real)(void);
    if (is_child) return 0;
    if (!real) real = (int (*)(void))dlsym(RTLD_NEXT, "alGetError");
    return real();
}

void alGetSourcef(unsigned int s, int p, float *v) {
    static void (*real)(unsigned int, int, float *);
    if (is_child) {
        if (v) *v = 0.0f;
        return;
    }
    if (!real) real = (void (*)(unsigned int, int, float *))dlsym(RTLD_NEXT, "alGetSourcef");
    real(s, p, v);
}

// Steam's callback pump talks to the Steam client over a pipe both processes would share.
void SteamAPI_RunCallbacks(void) {
    static void (*real)(void);
    if (is_child) return;
    if (!real) real = (void (*)(void))dlsym(RTLD_NEXT, "SteamAPI_RunCallbacks");
    if (real) real();
}

// A clone leaves the instance's files alone (header): the save directory belongs to the game it was cloned from.
static uint64_t clone_writes;

static int write_mode(const char *mode) {
    return mode && (strchr(mode, 'w') || strchr(mode, 'a') || strchr(mode, '+'));
}

FILE *fopen(const char *path, const char *mode) {
    static FILE *(*real)(const char *, const char *);
    if (!real) real = (FILE *(*)(const char *, const char *))dlsym(RTLD_NEXT, "fopen");
    if (is_child && write_mode(mode) && from_game(__builtin_return_address(0))) {
        clone_writes++;
        path = "/dev/null";
    }
    return real(path, mode);
}

FILE *fopen64(const char *path, const char *mode) {
    static FILE *(*real)(const char *, const char *);
    if (!real) real = (FILE *(*)(const char *, const char *))dlsym(RTLD_NEXT, "fopen64");
    if (is_child && write_mode(mode) && from_game(__builtin_return_address(0))) {
        clone_writes++;
        path = "/dev/null";
    }
    return real(path, mode);
}

int remove(const char *path) {
    static int (*real)(const char *);
    if (is_child && from_game(__builtin_return_address(0))) return 0;
    if (!real) real = (int (*)(const char *))dlsym(RTLD_NEXT, "remove");
    return real(path);
}

int rename(const char *from, const char *to) {
    static int (*real)(const char *, const char *);
    if (is_child && from_game(__builtin_return_address(0))) return 0;
    if (!real) real = (int (*)(const char *, const char *))dlsym(RTLD_NEXT, "rename");
    return real(from, to);
}

int mkdir(const char *path, mode_t mode) {
    static int (*real)(const char *, mode_t);
    if (is_child && from_game(__builtin_return_address(0))) return 0;
    if (!real) real = (int (*)(const char *, mode_t))dlsym(RTLD_NEXT, "mkdir");
    return real(path, mode);
}

int system(const char *command) {
    static int (*real)(const char *);
    if (is_child && from_game(__builtin_return_address(0))) return -1;
    if (!real) real = (int (*)(const char *))dlsym(RTLD_NEXT, "system");
    return real(command);
}

FILE *popen(const char *command, const char *type) {
    static FILE *(*real)(const char *, const char *);
    if (is_child && from_game(__builtin_return_address(0))) return NULL;
    if (!real) real = (FILE *(*)(const char *, const char *))dlsym(RTLD_NEXT, "popen");
    return real(command, type);
}

// A clone never runs the atexit handlers: they would shut down Steam, the GL context and the X connection.
void exit(int status) {
    static void (*real)(int);
    if (is_child) _exit(status);
    if (!real) real = (void (*)(int))dlsym(RTLD_NEXT, "exit");
    real(status);
    __builtin_unreachable();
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
typedef unsigned long (*random_u32_fn)(void);
static getenv_fn real_getenv;
static init_genrand_fn game_init_genrand;  // set in __libc_start_main after checking the export
static uint64_t reseeds;
static int start_patched;                  // Seeds::SetStartSeed's RandomU32 call goes to start_seed_draw
static volatile int start_armed;           // ABP_STARTSEED:<n> until the next ABP_RESEED
static unsigned long start_value;
static uint64_t start_draws, start_overrides;
static char getenv_ok[] = "1";
extern char **environ;

// Seeds::SetStartSeed(0)'s draw. Armed, it reseeds the MT with the ABP_STARTSEED value first, so the start seed
// and all the new run then draws from the MT follow from that value alone.
static unsigned long start_seed_draw(void) {
    start_draws++;
    if (start_armed && game_init_genrand) {
        game_init_genrand(start_value);
        start_overrides++;
    }
    return ((random_u32_fn)RANDOM_U32)();
}


#define START_DEBUG_PM_INIT_CALL 0x6dff3fUL   // in Game::StartDebug(eLevelStage, eStageType, std::string)
#define PLAYER_MANAGER_INIT 0x8271d0UL        // PlayerManager::Init(ePlayerType, int)
typedef uint64_t (*pm_init_fn)(void *, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
static int ptype_patched;
static volatile int ptype_armed = -1;
static uint64_t ptype_overrides;

// The call's arguments forwarded as they are (rdi players, esi player type, edx, and whatever the other argument
// registers hold), the player type replaced when armed.
static uint64_t start_debug_player_init(void *players, uint64_t ptype, uint64_t a3, uint64_t a4, uint64_t a5,
                                        uint64_t a6) {
    int armed = ptype_armed;
    ptype_armed = -1;
    if (armed >= 0) {
        ptype = (ptype & ~0xffffffffULL) | (uint32_t)armed;
        ptype_overrides++;
    }
    return ((pm_init_fn)PLAYER_MANAGER_INIT)(players, ptype, a3, a4, a5, a6);
}

// ---- ABP_INPUT: see the header ----
#define PRE_ACTION_HOOK_B 0x756950UL   // LuaEngine::PreActionHookB(Entity*, eInputHook, unsigned, bool&)
#define PRE_ACTION_HOOK_F 0x756e60UL   // LuaEngine::PreActionHookF(Entity*, eInputHook, unsigned, float&)
#define CALL_HOOK_PRESSED 0x7d66b5UL   // in Manager::IsActionPressed
#define CALL_HOOK_TRIGGERED 0x7d6728UL // in Manager::IsActionTriggered
#define CALL_HOOK_VALUE 0x7d67b8UL     // in Manager::GetActionValue
#define ENTITY_GET_TYPE 0x780600UL     // Entity::GetType() const
static int input_patched;              // how many of the three call sites go through the functions below
static volatile int native_input;
static uint32_t input_mask, input_held, input_triggered;

static uint32_t input_once_mask = 1u << 11;   // ButtonAction.ACTION_DROP
static uint32_t input_once_used;
static uint64_t input_answers, input_passed;

static inline int native_action(void *entity, unsigned action) {
    return entity && action < 32 && ((input_mask >> action) & 1) && ((int (*)(void *))ENTITY_GET_TYPE)(entity) == 1;
}

static char input_hook_b(void *engine, void *entity, int hook, unsigned action, unsigned char *out) {
    if (!native_input) {
        return ((char (*)(void *, void *, int, unsigned, unsigned char *))PRE_ACTION_HOOK_B)(engine, entity, hook,
                                                                                             action, out);
    }
    if (native_action(entity, action)) {
        unsigned char v = ((hook == 0 ? input_held : input_triggered) >> action) & 1;
        if (hook != 0 && v && ((input_once_mask >> action) & 1)) {   // (the first query of the press only)
            if ((input_once_used >> action) & 1) v = 0;
            input_once_used |= 1u << action;
        }
        *out = v;
        input_answers++;
        return 1;
    }
    input_passed++;
    return 0;   // "no callback answered": the engine reads its devices, as after the bridge's callback returns nil
}

static char input_hook_f(void *engine, void *entity, int hook, unsigned action, float *out) {
    if (!native_input) {
        return ((char (*)(void *, void *, int, unsigned, float *))PRE_ACTION_HOOK_F)(engine, entity, hook, action, out);
    }
    if (native_action(entity, action)) {
        *out = ((input_held >> action) & 1) ? 1.0f : 0.0f;
        input_answers++;
        return 1;
    }
    input_passed++;
    return 0;
}


#define LUA_POST_UPDATE 0x749760UL      // LuaEngine::PostUpdate(): every mod's MC_POST_UPDATE callback, here the bridge's
#define CALL_POST_UPDATE 0x6dd0faUL     // its one call, in Game::Update
static int pu_patched;
static volatile long pu_skip;           // calls still to answer here (armed by the bridge for a step's inner frames)
static long pu_skipped;                 // answered here since the bridge last took the count
static uint64_t pu_calls, pu_total_skipped, pu_arms;

static void pu_gate(void) {
    pu_calls++;
    if (pu_skip > 0) {
        // What the bridge's callback does on such a frame: count it, count the step's frames down, and on the step's
        // first frame clear the pressed-this-frame actions (state.triggered = {}; push_input -> input_triggered = 0).
        pu_skip--;
        pu_skipped++;
        pu_total_skipped++;
        input_triggered = 0;
        return;
    }
    ((void (*)(void))LUA_POST_UPDATE)();
}

#include "abp_branches.inc"
#include "abp_observations.inc"


#include "abp_capture.inc"


#include "abp_rows.inc"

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
    if (nullgl_default || is_child) {
        swaps_skipped++;
        return;
    }
    if (grab_fd >= 0) grab_frame(dpy, drawable);   // ABP_GRAB_ON (footage; off by default)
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
        if (is_child) return 0;   // a clone has no X connection: an uncached window reads as gone
        int ret = real_xgwa(dpy, w, attrs);
        if (gwa_cache_n < 4) {
            gwa_cache[gwa_cache_n].w = w; gwa_cache[gwa_cache_n].ret = ret;
            memcpy(gwa_cache[gwa_cache_n].attrs, attrs, XWA_SIZE); gwa_cache_n++;
        }
        return ret;
    }
    if (is_child) return 0;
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
        if (is_child) return 0;
        int ret = real_xtc(dpy, src, dst, x, y, dx, dy, child);
        if (tc_cache_n < 8) {
            tc_cache[tc_cache_n].src = src; tc_cache[tc_cache_n].dst = dst; tc_cache[tc_cache_n].x = x;
            tc_cache[tc_cache_n].y = y; tc_cache[tc_cache_n].ret = ret; tc_cache[tc_cache_n].dx = *dx;
            tc_cache[tc_cache_n].dy = *dy; tc_cache[tc_cache_n].child = *child; tc_cache_n++;
        }
        return ret;
    }
    if (is_child) return 0;
    return real_xtc(dpy, src, dst, x, y, dx, dy, child);
}

int XPending(void *dpy) {
    if (!real_xpending) real_xpending = (xpending_fn)dlsym(RTLD_NEXT, "XPending");
    x_pending++;
    if (is_child) return 0;   // a clone has no X connection: no events
    return real_xpending(dpy);
}

int XFlush(void *dpy) {
    static int (*real)(void *);
    if (is_child) return 1;
    if (!real) real = (int (*)(void *))dlsym(RTLD_NEXT, "XFlush");
    return real(dpy);
}

int XSync(void *dpy, int discard) {
    static int (*real)(void *, int);
    if (is_child) return 1;
    if (!real) real = (int (*)(void *, int))dlsym(RTLD_NEXT, "XSync");
    return real(dpy, discard);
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


static unsigned char *stub_page;
static int stub_count;

static unsigned char *alloc_stub(void *target) {
    if (!stub_page) {
        for (uintptr_t a = 0x20000000UL; a < 0x60000000UL && !stub_page; a += 0x100000UL) {
            void *p = mmap((void *)a, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
                           -1, 0);
            if (p != MAP_FAILED) {
                stub_page = p;
            }
        }
        if (!stub_page) {
            fprintf(stderr, "ABP_TURBO no free stub page in 0x20000000-0x60000000\n");
            return NULL;
        }
    } else if (mprotect(stub_page, 4096, PROT_READ | PROT_WRITE) != 0) {
        perror("ABP_TURBO mprotect stub page");
        return NULL;
    }
    if (stub_count >= 4096 / 16) {
        return NULL;
    }
    unsigned char *stub = stub_page + 16 * stub_count++;
    uint64_t t = (uint64_t)(uintptr_t)target;
    stub[0] = 0x48; stub[1] = 0xB8;             // movabs rax, imm64
    memcpy(stub + 2, &t, 8);
    stub[10] = 0xFF; stub[11] = 0xE0;           // jmp rax
    mprotect(stub_page, 4096, PROT_READ | PROT_EXEC);
    return stub;
}

// Redirect the 5-byte `call rel32` at `site` to `target` through a stub. Refuses unless the bytes are exactly a call
// of `expected`, so a different build is left untouched. Returns 1 when installed.
static int redirect_call(uintptr_t site, uintptr_t expected, void *target, const char *what) {
    unsigned char *code = (unsigned char *)site;
    int32_t rel;
    memcpy(&rel, code + 1, 4);
    if (code[0] != 0xE8 || site + 5 + (int64_t)rel != expected) {
        fprintf(stderr, "ABP_TURBO unexpected bytes at 0x%lx; %s not installed\n", site, what);
        return 0;
    }
    unsigned char *stub = alloc_stub(target);
    if (!stub) {
        return 0;
    }
    int32_t new_rel = (int32_t)((int64_t)(uintptr_t)stub - (int64_t)(site + 5));
    uintptr_t page = site & ~0xFFFUL;
    if (mprotect((void *)page, 0x2000, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
        perror("ABP_TURBO mprotect text");
        return 0;
    }
    memcpy(code + 1, &new_rel, 4);
    mprotect((void *)page, 0x2000, PROT_READ | PROT_EXEC);
    return 1;
}

// main's `call IsaacRender` (0x4ef141) goes to render_gate.
static void patch_render_call(void) {
    render_patched = redirect_call(MAIN_CALL_RENDER, ISAAC_RENDER, (void *)&render_gate, "render gate");
}

// The three calls of LuaEngine::PreActionHookB / PreActionHookF in Manager's input queries go to input_hook_b / _f.
static void patch_input_calls(void) {
    Dl_info info;
    if (!dladdr((void *)ENTITY_GET_TYPE, &info) || (uintptr_t)info.dli_saddr != ENTITY_GET_TYPE || !info.dli_sname ||
        strcmp(info.dli_sname, "_ZNK6Entity7GetTypeEv") != 0) {
        fprintf(stderr, "ABP_TURBO native input not installed: Entity::GetType is not at 0x%lx\n", ENTITY_GET_TYPE);
        return;
    }
    input_patched += redirect_call(CALL_HOOK_PRESSED, PRE_ACTION_HOOK_B, (void *)&input_hook_b, "native input (pressed)");
    input_patched += redirect_call(CALL_HOOK_TRIGGERED, PRE_ACTION_HOOK_B, (void *)&input_hook_b,
                                   "native input (triggered)");
    input_patched += redirect_call(CALL_HOOK_VALUE, PRE_ACTION_HOOK_F, (void *)&input_hook_f, "native input (value)");
}

// Seeds::SetStartSeed(0)'s `call RandomU32` (0x863680) goes to start_seed_draw.
static void patch_start_seed_call(void) {
    start_patched = redirect_call(START_SEED_CALL, RANDOM_U32, (void *)&start_seed_draw, "start-seed override");
}


#include "abp_fast.inc"

// ---------------------------------------------------------------------------------------------------------------
// ABP_WATCH_PID=<pid> (environment, read once when the library loads): the instance ends itself with _exit(0) within
// about two seconds of that process disappearing. The fork sampler's workers set it to their own pid: a worker that
// is terminated cannot stop its instance, which would otherwise run on without a client at full speed. The watcher
// is a thread of the root process only (threads do not survive fork()); clones end with their connection.
static void *watch_pid_main(void *arg) {
    pid_t pid = (pid_t)(long)arg;
    for (;;) {
        struct timespec ts = {2, 0};
        nanosleep(&ts, NULL);
        if (kill(pid, 0) != 0 && errno == ESRCH) _exit(0);
    }
    return NULL;
}

__attribute__((constructor)) static void watch_pid_init(void) {
    const char *v = secure_getenv("ABP_WATCH_PID");
    long pid = v ? atol(v) : 0;
    // only in the game itself: the library is preloaded into the shell commands the game runs too (cp, rm for its mod
    // folders), and those crashed about half the time with this thread running
    char exe[512];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n <= 0) return;
    exe[n] = 0;
    const char *base = strrchr(exe, '/');
    if (strncmp(base ? base + 1 : exe, "isaac", 5) != 0) return;
    if (pid > 1) {

        resolve();
        pthread_t t;
        if (pthread_create(&t, NULL, watch_pid_main, (void *)pid) == 0) pthread_detach(t);
    }
}
