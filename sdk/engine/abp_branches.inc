// ---- ABP_FORK: see the header ----

// Every pthread mutex the executable initialises, in creation order. The spin lock guards the table (mutexes are made
// and destroyed by several game threads) and is held across the fork.
#define MAX_GAME_MUTEXES 16384
static pthread_mutex_t *game_mutexes[MAX_GAME_MUTEXES];
static unsigned char game_mutex_got[MAX_GAME_MUTEXES];
static int n_game_mutexes;
static volatile int registry_lock;
static uint64_t mutex_dropped, mutex_inits, mutex_destroys;
static uint64_t fork_mutex_missed, fork_mutex_self, fork_mutex_passes, clone_lock_passed;
static int (*real_mutex_init)(pthread_mutex_t *, const pthread_mutexattr_t *);
static int (*real_mutex_destroy)(pthread_mutex_t *);
static int (*real_mutex_lock)(pthread_mutex_t *);
static int (*real_mutex_trylock)(pthread_mutex_t *);
static int (*real_mutex_unlock)(pthread_mutex_t *);

static void resolve_mutex(void) {
    real_mutex_init = (int (*)(pthread_mutex_t *, const pthread_mutexattr_t *))dlsym(RTLD_NEXT, "pthread_mutex_init");
    real_mutex_destroy = (int (*)(pthread_mutex_t *))dlsym(RTLD_NEXT, "pthread_mutex_destroy");
    real_mutex_trylock = (int (*)(pthread_mutex_t *))dlsym(RTLD_NEXT, "pthread_mutex_trylock");
    real_mutex_unlock = (int (*)(pthread_mutex_t *))dlsym(RTLD_NEXT, "pthread_mutex_unlock");
    real_mutex_lock = (int (*)(pthread_mutex_t *))dlsym(RTLD_NEXT, "pthread_mutex_lock");
}

static void registry_acquire(void) {
    while (__sync_lock_test_and_set(&registry_lock, 1)) {
        sched_yield();
    }
}

static void registry_release(void) {
    __sync_lock_release(&registry_lock);
}

int pthread_mutex_init(pthread_mutex_t *m, const pthread_mutexattr_t *attr) {
    if (!real_mutex_lock) resolve_mutex();
    int r = real_mutex_init(m, attr);
    if (r == 0 && from_game(__builtin_return_address(0))) {
        registry_acquire();
        mutex_inits++;
        if (n_game_mutexes < MAX_GAME_MUTEXES) {
            game_mutexes[n_game_mutexes++] = m;
        } else {
            mutex_dropped++;
        }
        registry_release();
    }
    return r;
}

int pthread_mutex_destroy(pthread_mutex_t *m) {
    if (!real_mutex_lock) resolve_mutex();
    if (from_game(__builtin_return_address(0))) {
        registry_acquire();
        mutex_destroys++;
        for (int i = n_game_mutexes - 1; i >= 0; i--) {
            if (game_mutexes[i] == m) {
                game_mutexes[i] = game_mutexes[--n_game_mutexes];
                break;
            }
        }
        registry_release();
    }
    return real_mutex_destroy(m);
}

int pthread_mutex_lock(pthread_mutex_t *m) {
    if (__builtin_expect(!real_mutex_lock, 0)) resolve_mutex();
    if (__builtin_expect(is_child, 0) && from_game(__builtin_return_address(0))) {
        // One thread: nobody to wait for. A lock that cannot be had was left by a thread that does not exist here.
        if (real_mutex_trylock(m) != 0) clone_lock_passed++;
        return 0;
    }
    return real_mutex_lock(m);
}

// Before the fork (main thread): take every registered mutex, without ever waiting while holding others for long: a
// thread that holds one we want and waits for one we have gets it back when we let go of all of them every 16 passes.
// A mutex this thread already holds (the code above us in the stack, not recursive) is left alone.
static pid_t fork_parent_tid;

static void game_mutexes_hold(void) {
    if (!real_mutex_lock) resolve_mutex();
    registry_acquire();
    fork_parent_tid = (pid_t)syscall(SYS_gettid);
    int n = n_game_mutexes;
    memset(game_mutex_got, 0, (size_t)n);
    for (int pass = 0; pass < 400; pass++) {
        int missing = 0;
        for (int i = 0; i < n; i++) {
            if (game_mutex_got[i]) continue;
            if (real_mutex_trylock(game_mutexes[i]) == 0) {
                game_mutex_got[i] = 1;
            } else if (game_mutexes[i]->__data.__owner == fork_parent_tid) {
                game_mutex_got[i] = 2;   // ours already
            } else {
                missing++;
            }
        }
        if (!missing) break;
        fork_mutex_passes++;
        if (pass % 16 == 15) {
            for (int i = 0; i < n; i++) {
                if (game_mutex_got[i] == 1) {
                    real_mutex_unlock(game_mutexes[i]);
                    game_mutex_got[i] = 0;
                }
            }
        }
        struct timespec ts = {0, 50000};
        real_nanosleep(&ts, NULL);
    }
    for (int i = 0; i < n; i++) {
        if (!game_mutex_got[i]) fork_mutex_missed++;
        else if (game_mutex_got[i] == 2) fork_mutex_self++;
    }
}

static void game_mutexes_release_parent(void) {
    for (int i = 0; i < n_game_mutexes; i++) {
        if (game_mutex_got[i] == 1) real_mutex_unlock(game_mutexes[i]);
    }
    registry_release();
}

// In the clone the thread has a new id, which glibc's recursive and error-checking unlocks compare with the owner
// field, so the mutexes are not unlocked but set to their free state (glibc's layout: lock word, count, owner, users;
// the kind stays). One this thread held before the protocol keeps its hold, under the new id.
static void game_mutexes_release_child(void) {
    pid_t me = (pid_t)syscall(SYS_gettid);
    for (int i = 0; i < n_game_mutexes; i++) {
        pthread_mutex_t *m = game_mutexes[i];
        int recursive_hold = game_mutex_got[i] == 1 && m->__data.__owner == fork_parent_tid && m->__data.__count > 1;
        if (game_mutex_got[i] == 2) {
            m->__data.__owner = me;
        } else if (recursive_hold) {
            m->__data.__count--;
            m->__data.__owner = me;
        } else {
            m->__data.__lock = 0;
            m->__data.__count = 0;
            m->__data.__owner = 0;
            m->__data.__nusers = 0;
        }
    }
    registry_release();
}

static uint64_t ft_reaped_ns;   // CPU of the reaped clones, exit included (getrusage of wait4; ABP_FORK_TIMES)


#define CS_P 8
#define CS_SLOTS 4096
#define CS_MAPS_EVERY 16
static const char *const CS_NAMES[CS_P] = {"other", "episode", "snap", "hurt", "fatal", "random", "cf", "fork_many"};
enum {
    CSF_FORKS, CSF_FORK_WALL_NS, CSF_FORK_SYS_WALL_NS, CSF_FORK_CPU_NS, CSF_FORK_WALL_MAX_NS, CSF_RSS_KB, CSF_PTE_KB,
    CSF_MAPS, CSF_MAPS_N,
    CSF_CLONES, CSF_FRAMES, CSF_CPU_START_NS, CSF_CPU_SIM_NS, CSF_FLT_START, CSF_FLT_SIM, CSF_EXITS,
    CSF_REAPED, CSF_CPU_TOTAL_NS, CSF_CPU_TEARDOWN_NS, CSF_REAPED_NOEXIT, CSF_CPU_NOEXIT_NS,
    CSF_N = 24
};
struct cs_slot { int64_t pid; uint64_t cpu_exit_ns, kids_ns, reserved; };
struct cs_map {
    char magic[8];          // "ABPCLST1"
    uint64_t version, root_pid, n_purposes, n_fields, n_slots, slots_lost;
    uint64_t vis_checks, vis_mismatches, reserved;   // (v3, G: the bridge's native visible check mode 2, ABP_VIS_CHECK)
    uint64_t f[CS_P][CSF_N];
    struct cs_slot slot[CS_SLOTS];   // a clone's CPU at ABP_EXIT (and its reaped children's) until its parent reaps it
};
static int cs_purpose;          // the purpose of this process's next forks
static int cs_own = -1;         // (a clone) the purpose it was forked with
static uint32_t cs_frame0;      // (a clone) the game's frame counter at its fork
static int cs_first_seen;
static uint64_t cs_cpu_first, cs_flt_first, cs_nforks;
static uint8_t children_purpose[MAX_CHILDREN];   // (the forking process) per child in children[]

static inline struct cs_map *csm(void) { return (struct cs_map *)cs; }
static inline void cs_add(int p, int f, uint64_t v) { __atomic_fetch_add(&csm()->f[p][f], v, __ATOMIC_RELAXED); }
static inline void cs_max(int p, int f, uint64_t v) {
    uint64_t cur = __atomic_load_n(&csm()->f[p][f], __ATOMIC_RELAXED);
    while (v > cur && !__atomic_compare_exchange_n(&csm()->f[p][f], &cur, v, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}
static uint64_t cs_kids_ns(void) {   // the CPU of this process's reaped children (and theirs): in wait4's rusage
    struct rusage ru;
    if (getrusage(RUSAGE_CHILDREN, &ru) != 0) return 0;
    return (uint64_t)ru.ru_utime.tv_sec * 1000000000ULL + (uint64_t)ru.ru_utime.tv_usec * 1000ULL +
           (uint64_t)ru.ru_stime.tv_sec * 1000000000ULL + (uint64_t)ru.ru_stime.tv_usec * 1000ULL;
}
static uint64_t cs_minflt(void) {
    struct rusage ru;
    return getrusage(RUSAGE_SELF, &ru) == 0 ? (uint64_t)ru.ru_minflt : 0;
}

static void cs_init(void) {
    const char *dir = getenv("ABP_CLONE_STATS");
    if (!dir || !*dir) return;
    char path[4096];
    snprintf(path, sizeof path, "%s/clone-stats-%d.bin", dir, (int)getpid());
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0 || ftruncate(fd, (off_t)sizeof(struct cs_map)) != 0) {
        fprintf(stderr, "ABP_CLONE_STATS: cannot create %s: %s\n", path, strerror(errno));
        if (fd >= 0) close(fd);
        return;
    }
    void *m = mmap(NULL, sizeof(struct cs_map), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) {
        fprintf(stderr, "ABP_CLONE_STATS: mmap %s: %s\n", path, strerror(errno));
        return;
    }
    struct cs_map *c = (struct cs_map *)m;
    memcpy(c->magic, "ABPCLST1", 8);
    c->version = 3; c->root_pid = (uint64_t)getpid(); c->n_purposes = CS_P; c->n_fields = CSF_N; c->n_slots = CS_SLOTS;
    cs = m;
    fprintf(stderr, "ABP_CLONE_STATS %s\n", path);
}

static char *cs_set_purpose(const char *name) {
    int p = 0;
    for (int i = 0; i < CS_P; i++) if (strcmp(name, CS_NAMES[i]) == 0) p = i;
    cs_purpose = p;
    return (char *)CS_NAMES[p];
}

// /proc/self/status VmRSS and VmPTE (kB)
static void cs_status(uint64_t *rss, uint64_t *pte) {
    *rss = *pte = 0;
    char buf[8192];
    int fd = open("/proc/self/status", O_RDONLY);
    if (fd < 0) return;
    ssize_t n = read(fd, buf, sizeof buf - 1);
    close(fd);
    if (n <= 0) return;
    buf[n] = 0;
    char *a = strstr(buf, "VmRSS:"), *b = strstr(buf, "VmPTE:");
    if (a) *rss = strtoull(a + 6, NULL, 10);
    if (b) *pte = strtoull(b + 6, NULL, 10);
}

static uint64_t cs_maps(void) {
    char buf[65536];
    uint64_t lines = 0;
    int fd = open("/proc/self/maps", O_RDONLY);
    if (fd < 0) return 0;
    ssize_t n;
    while ((n = read(fd, buf, sizeof buf)) > 0) {
        for (ssize_t i = 0; i < n; i++) lines += buf[i] == '\n';
    }
    close(fd);
    return lines;
}

// the first loop tick of a clone that sees the game's frame counter move: the end of its start
static void cs_tick(void) {
    if (!is_child || cs_first_seen || read_u32(G_GAME, GAME_FRAMECOUNT) == cs_frame0) return;
    cs_first_seen = 1;
    cs_cpu_first = real_ns(CLOCK_PROCESS_CPUTIME_ID);
    cs_flt_first = cs_minflt();
}

// ABP_EXIT in a clone: its frames and CPU, its CPU at the exit for the parent's teardown figure
static void cs_exit(void) {
    if (!cs || !is_child || cs_own < 0) return;
    uint64_t cpu = real_ns(CLOCK_PROCESS_CPUTIME_ID), flt = cs_minflt();
    int p = cs_own;
    cs_add(p, CSF_FRAMES, (uint64_t)(uint32_t)(read_u32(G_GAME, GAME_FRAMECOUNT) - cs_frame0));
    if (cs_first_seen) {
        cs_add(p, CSF_CPU_START_NS, cs_cpu_first); cs_add(p, CSF_CPU_SIM_NS, cpu - cs_cpu_first);
        cs_add(p, CSF_FLT_START, cs_flt_first); cs_add(p, CSF_FLT_SIM, flt - cs_flt_first);
    } else {
        cs_add(p, CSF_CPU_START_NS, cpu); cs_add(p, CSF_FLT_START, flt);
    }
    cs_add(p, CSF_EXITS, 1);
    struct cs_map *c = csm();
    int64_t me = (int64_t)getpid();
    for (int k = 0; k < CS_SLOTS; k++) {   // (open addressing by pid; a stale slot of the same pid is reused)
        struct cs_slot *sl = &c->slot[((uint64_t)me * 2654435761u + (uint64_t)k) % CS_SLOTS];
        int64_t cur = __atomic_load_n(&sl->pid, __ATOMIC_ACQUIRE);
        if (cur == me || (cur == 0 && __atomic_compare_exchange_n(&sl->pid, &cur, me, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))) {
            sl->kids_ns = cs_kids_ns();
            __atomic_store_n(&sl->cpu_exit_ns, cpu + 1, __ATOMIC_RELEASE);   // (+1: 0 = not written yet)
            return;
        }
    }
    __atomic_fetch_add(&c->slots_lost, 1, __ATOMIC_RELAXED);
}

// a child reaped (wait4's rusage): its whole CPU; teardown when it left its CPU at ABP_EXIT
static void cs_reaped(pid_t pid, int p, uint64_t total) {
    struct cs_map *c = csm();
    for (int k = 0; k < CS_SLOTS; k++) {
        struct cs_slot *sl = &c->slot[((uint64_t)(int64_t)pid * 2654435761u + (uint64_t)k) % CS_SLOTS];
        int64_t cur = __atomic_load_n(&sl->pid, __ATOMIC_ACQUIRE);
        if (cur == 0) break;
        if (cur != (int64_t)pid) continue;
        uint64_t at = __atomic_exchange_n(&sl->cpu_exit_ns, 0, __ATOMIC_ACQ_REL);
        uint64_t kids = sl->kids_ns;
        __atomic_store_n(&sl->pid, -1, __ATOMIC_RELEASE);   // (a tombstone: later probes go on past it)
        if (at) {   // (wait4's rusage holds the clone's reaped children too: its own whole CPU = total - theirs)
            uint64_t own = total > kids ? total - kids : 0;
            cs_add(p, CSF_REAPED, 1); cs_add(p, CSF_CPU_TOTAL_NS, own);
            cs_add(p, CSF_CPU_TEARDOWN_NS, own > at - 1 ? own - (at - 1) : 0);
            return;
        }
        break;
    }
    cs_add(p, CSF_REAPED_NOEXIT, 1); cs_add(p, CSF_CPU_NOEXIT_NS, total);
}

static void reap_children_wait(int options) {
    int kept = 0;
    for (int i = 0; i < n_children; i++) {
        int status = 0;
        struct rusage ru;
        pid_t r = wait4(children[i], &status, options, &ru);
        if (r > 0) {
            uint64_t whole = (uint64_t)ru.ru_utime.tv_sec * 1000000000ULL + (uint64_t)ru.ru_utime.tv_usec * 1000ULL +
                             (uint64_t)ru.ru_stime.tv_sec * 1000000000ULL + (uint64_t)ru.ru_stime.tv_usec * 1000ULL;
            ft_reaped_ns += whole;
            if (cs) cs_reaped(r, children_purpose[i], whole);
        }
        if (r == 0) {
            children_purpose[kept] = children_purpose[i];
            children[kept++] = children[i];
        } else if (r > 0 && WIFSIGNALED(status)) {
            clones_signalled++;
            clone_last_signal = WTERMSIG(status);
        } else if (r > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0) {
            clones_exit0++;
        } else {
            clones_other++;
        }
    }
    n_children = kept;
}

static void reap_children(void) {
    reap_children_wait(WNOHANG);
}

// The clone's watchdog fired: it is stuck (or simply outlived ABP_FORK_ALARM). With ABP_FORK_HANG_DIR set, the main
// thread's stack goes to <dir>/hang-<pid>.txt first, so a deadlock on a lock another thread held at the fork shows up.
static const char *hang_dir;

static void clone_alarm(int sig) {
    (void)sig;
    if (hang_dir) {
        char path[4096];
        snprintf(path, sizeof path, "%s/hang-%d.txt", hang_dir, (int)getpid());
        int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) {
            void *frames[64];
            int n = backtrace(frames, 64);
            backtrace_symbols_fd(frames, n, fd);
            close(fd);
        }
    }
    _exit(14);
}


static const char *stack_dump_dir;
static volatile pid_t stack_main_tid;
static volatile int stack_dump_n;

static void stack_dump_handler(int sig, siginfo_t *info, void *uctx) {
    (void)info;
    if (!is_main_thread) {
        if (stack_main_tid > 0) syscall(SYS_tgkill, getpid(), stack_main_tid, sig);
        return;
    }
    char path[4096];
    snprintf(path, sizeof path, "%s/stack-%d-%d.txt", stack_dump_dir, (int)getpid(), stack_dump_n++);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;
    char head[96];
    int len = snprintf(head, sizeof head, "rip=0x%llx\n",
                       (unsigned long long)((ucontext_t *)uctx)->uc_mcontext.gregs[REG_RIP]);
    if (len > 0 && write(fd, head, (size_t)len) != len) {
        close(fd);
        return;
    }
    void *frames[64];
    int n = backtrace(frames, 64);
    backtrace_symbols_fd(frames, n, fd);
    close(fd);
}

static void stack_dump_install(void) {
    const char *d = getenv("ABP_STACK_DUMP_DIR");
    if (!d || !*d) return;
    stack_dump_dir = d;
    stack_main_tid = (pid_t)syscall(SYS_gettid);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = stack_dump_handler;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGUSR2, &sa, NULL);
}

// Game functions that return 0 at once in a clone (header). A line is applied only if the exported symbol at the
// address has exactly this name, so another build is left alone. The patch touches the clone's private copy of the
// code pages.
static const struct { uintptr_t va; const char *name; } CLONE_STUBS[] = {
    {0x887430UL, "_ZN4KAGE6System13TrophyManager16UnlockTrophyByIdEj"},
    {0x8873E0UL, "_ZN4KAGE6System13TrophyManager18UnlockTrophyByNameEPKc"},
    {0x887520UL, "_ZN4KAGE6System13TrophyManager21SetTrophyProgressByIDEjii"},
    {0x8874C0UL, "_ZN4KAGE6System13TrophyManager23SetTrophyProgressByNameEPKcii"},
    {0x885CE0UL, "_ZN4KAGE6System18LeaderboardManager11UploadScoreEPNS0_15LeaderboardDataEiPhPFvbbiiPvES5_"},
    {0x885B70UL, "_ZN4KAGE6System18LeaderboardManager11UploadScoreEPNS0_15LeaderboardDataEiPhmPFvbbiiPvEPFvbS5_ES5_"},
    {0x8860B0UL, "_ZN4KAGE6System18LeaderboardManager20DownloadFriendScoresEPNS0_15LeaderboardDataEPFvPNS0_16LeaderboardEntryEiPvES6_"},
    {0x885F60UL, "_ZN4KAGE6System18LeaderboardManager25DownloadSurroundingScoresEPNS0_15LeaderboardDataEiPFvPNS0_16LeaderboardEntryEiPvES6_"},
    {0x885E20UL, "_ZN4KAGE6System18LeaderboardManager17DownloadRankRangeEPNS0_15LeaderboardDataEiiPFvPNS0_16LeaderboardEntryEiPvES6_"},
    {0x885A40UL, "_ZN4KAGE6System18LeaderboardManager14GetLeaderboardEPKcNS0_22LeaderboardManagerBase9eSortModeEPFvPNS0_15LeaderboardDataEPvES8_"},
    {0x886300UL, "_ZN4KAGE6System18LeaderboardManager9AttachUGCEPNS0_15LeaderboardDataEmPFvbPvES4_"},
    {0x8861E0UL, "_ZN4KAGE6System18LeaderboardManager9AttachUGCEymPFvbPvES2_"},
    {0x887DF0UL, "_ZN4KAGE6System10UgcManager9UploadUGCEPcPvjPFvmbS3_ES3_"},
    {0x887F20UL, "_ZN4KAGE6System10UgcManager11DownloadUGCEmPFvPvjbS2_ES2_"},
    {0x887CD0UL, "_ZN4KAGE6System10UgcManager9AttachUGCEmPNS0_15LeaderboardDataEPFvbPvES4_"},
};
static int clone_stubbed;

static void clone_stub_steam(void) {
    static const unsigned char ret0[3] = {0x31, 0xC0, 0xC3};   // xor eax, eax; ret
    for (size_t i = 0; i < sizeof CLONE_STUBS / sizeof CLONE_STUBS[0]; i++) {
        uintptr_t va = CLONE_STUBS[i].va, page = va & ~0xFFFUL;
        Dl_info info;
        if (!dladdr((void *)va, &info) || (uintptr_t)info.dli_saddr != va || !info.dli_sname ||
            strcmp(info.dli_sname, CLONE_STUBS[i].name) != 0) {
            continue;
        }
        if (mprotect((void *)page, 0x2000, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) continue;
        memcpy((void *)va, ret0, sizeof ret0);
        mprotect((void *)page, 0x2000, PROT_READ | PROT_EXEC);
        clone_stubbed++;
    }
}


static int fm_pipe[2] = {-1, -1};
static int fm_keep_fd = -1;

static char *fm_open(void) {
    if (fm_pipe[0] >= 0) close(fm_pipe[0]);
    if (fm_pipe[1] >= 0) close(fm_pipe[1]);
    fm_pipe[0] = fm_pipe[1] = fm_keep_fd = -1;
    if (pipe(fm_pipe) != 0) return NULL;
    fm_keep_fd = fm_pipe[1];
    return "1";
}

static char *fm_result(const char *text) {
    if (!is_child || fm_keep_fd < 0) return NULL;
    char line[512];
    int n = snprintf(line, sizeof line, "%s\n", text);
    if (n <= 0 || n >= (int)sizeof line) return NULL;
    ssize_t w;
    do {
        w = write(fm_keep_fd, line, (size_t)n);
    } while (w < 0 && errno == EINTR);
    return w == n ? "1" : NULL;
}

static char *fm_collect(long want, int wait_all) {
    static char out[16384];
    size_t have = 0;
    long lines = 0;
    if (fm_pipe[0] < 0) return NULL;
    uint64_t t0 = real_ns(CLOCK_MONOTONIC);
    if (fm_pipe[1] >= 0) close(fm_pipe[1]);
    fm_pipe[1] = fm_keep_fd = -1;
    while (lines < want && have < sizeof out - 1) {
        ssize_t r = read(fm_pipe[0], out + have, sizeof out - 1 - have);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        for (ssize_t i = 0; i < r; i++) {
            if (out[have + i] == '\n') {
                out[have + i] = ';';
                lines++;
            }
        }
        have += (size_t)r;
    }
    out[have] = 0;
    close(fm_pipe[0]);
    fm_pipe[0] = -1;
    reap_children_wait(wait_all ? 0 : WNOHANG);   // wait_all (diagnostic): until every clone has exited
    ft_collect_ns += real_ns(CLOCK_MONOTONIC) - t0;
    return out;
}

// In the clone: every channel shared with the parent becomes private (header list).
static void child_isolate(void) {
    int first_generation = !is_child_done;
    is_child_done = 1;
    is_child = 1;
    n_children = 0;
    if (stack_dump_dir) stack_main_tid = (pid_t)syscall(SYS_gettid);   // diagnostic SIGUSR2 dump: this clone's thread
    if (first_generation) clone_stub_steam();   // a clone of a clone inherits the patched pages
    stats_path = NULL;
    const char *prof_clones = real_getenv ? real_getenv("ABP_PROF_CLONES") : NULL;
    if (prof_path && prof_clones) {
        // diagnostic (header, ABP_PROF_STACK): this clone samples into files of its own; interval timers are not
        // inherited by fork(), so the timer is set again
        static char clone_prof[4096], clone_stats[4096];
        snprintf(clone_prof, sizeof clone_prof, "%s/clone-%d.prof", prof_clones, (int)getpid());
        snprintf(clone_stats, sizeof clone_stats, "%s/clone-%d.stats", prof_clones, (int)getpid());
        prof_path = clone_prof;
        stats_path = clone_stats;
        prof_count = prof_flushed = 0;
        prof_stack_count = prof_stack_flushed = 0;
        struct itimerval it = {{0, 1000}, {0, 1000}};
        setitimer(ITIMER_PROF, &it, NULL);
    } else if (prof_path) {
        struct itimerval off = {{0, 0}, {0, 0}};
        setitimer(ITIMER_PROF, &off, NULL);
        prof_path = NULL;
    }
    const char *a = real_getenv ? real_getenv("ABP_FORK_ALARM") : NULL;
    long alarm_s = a ? atol(a) : 120;
    hang_dir = real_getenv ? real_getenv("ABP_FORK_HANG_DIR") : NULL;
    signal(SIGALRM, clone_alarm);
    alarm(alarm_s > 0 ? (unsigned)alarm_s : 0);
    int fds[1024], n = 0;
    DIR *d = opendir("/proc/self/fd");
    if (!d) return;
    int dfd = dirfd(d);
    struct dirent *e;
    while ((e = readdir(d)) && n < 1024) {
        int fd = atoi(e->d_name);
        if (e->d_name[0] >= '0' && e->d_name[0] <= '9' && fd > 2 && fd != dfd) fds[n++] = fd;
    }
    closedir(d);
    int sv[2] = {-1, -1};
    int devnull = open("/dev/null", O_RDWR);
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) sv[0] = sv[1] = -1;   // sv[0] stays open and unread
    for (int i = 0; i < n; i++) {
        int fd = fds[i];
        struct stat st;
        char link[64], target[4096];
        if (fd == devnull || fd == sv[0] || fd == sv[1] || fd == fm_keep_fd || fstat(fd, &st) != 0) continue;
        snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
        ssize_t len = readlink(link, target, sizeof target - 1);
        target[len > 0 ? len : 0] = 0;
        int flags = fcntl(fd, F_GETFL), fdflags = fcntl(fd, F_GETFD);
        int replaced = -1;
        if (S_ISSOCK(st.st_mode) || S_ISFIFO(st.st_mode)) {
            replaced = sv[1];
        } else if (strncmp(target, "anon_inode:", 11) == 0) {
            replaced = devnull;
        } else if (S_ISREG(st.st_mode)) {
            if ((flags & O_ACCMODE) == O_RDONLY) {
                off_t at = lseek(fd, 0, SEEK_CUR);
                int own = open(link, O_RDONLY);
                if (own >= 0) {
                    if (at > 0) lseek(own, at, SEEK_SET);
                    if (dup2(own, fd) >= 0) isolated_fds++;
                    close(own);
                    if (fdflags >= 0) fcntl(fd, F_SETFD, fdflags);
                }
                continue;
            }
            replaced = devnull;
        }
        if (replaced >= 0 && dup2(replaced, fd) >= 0) {
            isolated_fds++;
            if (fdflags >= 0) fcntl(fd, F_SETFD, fdflags);
        }
    }
    if (sv[1] >= 0) close(sv[1]);
    if (devnull >= 0) close(devnull);
}


static int fork_lite = -1;   // -1: not read from the environment yet
static uint64_t fork_lite_n, fork_lite_refused;

static int one_thread(void) {
    char buf[1024];
    int fd = open("/proc/self/stat", O_RDONLY);
    if (fd < 0) return 0;
    ssize_t n = read(fd, buf, sizeof buf - 1);
    close(fd);
    if (n <= 0) return 0;
    buf[n] = 0;
    char *p = strrchr(buf, ')');   // after the command name: state is field 3, num_threads field 20
    if (!p) return 0;
    int field = 2;
    for (p++; *p; p++) {
        if (*p == ' ' && ++field == 20) return atol(p + 1) == 1;
    }
    return 0;
}

static int game_mutexes_free(void) {
    for (int i = 0; i < n_game_mutexes; i++) {
        pthread_mutex_t *m = game_mutexes[i];
        if (m->__data.__lock || m->__data.__count || m->__data.__owner || m->__data.__nusers) return 0;
    }
    return 1;
}

static char *fork_game(void) {
    static char answer[24];
    reap_children();
    if (n_children >= MAX_CHILDREN) {
        fork_failures++;
        return "-1";
    }
    uint64_t t0 = real_ns(CLOCK_MONOTONIC);
    ft_t0 = t0;
    fflush(NULL);   // buffered output written once, by the parent
    int lite = 0;
    if (fork_lite < 0) {
        const char *v = real_getenv ? real_getenv("ABP_FORK_LITE") : NULL;
        fork_lite = v && atoi(v) > 0;
    }
    if (fork_lite && is_child) {
        lite = one_thread() && game_mutexes_free();
        if (lite) fork_lite_n++;
        else fork_lite_refused++;
    }
    uint64_t cs_rss = 0, cs_pte = 0, cs_mp = 0;
    int cs_p = cs_purpose;
    if (cs) {   // (ABP_CLONE_STATS: read before the fork's clock starts again below; t0 .. t3 stays the fork's wall)
        cs_status(&cs_rss, &cs_pte);
        if (cs_nforks++ % CS_MAPS_EVERY == 0) cs_mp = cs_maps() + 1;
        t0 = real_ns(CLOCK_MONOTONIC);
        ft_t0 = t0;
    }
    if (!lite) game_mutexes_hold();
    uint64_t t1 = real_ns(CLOCK_MONOTONIC);
    uint64_t cs_c0 = cs ? real_ns(CLOCK_THREAD_CPUTIME_ID) : 0;
    pid_t pid = fork();
    if (pid == 0) {
        uint64_t c0 = real_ns(CLOCK_MONOTONIC);
        if (cs) {
            cs_own = cs_p; cs_frame0 = read_u32(G_GAME, GAME_FRAMECOUNT); cs_first_seen = 0; cs_nforks = 0;
            cs_add(cs_p, CSF_CLONES, 1);
        }
        is_child = 1;
        if (!lite) game_mutexes_release_child();
        uint64_t c1 = real_ns(CLOCK_MONOTONIC);
        child_isolate();
        ft_born_ns = real_ns(CLOCK_MONOTONIC);
        ft_isolate_ns = ft_born_ns - c0;
        ft_n = ft_total_ns = ft_hold_ns = ft_sys_ns = ft_collect_ns = ft_reaped_ns = 0;
        ft_hold_ns = c1 - c0;   // in a clone: the time it took to set the held mutexes free
        return "0";
    }
    uint64_t t2 = real_ns(CLOCK_MONOTONIC);
    uint64_t cs_c1 = cs ? real_ns(CLOCK_THREAD_CPUTIME_ID) : 0;
    if (!lite) game_mutexes_release_parent();
    uint64_t t3 = real_ns(CLOCK_MONOTONIC);
    if (cs && pid > 0) {
        cs_add(cs_p, CSF_FORKS, 1); cs_add(cs_p, CSF_FORK_WALL_NS, t3 - t0); cs_add(cs_p, CSF_FORK_SYS_WALL_NS, t2 - t1);
        cs_add(cs_p, CSF_FORK_CPU_NS, cs_c1 - cs_c0); cs_max(cs_p, CSF_FORK_WALL_MAX_NS, t3 - t0);
        cs_add(cs_p, CSF_RSS_KB, cs_rss); cs_add(cs_p, CSF_PTE_KB, cs_pte);
        if (cs_mp) { cs_add(cs_p, CSF_MAPS, cs_mp - 1); cs_add(cs_p, CSF_MAPS_N, 1); }
    }
    fork_last_us = (t3 - t0) / 1000;
    ft_n++;
    ft_total_ns += t3 - t0;
    ft_hold_ns += t1 - t0;
    ft_sys_ns += t2 - t1;
    if (pid < 0) {
        fork_failures++;
        return "-1";
    }
    forks++;
    children_purpose[n_children] = (uint8_t)cs_p;
    children[n_children++] = pid;
    snprintf(answer, sizeof answer, "%d", (int)pid);
    return answer;
}
