typedef void (*gl_getiv_fn)(unsigned, int *);
typedef void (*gl_u_fn)(unsigned);
typedef void (*gl_uu_fn)(unsigned, unsigned);
typedef void (*gl_ui_fn)(unsigned, int);
typedef void (*gl_read_fn)(int, int, int, int, unsigned, unsigned, void *);
static int grab_end_of_tick;
static int grab_fd = -1, grab_every = 1, grab_w, grab_h, grab_win_w, grab_win_h;
static unsigned long long grab_frames, grab_swaps, grab_errors;
static unsigned char *grab_buf;
static struct sigaction grab_old_pipe;
static char grab_answer[160];

static char *grab_status(void) {
    snprintf(grab_answer, sizeof grab_answer, "frames=%llu swaps=%llu win=%dx%d err=%llu", grab_frames, grab_swaps,
             grab_win_w, grab_win_h, grab_errors);
    return grab_answer;
}

static char *grab_gate(const char *arg) {
    if (strcmp(arg, "_STATUS") == 0) return grab_status();
    if (strcmp(arg, "_OFF") == 0) {
        if (grab_fd >= 0) {
            close(grab_fd);
            grab_fd = -1;
            sigaction(SIGPIPE, &grab_old_pipe, NULL);
        }
        return grab_status();
    }
    if (strncmp(arg, "_ON:", 4) != 0 || is_child) return NULL;
    int every = 0, w = 0, h = 0, n = 0;
    if (sscanf(arg + 4, "%d:%d:%d:%n", &every, &w, &h, &n) != 3 || n <= 0 || every < 1 || w < 0 || h < 0 || (!w != !h) ||
        w > 8192 || h > 8192) return NULL;
    if (grab_fd >= 0) return NULL;
    unsigned char *buf = realloc(grab_buf, w ? (size_t)w * h * 3 : 1);
    if (!buf) return NULL;
    grab_buf = buf;
    struct sigaction ign;
    memset(&ign, 0, sizeof ign);
    ign.sa_handler = SIG_IGN;
    sigaction(SIGPIPE, &ign, &grab_old_pipe);
    // non-blocking open: a FIFO nobody reads yet fails (ENXIO; the caller tries again) instead of stopping the game
    int fd = open(arg + 4 + n, O_WRONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        sigaction(SIGPIPE, &grab_old_pipe, NULL);
        return NULL;
    }
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);   // writes wait for the reader
    grab_fd = fd;
    grab_every = every;
    grab_end_of_tick = !w && every == 2;
    grab_w = w;
    grab_h = h;
    grab_frames = grab_swaps = grab_errors = 0;
    grab_win_w = grab_win_h = 0;
    return grab_status();
}

static void grab_frame(void *dpy, unsigned long drawable) {
    static gl_getiv_fn getiv;
    static gl_u_fn read_buffer;
    static gl_uu_fn bind_fb, bind_buf;
    static gl_ui_fn pixel_store;
    static gl_read_fn read_pixels;
    // Whole-window 30 Hz capture uses the second swap, not the earlier subframe.
    if (grab_swaps++ % (unsigned long long)grab_every != (unsigned long long)grab_end_of_tick) return;
    if (!read_pixels) {
        typedef void *(*getproc_fn)(const unsigned char *);
        getproc_fn getproc = (getproc_fn)dlsym(RTLD_DEFAULT, "glXGetProcAddressARB");
        if (!getproc) { grab_errors++; return; }
        getiv = (gl_getiv_fn)getproc((const unsigned char *)"glGetIntegerv");
        read_buffer = (gl_u_fn)getproc((const unsigned char *)"glReadBuffer");
        bind_fb = (gl_uu_fn)getproc((const unsigned char *)"glBindFramebuffer");
        bind_buf = (gl_uu_fn)getproc((const unsigned char *)"glBindBuffer");
        pixel_store = (gl_ui_fn)getproc((const unsigned char *)"glPixelStorei");
        read_pixels = (gl_read_fn)getproc((const unsigned char *)"glReadPixels");
        if (!getiv || !read_buffer || !bind_fb || !bind_buf || !pixel_store || !read_pixels) {
            read_pixels = NULL;
            grab_errors++;
            return;
        }
    }
    if (!grab_win_w) {
        typedef int (*xgwa_raw_fn)(void *, unsigned long, void *);
        static xgwa_raw_fn xgwa;
        if (!xgwa) xgwa = (xgwa_raw_fn)dlsym(RTLD_NEXT, "XGetWindowAttributes");
        unsigned char attrs[136];
        memset(attrs, 0, sizeof attrs);
        if (xgwa && xgwa(dpy, drawable, attrs)) {
            memcpy(&grab_win_w, attrs + 8, 4);   // XWindowAttributes: int x, y, width, height, ...
            memcpy(&grab_win_h, attrs + 12, 4);
        } else {
            grab_win_w = grab_win_h = -1;
        }
    }
    // A 0x0 request follows the real drawable (not the configured window).
    if (!grab_w) {
        if (grab_win_w < 1 || grab_win_h < 1 || grab_win_w > 8192 || grab_win_h > 8192) {
            grab_errors++;
            return;
        }
        unsigned char *buf = realloc(grab_buf, (size_t)grab_win_w * grab_win_h * 3);
        if (!buf) { grab_errors++; return; }
        grab_buf = buf;
        grab_w = grab_win_w;
        grab_h = grab_win_h;
    }
    int fb = 0, rb = 0, align = 4, row_len = 0, skip_rows = 0, skip_px = 0, pbo = 0;
    getiv(0x8CAA, &fb);         // GL_READ_FRAMEBUFFER_BINDING
    getiv(0x0C02, &rb);         // GL_READ_BUFFER
    getiv(0x0D05, &align);      // GL_PACK_ALIGNMENT
    getiv(0x0D02, &row_len);    // GL_PACK_ROW_LENGTH
    getiv(0x0D03, &skip_rows);  // GL_PACK_SKIP_ROWS
    getiv(0x0D04, &skip_px);    // GL_PACK_SKIP_PIXELS
    getiv(0x88ED, &pbo);        // GL_PIXEL_PACK_BUFFER_BINDING
    bind_fb(0x8CA8, 0);         // GL_READ_FRAMEBUFFER: the window's
    read_buffer(0x0405);        // GL_BACK
    bind_buf(0x88EB, 0);        // GL_PIXEL_PACK_BUFFER
    pixel_store(0x0D05, 1);
    pixel_store(0x0D02, 0);
    pixel_store(0x0D03, 0);
    pixel_store(0x0D04, 0);
    read_pixels(0, 0, grab_w, grab_h, 0x1907, 0x1401, grab_buf);   // GL_RGB, GL_UNSIGNED_BYTE
    pixel_store(0x0D05, align);
    pixel_store(0x0D02, row_len);
    pixel_store(0x0D03, skip_rows);
    pixel_store(0x0D04, skip_px);
    bind_buf(0x88EB, (unsigned)pbo);
    bind_fb(0x8CA8, (unsigned)fb);
    read_buffer((unsigned)rb);
    size_t left = (size_t)grab_w * grab_h * 3;
    const unsigned char *p = grab_buf;
    while (left > 0) {
        ssize_t k = write(grab_fd, p, left);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) { grab_errors++; return; }
        p += k;
        left -= (size_t)k;
    }
    grab_frames++;
}

char *getenv(const char *name) {
    if (name[0] == 'A' && strncmp(name, "ABP_", 4) == 0 && from_game(__builtin_return_address(0))) {
        if (strcmp(name, "ABP_FORK") == 0) {
            return fork_game();
        }
        if (strncmp(name, "ABP_GRAB", 8) == 0) return grab_gate(name + 8);
        if (strcmp(name, "ABP_OBS_INIT") == 0) {
            return obs_init();
        }
        if (strcmp(name, "ABP_FM_OPEN") == 0) return fm_open();
        if (strncmp(name, "ABP_FM_RESULT:", 14) == 0) return fm_result(name + 14);
        if (strncmp(name, "ABP_FM_COLLECT:", 15) == 0) return fm_collect(atol(name + 15), strstr(name + 15, ":w") != NULL);
        if (strcmp(name, "ABP_FM_PROBE") == 0) return getenv_ok;
        if (strncmp(name, "ABP_FORK_LITE:", 14) == 0) {   // see fork_lite; answers "<lite forks> <refused>"
            static char fl[64];
            fork_lite = atoi(name + 14) > 0;
            snprintf(fl, sizeof fl, "%llu %llu", (unsigned long long)fork_lite_n, (unsigned long long)fork_lite_refused);
            return fl;
        }
        if (strncmp(name, "ABP_MALLOC_INFO", 15) == 0) {   // diagnostic: "<arena> <in use> <free> <top free> <mmapped>"
            // bytes from mallinfo2; ABP_MALLOC_INFO:TRIM calls malloc_trim(0) first (returns free pages to the system)
            static char mi[200];
            int trimmed = -1;
            if (strcmp(name + 15, ":TRIM") == 0) trimmed = malloc_trim(0);
            struct mallinfo2 m = mallinfo2();
            snprintf(mi, sizeof mi, "%zu %zu %zu %zu %zu %d", m.arena, m.uordblks, m.fordblks, m.keepcost, m.hblkhd,
                     trimmed);
            return mi;
        }
        if (strcmp(name, "ABP_FORK_TIMES") == 0) {   // diagnostic, see ft_*
            // "<forks> <fork_ns> <mutex_hold_ns> <fork_syscall_ns> <collect_ns> <isolate_ns> <since_fork_ns>
            //  <since_born_ns> <cpu_ns> <runqueue_wait_ns> <minflt> <majflt> <registered mutexes> <reaped_cpu_ns>":
            //  cpu / wait from /proc/self/schedstat; reaped: CPU of the clones this process has reaped, exit included
            static char ft[320];
            unsigned long long cpu = 0, wait = 0;
            FILE *f = fopen("/proc/self/schedstat", "r");
            if (f) {
                if (fscanf(f, "%llu %llu", &cpu, &wait) != 2) cpu = wait = 0;
                fclose(f);
            }
            struct rusage ru;
            memset(&ru, 0, sizeof ru);
            getrusage(RUSAGE_SELF, &ru);
            uint64_t now = real_ns(CLOCK_MONOTONIC);
            snprintf(ft, sizeof ft, "%llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %ld %ld %d %llu",
                     (unsigned long long)ft_n, (unsigned long long)ft_total_ns, (unsigned long long)ft_hold_ns,
                     (unsigned long long)ft_sys_ns, (unsigned long long)ft_collect_ns,
                     (unsigned long long)(is_child ? ft_isolate_ns : 0),
                     (unsigned long long)(is_child ? now - ft_t0 : 0),
                     (unsigned long long)(is_child ? now - ft_born_ns : 0), cpu, wait, ru.ru_minflt, ru.ru_majflt,
                     n_game_mutexes, (unsigned long long)ft_reaped_ns);
            return ft;
        }
        if (strcmp(name, "ABP_PROF_FLUSH") == 0) {   // diagnostic: write the profile and a stats line now
            write_stats(1);
            return getenv_ok;
        }
        if (strncmp(name, "ABP_FAST:", 9) == 0) return fast_apply((unsigned)strtoul(name + 9, NULL, 0));
        if (strcmp(name, "ABP_FAST_STATUS") == 0) return fast_status();
        if (strcmp(name, "ABP_PU_STATUS") == 0) {
            static char pu[160];
            snprintf(pu, sizeof pu, "patched=%d calls=%llu skipped=%llu arms=%llu pending=%ld untaken=%ld", pu_patched,
                     (unsigned long long)pu_calls, (unsigned long long)pu_total_skipped, (unsigned long long)pu_arms,
                     (long)pu_skip, pu_skipped);
            return pu;
        }
        if (strncmp(name, "ABP_STUBS:", 10) == 0) {   // apply a stub list now (exactness probes: one clone of two)
            static char applied[16];
            snprintf(applied, sizeof applied, "%d", apply_stub_file(name + 10));
            return applied;
        }
        if (strcmp(name, "ABP_STEP_PROF") == 0) {
            static char sp[200];
            snprintf(sp, sizeof sp, "n=%llu build_ns=%llu send_ns=%llu recv_ns=%llu between_ns=%llu calls=%llu",
                     (unsigned long long)sp_n, (unsigned long long)sp_build, (unsigned long long)sp_send,
                     (unsigned long long)sp_recv, (unsigned long long)sp_between, (unsigned long long)step_calls);
            return sp;
        }
        if (strcmp(name, "ABP_VIS_STATUS") == 0) {   // (G) the native visible block: "ready=.. calls=.. fallbacks=.. <refusal>"
            static char vs[240];
            snprintf(vs, sizeof vs, "ready=%d calls=%llu fallbacks=%llu %s", vis_ready, (unsigned long long)vis_calls,
                     (unsigned long long)vis_fallbacks, vis_refusal);
            return vs;
        }
        if (strcmp(name, "ABP_OBS_STATUS") == 0) {
            static char why[400];
            snprintf(why, sizeof why, "ready=%d calls=%llu fallbacks=%llu terrain_calls=%llu step_calls=%llu "
                     "step_lines=%llu step_other=%llu step_bad=%llu step_io_errors=%llu %s", obs_ready,
                     (unsigned long long)obs_calls, (unsigned long long)obs_fallbacks,
                     (unsigned long long)obs_terrain_calls, (unsigned long long)step_calls,
                     (unsigned long long)step_lines, (unsigned long long)step_other, (unsigned long long)step_bad,
                     (unsigned long long)step_io_errors, obs_refusal);
            return why;
        }
        if (strncmp(name, "ABP_INPUT:", 10) == 0) {
            char *end = NULL;
            input_held = (uint32_t)strtoul(name + 10, &end, 10);
            input_triggered = end && *end == ':' ? (uint32_t)strtoul(end + 1, NULL, 10) : 0;
            if (input_triggered) input_once_used = 0;   // (a new press: see input_once_mask)
            return getenv_ok;
        }
        if (strncmp(name, "ABP_INPUT_ONCE:", 15) == 0) {
            input_once_mask = (uint32_t)strtoul(name + 15, NULL, 10);
            return getenv_ok;
        }
        if (strncmp(name, "ABP_INPUT_ON:", 13) == 0) {
            if (input_patched != 3) return NULL;
            input_mask = (uint32_t)strtoul(name + 13, NULL, 10);
            input_held = input_triggered = 0;
            native_input = 1;
            return getenv_ok;
        }
        if (strcmp(name, "ABP_INPUT_OFF") == 0) {
            native_input = 0;
            return getenv_ok;
        }
        if (strcmp(name, "ABP_EXIT") == 0) {
            if (is_child) {
                if (cs) cs_exit();
                _exit(0);
            }
            return NULL;
        }
        if (strncmp(name, "ABP_FORK_PURPOSE:", 17) == 0) return cs_set_purpose(name + 17);   // (ABP_CLONE_STATS)
        if (strncmp(name, "ABP_VIS_CHECK:", 14) == 0) {   // (G, check mode 2: one comparison, ":1" a difference; counted in
            //                                            the ABP_CLONE_STATS file, every process of the instance)
            if (cs) {
                __atomic_fetch_add(&csm()->vis_checks, 1, __ATOMIC_RELAXED);
                if (name[14] == '1') __atomic_fetch_add(&csm()->vis_mismatches, 1, __ATOMIC_RELAXED);
            }
            return getenv_ok;
        }
        if (strcmp(name, "ABP_CLONE_SELF") == 0) {   // "<frames since the fork (a clone) or the start> <cpu_ns> <minflt>"
            static char cself[96];
            uint32_t fr = read_u32(G_GAME, GAME_FRAMECOUNT) - (is_child && cs_own >= 0 ? cs_frame0 : 0);
            snprintf(cself, sizeof cself, "%u %llu %llu", fr, (unsigned long long)real_ns(CLOCK_PROCESS_CPUTIME_ID),
                     (unsigned long long)cs_minflt());
            return cself;
        }
        if (strncmp(name, "ABP_ALARM:", 10) == 0) {
            if (!is_child) return NULL;
            long left = atol(name + 10);
            alarm(left > 0 ? (unsigned)left : 0);
            return getenv_ok;
        }
        if (strncmp(name, "ABP_MUTEX_PROBE:", 16) == 0) {
            // Diagnostic: <n> rounds of try-locking every registered game mutex (released at once). Answers "rounds
            // busy_rounds busy_total sound_registered": how often another thread holds a game mutex at a random
            // moment, and whether the sound manager's two locks (KAGE Mutex objects at 0xe025e8, 0xe025d0) are in
            // the table.
            static char mp[96];
            long rounds = atol(name + 16), busy_rounds = 0, busy_total = 0;
            if (!real_mutex_lock) resolve_mutex();
            pthread_mutex_t *s1 = *(pthread_mutex_t **)(0xe025e8UL + 0x10), *s2 = *(pthread_mutex_t **)(0xe025d0UL + 0x10);
            int found = 0;
            registry_acquire();
            for (int i = 0; i < n_game_mutexes; i++) found += game_mutexes[i] == s1 || game_mutexes[i] == s2;
            for (long r = 0; r < rounds; r++) {
                int busy = 0;
                for (int i = 0; i < n_game_mutexes; i++) {
                    if (real_mutex_trylock(game_mutexes[i]) == 0) real_mutex_unlock(game_mutexes[i]);
                    else busy++;
                }
                busy_rounds += busy > 0;
                busy_total += busy;
            }
            registry_release();
            snprintf(mp, sizeof mp, "%ld %ld %ld %d", rounds, busy_rounds, busy_total, found);
            return mp;
        }
        if (strcmp(name, "ABP_FORK_COUNTERS") == 0) {
            static char fc[640];
            reap_children();
            snprintf(fc, sizeof fc, "child=%d pid=%d forks=%llu failed=%llu live=%d isolated_fds=%llu fork_us=%llu "
                     "exit0=%llu signalled=%llu last_signal=%d other=%llu mutexes=%d inits=%llu destroys=%llu "
                     "dropped=%llu missed=%llu self=%llu passes=%llu clone_passed=%llu clone_writes=%llu "
                     "steam_stubs=%d native_input=%d input_answers=%llu input_passed=%llu", is_child, (int)getpid(),
                     (unsigned long long)forks, (unsigned long long)fork_failures, n_children,
                     (unsigned long long)isolated_fds, (unsigned long long)fork_last_us,
                     (unsigned long long)clones_exit0, (unsigned long long)clones_signalled, clone_last_signal,
                     (unsigned long long)clones_other, n_game_mutexes, (unsigned long long)mutex_inits,
                     (unsigned long long)mutex_destroys, (unsigned long long)mutex_dropped,
                     (unsigned long long)fork_mutex_missed, (unsigned long long)fork_mutex_self,
                     (unsigned long long)fork_mutex_passes, (unsigned long long)clone_lock_passed,
                     (unsigned long long)clone_writes, clone_stubbed, native_input,
                     (unsigned long long)input_answers, (unsigned long long)input_passed);
            return fc;
        }
    }
    if (game_init_genrand && strncmp(name, "ABP_RESEED:", 11) == 0 &&
        from_game(__builtin_return_address(0))) {
        game_init_genrand(strtoul(name + 11, NULL, 10));
        reseeds++;
        start_armed = 0;
        return getenv_ok;
    }
    if (strncmp(name, "ABP_STARTSEED:", 14) == 0 && from_game(__builtin_return_address(0))) {
        if (!start_patched || !game_init_genrand) {
            return NULL;
        }
        start_value = strtoul(name + 14, NULL, 10);
        start_armed = 1;
        return getenv_ok;
    }
    if (strncmp(name, "ABP_PLAYERTYPE:", 15) == 0 && from_game(__builtin_return_address(0))) {
        long t = strtol(name + 15, NULL, 10);
        if (!ptype_patched || t < 0 || t > 255) {
            return NULL;
        }
        ptype_armed = (int)t;
        return getenv_ok;
    }
    if (strcmp(name, "ABP_SOUND_RESET") == 0 && from_game(__builtin_return_address(0))) {

        uintptr_t mgr = *(volatile uintptr_t *)G_MANAGER;
        uintptr_t begin = mgr ? *(volatile uintptr_t *)(mgr + MANAGER_SOUNDS) : 0;
        uintptr_t end = mgr ? *(volatile uintptr_t *)(mgr + MANAGER_SOUNDS + 8) : 0;
        if (!begin || end < begin || (end - begin) % SOUND_SIZE != 0) {
            return NULL;
        }
        for (uintptr_t s = begin; s < end; s += SOUND_SIZE) {
            *(volatile int32_t *)(s + 4) = -1;
        }
        return getenv_ok;
    }
    if (strcmp(name, "ABP_MT") == 0 && from_game(__builtin_return_address(0))) {

        static char mt[48];
        const volatile uint64_t *state = (const volatile uint64_t *)MT_STATE;
        uint64_t h = 1469598103934665603ULL;
        for (int i = 0; i < 624; i++) {
            h = (h ^ (uint32_t)state[i]) * 1099511628211ULL;
        }
        snprintf(mt, sizeof mt, "%d %016llx", *(volatile int *)MT_INDEX, (unsigned long long)h);
        return mt;
    }
    if (strcmp(name, "ABP_TURBO_COUNTERS") == 0 && from_game(__builtin_return_address(0))) {
        static char counters[256];
        snprintf(counters, sizeof counters,
                 "reseeds=%llu start_patched=%d start_draws=%llu start_overrides=%llu al_stopped=%llu "
                 "ptype_patched=%d ptype_overrides=%llu",
                 (unsigned long long)reseeds, start_patched, (unsigned long long)start_draws,
                 (unsigned long long)start_overrides, (unsigned long long)al_stopped_answers, ptype_patched,
                 (unsigned long long)ptype_overrides);
        return counters;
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
