static volatile unsigned fast_flags;
static int cam_patched, png_patched;
static uint64_t cam_calls, cam_fallbacks, cam_checks, cam_mismatches;

#define CAM_SMOOTH_SAMPLES 0x51a870UL   // Camera::smooth_samples(RingBuffer<Vector2> const&, float) const-ish
#define VEC2_ZERO 0xe02e20UL            // KAGE::Math::Vector2::Zero
static const uintptr_t CAM_SMOOTH_CALLS[] = {0x51aae2UL, 0x51b2dcUL, 0x51b8b1UL, 0x51b8cdUL, 0x51b8e9UL, 0x51b90cUL,
                                             0x51bb6bUL};

typedef struct { float x, y; } cam_v2;
typedef cam_v2 (*cam_smooth_fn)(void *, const void *, float);

// The engine's smooth_samples (0x51a870, read from its disassembly), with the Vector2 / InverseLerp calls inlined; same
// single-precision operations in the same order (SSE scalar, no contraction):
//   n = count (+0xc); r = (int)((float)n * p) (cvttss2si); f = (float)r; acc = Vector2::Zero; sum = 0
//   for i < n: a = i <= r ? -1.0f : (float)n + 1.0f; w = ((float)i - a) / (f - a)   (KAGE::Math::InverseLerp(a, f, i))
//              sum = w + sum; v = data[(start (+0x10) + i) % capacity (+8)]; acc.x += v.x * w; acc.y += w * v.y
//   inv = 1.0f / sum; acc *= inv
// Cases handed to the engine's own code: n <= 0, (float)n * p out of int range or NaN, and a == f (InverseLerp then
// logs an assertion before dividing).
__attribute__((optimize("fp-contract=off", "no-fast-math")))
static int cam_smooth_c(const void *rb, float p, cam_v2 *out) {
    const char *r = (const char *)rb;
    int n = *(const int *)(r + 0xc);
    if (n <= 0) return 0;
    float x1 = (float)n * p;
    if (!(x1 > -2147483648.0f && x1 < 2147483648.0f)) return 0;
    int rr = (int)x1;
    float f = (float)rr;
    float hi = (float)n + 1.0f;
    if (f == -1.0f || f == hi) return 0;
    int start = *(const int *)(r + 0x10), cap = *(const int *)(r + 0x8);
    if (cap <= 0) return 0;
    const cam_v2 *data = *(const cam_v2 *const *)r;
    cam_v2 acc = *(const volatile cam_v2 *)VEC2_ZERO;
    float sum = 0.0f;
    // (start + i) % capacity without a division per sample when 0 <= start < capacity and n <= capacity (then the sum is
    // below 2 x capacity and one subtraction is the remainder)
    int wrap = start >= 0 && start < cap && n <= cap;
    for (int i = 0; i < n; i++) {
        float a = rr >= i ? -1.0f : hi;
        float w = ((float)i - a) / (f - a);
        sum = w + sum;
        int idx = start + i;
        if (wrap) {
            if (idx >= cap) idx -= cap;
        } else {
            idx %= cap;
        }
        cam_v2 v = data[idx];
        acc.x = acc.x + v.x * w;
        acc.y = acc.y + w * v.y;
    }
    float inv = 1.0f / sum;
    acc.x = acc.x * inv;
    acc.y = acc.y * inv;
    *out = acc;
    return 1;
}

static cam_v2 cam_smooth_gate(void *cam, const void *rb, float p) {
    unsigned fl = fast_flags;
    if (!(fl & 1)) return ((cam_smooth_fn)CAM_SMOOTH_SAMPLES)(cam, rb, p);
    cam_calls++;
    cam_v2 mine;
    if (!cam_smooth_c(rb, p, &mine)) {
        cam_fallbacks++;
        return ((cam_smooth_fn)CAM_SMOOTH_SAMPLES)(cam, rb, p);
    }
    if (fl & 4) {
        cam_v2 ref = ((cam_smooth_fn)CAM_SMOOTH_SAMPLES)(cam, rb, p);
        cam_checks++;
        if (memcmp(&ref, &mine, sizeof ref) != 0) cam_mismatches++;
        return ref;
    }
    return mine;
}

// Camera::smooth_focus_samples(RingBuffer<Vector2> const&, float, Vector2 focus) (0x51a9c0, its one call 0x51b9cc in
// update_ultrasmooth): copies the ring's storage into a new[] array (capacity entries), replaces every one of the
// `count` samples (in ring order) equal to -Vector2::One (ucomiss equality of both components) by focus, runs
// smooth_samples on that copy (same capacity, count and start) and delete[]s it. Here the copy is on the stack (up to
// CAM_FOCUS_MAX entries, else the engine's code) and smooth_samples is the C version above (or the engine's when it
// hands a case over), so the samples, their order and the arithmetic are the same.
#define CAM_FOCUS_SAMPLES 0x51a9c0UL
#define CALL_CAM_FOCUS 0x51b9ccUL
#define VEC2_ONE 0xe02e18UL
#define CAM_FOCUS_MAX 1024
typedef cam_v2 (*cam_focus_fn)(void *, const void *, float, cam_v2);
static uint64_t camf_calls, camf_checks, camf_mismatches;
static int camf_patched;

static cam_v2 cam_focus_gate(void *cam, const void *rb, float p, cam_v2 focus) {
    unsigned fl = fast_flags;
    const char *r = (const char *)rb;
    int cap = *(const int *)(r + 0x8), n = *(const int *)(r + 0xc), start = *(const int *)(r + 0x10);
    if (!(fl & 1) || cap <= 0 || cap > CAM_FOCUS_MAX) return ((cam_focus_fn)CAM_FOCUS_SAMPLES)(cam, rb, p, focus);
    camf_calls++;
    cam_v2 tmp[CAM_FOCUS_MAX];
    memcpy(tmp, *(const cam_v2 *const *)r, (size_t)cap * sizeof(cam_v2));
    cam_v2 one = *(const volatile cam_v2 *)VEC2_ONE, neg;
    uint32_t bits;
    memcpy(&bits, &one.x, 4); bits ^= 0x80000000u; memcpy(&neg.x, &bits, 4);   // Vector2::operator-(): sign bits
    memcpy(&bits, &one.y, 4); bits ^= 0x80000000u; memcpy(&neg.y, &bits, 4);
    for (int i = 0; i < n; i++) {
        int idx = (start + i) % cap;
        if (tmp[idx].x == neg.x && tmp[idx].y == neg.y) tmp[idx] = focus;
    }
    struct { cam_v2 *data; int cap, count, start; } ring = {tmp, cap, n, start};
    cam_v2 mine;
    if (!cam_smooth_c(&ring, p, &mine)) mine = ((cam_smooth_fn)CAM_SMOOTH_SAMPLES)(cam, &ring, p);
    if (fl & 4) {
        cam_v2 ref = ((cam_focus_fn)CAM_FOCUS_SAMPLES)(cam, rb, p, focus);
        camf_checks++;
        if (memcmp(&ref, &mine, sizeof ref) != 0) camf_mismatches++;
        return ref;
    }
    return mine;
}

// Decoded-PNG cache. KAGE::Graphics::ImagePng::Load(char const*) (vtable slot +0xc8, called by ImageManager::LoadImage and
// ImagePng::Reload) opens the file (FileManager::OpenRead), decodes it in load_png_data (libpng; texel buffer from
// Memory::ManagerBase::AllocateTexelBuffer, alpha premultiplied, handed to ImagePlatformBase::SetTexelData, which makes
// the GL texture and frees the buffer; the image's fields +0x18 format, +0xc0/+0xc2 width/height, +0xc4/+0xc6 padded
// size, +0xc8 channels are set) and then calls ImageBase::Load(char const*) (stores the path). The engine frees images
// nobody references (ANM2::load_graphics -> AnmCache::FreeImageIfUnreferenced, Room::Init) and decodes them again at the
// next spawn of an effect using them: 4-5% of a lean clone's main thread. Cached (miss: the texel bytes handed to
// SetTexelData and those fields after a successful load, non-paletted images only), a load does the same calls without
// the file and the decode: fields restored, AllocateTexelBuffer, the cached texels copied in, SetTexelData,
// ImageBase::Load. The cache is a MAP_SHARED anonymous region made at start-up, so the root and all its fork clones
// share it (entries are written once and published with a state word; a clone killed mid-write leaves a dead slot).
#define IMAGEPNG_VT_LOAD_SLOT (0x9a74c0UL + 0x10 + 0xc8)
#define IMAGEPNG_LOAD 0x875f90UL          // KAGE::Graphics::ImagePng::Load(char const*)
#define IMAGEBASE_LOAD_PATH 0x86fcc0UL    // KAGE::Graphics::ImageBase::Load(char const*)
#define SET_TEXEL_DATA 0x881fe0UL         // KAGE::Graphics::ImagePlatformBase::SetTexelData(void**)
#define ALLOC_TEXEL_BUFFER 0x87a580UL     // KAGE::Memory::ManagerBase::AllocateTexelBuffer(unsigned)
#define MEMORY_MANAGER 0xe02a00UL         // KAGE::Memory::g_Manager (an object)
#define CALL_PNG_ALLOC 0x87595fUL         // load_png_data's AllocateTexelBuffer call
#define CALL_PNG_SET_TEXEL 0x875a77UL     // load_png_data's SetTexelData call
#define PC_SLOTS 8192
#define PC_PATH 232
typedef struct {
    volatile uint32_t state;   // 0 free, 1 being written, 2 ready, 3 dead
    uint32_t size;
    uint64_t hash;
    uint64_t off;
    unsigned char f18[4], fc0[12];
    char path[PC_PATH];
} pc_slot;
typedef struct {
    volatile uint64_t used;
    uint64_t cap;
    pc_slot slots[PC_SLOTS];
} pc_shared;
static pc_shared *pc;
static unsigned char *pc_arena;
static uint64_t png_loads, png_hits, png_misses, png_stored, png_uncached, png_checks, png_check_mismatches;
// capture of one original load (main thread only)
static void *png_cap_this;
static void *png_cap_buf;
static uint32_t png_cap_size;
static unsigned char *png_cap_copy;
static uint32_t png_cap_copy_cap, png_cap_len;
static int png_cap_done;


static int pc_file_mapped;

static void pc_init(void) {
    const char *mb = getenv("ABP_PNG_CACHE_MB"), *fm = getenv("ABP_FAST"), *file = getenv("ABP_PNG_CACHE_FILE");
    long cap_mb = mb ? atol(mb) : ((fm && (strtoul(fm, NULL, 0) & 2)) ? 512 : 0);
    if (cap_mb <= 0) return;
    size_t total = sizeof(pc_shared) + (size_t)cap_mb * 1048576;
    void *m = MAP_FAILED;
    if (file && *file) {
        int fd = open(file, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        struct stat st;
        if (fd >= 0 && fstat(fd, &st) == 0) {
            if ((size_t)st.st_size < total && ftruncate(fd, (off_t)total) != 0) total = (size_t)st.st_size;
            if (total > sizeof(pc_shared)) {
                m = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE, fd, 0);
            }
        }
        if (fd >= 0) close(fd);
        if (m != MAP_FAILED) {
            pc = (pc_shared *)m;
            uint64_t zero = 0, cap = (uint64_t)(total - sizeof(pc_shared));
            __atomic_compare_exchange_n(&pc->cap, &zero, cap, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
            if (pc->cap > cap) {   // a file sized by a process with a larger capacity: only this much is mapped here
                munmap(m, total);
                m = MAP_FAILED;
                pc = NULL;
            } else {
                pc_file_mapped = 1;
            }
        }
    }
    if (m == MAP_FAILED) {
        m = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) return;
        pc = (pc_shared *)m;
        pc->cap = (uint64_t)cap_mb * 1048576;
    }
    pc_arena = (unsigned char *)m + sizeof(pc_shared);
}

static uint64_t pc_hash(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    for (; *s; s++) h = (h ^ (unsigned char)*s) * 1099511628211ULL;
    return h;
}

static pc_slot *pc_find(const char *path, uint64_t h) {
    for (uint32_t k = 0; k < PC_SLOTS; k++) {
        pc_slot *s = &pc->slots[(h + k) % PC_SLOTS];
        uint32_t st = __atomic_load_n(&s->state, __ATOMIC_ACQUIRE);
        if (st == 0) return NULL;
        if (st == 2 && s->hash == h && strcmp(s->path, path) == 0) return s;
    }
    return NULL;
}

static void pc_store(const char *path, uint64_t h, const unsigned char *img, const unsigned char *data, uint32_t size) {
    for (uint32_t k = 0; k < PC_SLOTS; k++) {
        pc_slot *s = &pc->slots[(h + k) % PC_SLOTS];
        uint32_t st = __atomic_load_n(&s->state, __ATOMIC_ACQUIRE);
        if (st != 0) {
            if (st == 2 && s->hash == h && strcmp(s->path, path) == 0) return;   // another process stored it
            continue;
        }
        uint32_t zero = 0;
        if (!__atomic_compare_exchange_n(&s->state, &zero, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) continue;
        uint64_t need = ((uint64_t)size + 63) & ~63ULL;
        uint64_t off = __atomic_fetch_add(&pc->used, need, __ATOMIC_ACQ_REL);
        if (off + need > pc->cap) {
            __atomic_store_n(&s->state, 3, __ATOMIC_RELEASE);
            return;
        }
        memcpy(pc_arena + off, data, size);
        s->size = size;
        s->hash = h;
        s->off = off;
        memcpy(s->f18, img + 0x18, 4);
        memcpy(s->fc0, img + 0xc0, 12);
        snprintf(s->path, sizeof s->path, "%s", path);
        __atomic_store_n(&s->state, 2, __ATOMIC_RELEASE);
        png_stored++;
        return;
    }
}

static void *png_alloc_gate(void *mgr, unsigned size) {
    void *buf = ((void *(*)(void *, unsigned))ALLOC_TEXEL_BUFFER)(mgr, size);
    if (png_cap_this && is_main_thread) {
        png_cap_buf = buf;
        png_cap_size = size;
    }
    return buf;
}

static char png_set_texel_gate(void *img, void **data) {
    if (png_cap_this == img && data && *data == png_cap_buf && png_cap_buf) {
        if (png_cap_copy_cap < png_cap_size) {
            unsigned char *b = realloc(png_cap_copy, png_cap_size);
            if (b) {
                png_cap_copy = b;
                png_cap_copy_cap = png_cap_size;
            }
        }
        if (png_cap_copy_cap >= png_cap_size) {
            memcpy(png_cap_copy, *data, png_cap_size);   // the texels as the GL texture gets them
            png_cap_len = png_cap_size;
            png_cap_done = 1;
        }
    }
    return ((char (*)(void *, void **))SET_TEXEL_DATA)(img, data);
}

typedef uint32_t (*png_load_fn)(void *, const char *);

// The original load with the texels captured; *captured: 1 when this load's texels and fields can be cached.
static uint32_t png_load_original(void *img, const char *path, int *captured) {
    png_cap_this = img;
    png_cap_buf = NULL;
    png_cap_done = 0;
    png_cap_len = 0;
    uint32_t r = ((png_load_fn)IMAGEPNG_LOAD)(img, path);
    png_cap_this = NULL;
    // non-paletted (format 1 RGB / 2 RGBA), a successful load (ImageBase::Load's bool), one capture
    *captured = (r & 0xff) && png_cap_done && (*(uint32_t *)((char *)img + 0x18) == 1 ||
                                               *(uint32_t *)((char *)img + 0x18) == 2);
    return r;
}

static uint32_t png_load_gate(void *img, const char *path) {
    unsigned fl = fast_flags;
    if (!(fl & 2) || !pc || !is_main_thread || !path || strlen(path) >= PC_PATH) {
        if (fl & 2) png_uncached++;
        return ((png_load_fn)IMAGEPNG_LOAD)(img, path);
    }
    png_loads++;
    uint64_t h = pc_hash(path);
    pc_slot *s = pc_find(path, h);
    if (s && !(fl & 8)) {
        png_hits++;
        memcpy((char *)img + 0x18, s->f18, 4);
        memcpy((char *)img + 0xc0, s->fc0, 12);
        void *buf = ((void *(*)(void *, unsigned))ALLOC_TEXEL_BUFFER)((void *)MEMORY_MANAGER, s->size);
        if (!buf) return ((png_load_fn)IMAGEPNG_LOAD)(img, path);
        memcpy(buf, pc_arena + s->off, s->size);
        if (!((char (*)(void *, void **))SET_TEXEL_DATA)(img, &buf)) return 0;
        return ((uint32_t (*)(void *, const char *))IMAGEBASE_LOAD_PATH)(img, path);
    }
    int captured = 0;
    uint32_t r = png_load_original(img, path, &captured);
    if (s) {   // check mode: a cached entry against the fresh decode
        png_checks++;
        if (!captured || s->size != png_cap_len || memcmp(pc_arena + s->off, png_cap_copy, png_cap_len) != 0 ||
            memcmp(s->f18, (char *)img + 0x18, 4) != 0 || memcmp(s->fc0, (char *)img + 0xc0, 12) != 0) {
            png_check_mismatches++;
        }
        return r;
    }
    png_misses++;
    if (captured) pc_store(path, h, (const unsigned char *)img, png_cap_copy, png_cap_len);
    else png_uncached++;
    return r;
}

// access() memo (ABP_FAST bit 4 (16); bit 5 (32) check mode). KAGE::Filesys::File::Exists(path) is access(path, F_OK)
// on the cleaned path; FileManager::GetExpandedPath calls it (get_loose_file) for every resource it resolves (loose files
// before the archive), so each ANM2 load and image lookup of an effect spawn is a failing syscall. Only F_OK checks of
// relative paths (the game's resources, below its working directory, which nothing writes while it runs) made by the
// game's code are memoised, with their result and errno; absolute paths (the save directory) always go to the kernel.
#define AM_SLOTS 8192
static struct { uint64_t hash; char *path; int result, err; } am_table[AM_SLOTS];
static int am_count;
static uint64_t am_calls, am_hits, am_checks, am_mismatches;
static int (*real_access)(const char *, int);

int access(const char *path, int mode) {
    if (!real_access) real_access = (int (*)(const char *, int))dlsym(RTLD_NEXT, "access");
    unsigned fl = fast_flags;
    if (!(fl & 16)|| mode != 0 || path[0] == '/' || !is_main_thread || ticks == 0 ||
        !from_game(__builtin_return_address(0))) {
        return real_access(path, mode);
    }
    am_calls++;
    uint64_t h = 1469598103934665603ULL;
    for (const char *s = path; *s; s++) h = (h ^ (unsigned char)*s) * 1099511628211ULL;
    for (uint32_t k = 0; k < AM_SLOTS; k++) {
        uint32_t i = (uint32_t)((h + k) % AM_SLOTS);
        if (!am_table[i].path) {
            int r = real_access(path, mode), e = errno;
            if (am_count < AM_SLOTS / 2) {
                char *copy = strdup(path);
                if (copy) {
                    am_table[i].hash = h;
                    am_table[i].result = r;
                    am_table[i].err = e;
                    am_table[i].path = copy;
                    am_count++;
                }
            }
            errno = e;
            return r;
        }
        if (am_table[i].hash == h && strcmp(am_table[i].path, path) == 0) {
            am_hits++;
            if (fl & 32) {
                int r = real_access(path, mode), e = errno;
                am_checks++;
                if (r != am_table[i].result || (r != 0 && e != am_table[i].err)) am_mismatches++;
                errno = e;
                return r;
            }
            if (am_table[i].result != 0) errno = am_table[i].err;
            return am_table[i].result;
        }
    }
    return real_access(path, mode);
}

static int patch_vtable_slot(uintptr_t slot, uintptr_t expected, void *target) {
    if (*(volatile uintptr_t *)slot != expected) {
        fprintf(stderr, "ABP_TURBO unexpected vtable entry at 0x%lx\n", slot);
        return 0;
    }
    uintptr_t page = slot & ~0xFFFUL;
    if (mprotect((void *)page, 0x2000, PROT_READ | PROT_WRITE) != 0) return 0;
    *(volatile uintptr_t *)slot = (uintptr_t)target;
    mprotect((void *)page, 0x2000, PROT_READ);
    return 1;
}

static int check_export(uintptr_t va, const char *name) {
    Dl_info info;
    return dladdr((void *)va, &info) && (uintptr_t)info.dli_saddr == va && info.dli_sname &&
           strcmp(info.dli_sname, name) == 0;
}

// Installs the patches the mask needs (once) and sets the flags. Returns "cam=<sites> png=<0/1> flags=<mask>".
static char *fast_apply(unsigned mask) {
    static char answer[96];
    if ((mask & 1) && !cam_patched &&
        check_export(CAM_SMOOTH_SAMPLES, "_ZN6Camera14smooth_samplesERK10RingBufferIN4KAGE4Math7Vector2EEf")) {
        int n = 0;
        for (size_t i = 0; i < sizeof CAM_SMOOTH_CALLS / sizeof CAM_SMOOTH_CALLS[0]; i++) {
            n += redirect_call(CAM_SMOOTH_CALLS[i], CAM_SMOOTH_SAMPLES, (void *)&cam_smooth_gate, "camera smooth");
        }
        cam_patched = n;
        if (check_export(CAM_FOCUS_SAMPLES,
                         "_ZN6Camera20smooth_focus_samplesERK10RingBufferIN4KAGE4Math7Vector2EEfS3_")) {
            camf_patched = redirect_call(CALL_CAM_FOCUS, CAM_FOCUS_SAMPLES, (void *)&cam_focus_gate, "camera focus");
        }
    }
    if ((mask & 2) && !png_patched && pc && check_export(IMAGEPNG_LOAD, "_ZN4KAGE8Graphics8ImagePng4LoadEPKc") &&
        check_export(IMAGEBASE_LOAD_PATH, "_ZN4KAGE8Graphics9ImageBase4LoadEPKc") &&
        check_export(SET_TEXEL_DATA, "_ZN4KAGE8Graphics17ImagePlatformBase12SetTexelDataEPPv") &&
        check_export(ALLOC_TEXEL_BUFFER, "_ZN4KAGE6Memory11ManagerBase19AllocateTexelBufferEj")) {
        int a = redirect_call(CALL_PNG_ALLOC, ALLOC_TEXEL_BUFFER, (void *)&png_alloc_gate, "png alloc capture");
        int b = a && redirect_call(CALL_PNG_SET_TEXEL, SET_TEXEL_DATA, (void *)&png_set_texel_gate, "png texel capture");
        png_patched = b && patch_vtable_slot(IMAGEPNG_VT_LOAD_SLOT, IMAGEPNG_LOAD, (void *)&png_load_gate);
    }
    unsigned ok = mask;
    if (cam_patched != (int)(sizeof CAM_SMOOTH_CALLS / sizeof CAM_SMOOTH_CALLS[0])) ok &= ~5u;
    if (!png_patched) ok &= ~10u;
    fast_flags = ok;
    snprintf(answer, sizeof answer, "cam=%d png=%d flags=%u", cam_patched, png_patched, ok);
    return answer;
}

static char *fast_status(void) {
    static char st[800];
    snprintf(st, sizeof st, "flags=%u cam_patched=%d cam_calls=%llu cam_fallbacks=%llu cam_checks=%llu "
             "cam_mismatches=%llu camf_patched=%d camf_calls=%llu camf_checks=%llu camf_mismatches=%llu "
             "png_patched=%d png_loads=%llu png_hits=%llu png_misses=%llu png_stored=%llu "
             "png_uncached=%llu png_checks=%llu png_check_mismatches=%llu pc_used=%llu am_calls=%llu am_hits=%llu "
             "am_checks=%llu am_mismatches=%llu am_entries=%d pc_file=%d pc_cap=%llu",
             fast_flags, cam_patched, (unsigned long long)cam_calls, (unsigned long long)cam_fallbacks,
             (unsigned long long)cam_checks, (unsigned long long)cam_mismatches, camf_patched,
             (unsigned long long)camf_calls, (unsigned long long)camf_checks, (unsigned long long)camf_mismatches,
             png_patched,
             (unsigned long long)png_loads, (unsigned long long)png_hits, (unsigned long long)png_misses,
             (unsigned long long)png_stored, (unsigned long long)png_uncached, (unsigned long long)png_checks,
             (unsigned long long)png_check_mismatches, pc ? (unsigned long long)pc->used : 0ULL,
             (unsigned long long)am_calls, (unsigned long long)am_hits, (unsigned long long)am_checks,
             (unsigned long long)am_mismatches, am_count, pc_file_mapped, pc ? (unsigned long long)pc->cap : 0ULL);
    return st;
}

// ABP_STUB_LIST=file: lines "0xVA name-part [ret0]". The function starting at VA returns at once
// (`ret`, or `xor eax,eax; ret` with ret0). A line is applied only if dladdr() finds an exported
// symbol starting exactly at VA whose (mangled) name contains name-part; otherwise it is refused.
// Only for functions that merely prepare pixels (e.g. vertex batching) and whose callers already
// handle a zero result.
static int stubs_applied;

// Applies one stub list file to this process now (start-up: ABP_STUB_LIST; at run time: getenv("ABP_STUBS:<file>") from
// game code, e.g. in a fork clone only, whose code pages are its own copy after the write). Returns the lines applied.
static int apply_stub_file(const char *path) {
    int before = stubs_applied;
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
    return stubs_applied - before;
}

static void install_stubs(void) {
    apply_stub_file(getenv("ABP_STUB_LIST"));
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
    {

        static const char mark[] = "ABP_TURBO start-up\n";
        if (write(2, mark, sizeof mark - 1) < 0) {}
    }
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
    if (game_init_genrand) {
        patch_start_seed_call();
    }

    ptype_patched = redirect_call(START_DEBUG_PM_INIT_CALL, PLAYER_MANAGER_INIT, (void *)&start_debug_player_init,
                                  "player-type override");
    patch_input_calls();
    const char *pg = getenv("ABP_PU_GATE");
    if (!pg || atoi(pg) != 0) {
        pu_patched = redirect_call(CALL_POST_UPDATE, LUA_POST_UPDATE, (void *)&pu_gate, "post-update gate");
    }
    const char *al = getenv("ABP_AL_STOPPED");
    al_stopped = al && atoi(al) != 0;
    const char *ng = getenv("ABP_NULLGL");
    nullgl_default = ng && atoi(ng) != 0;
    const char *xc = getenv("ABP_X11CACHE");
    x11_cache = xc && atoi(xc) != 0;
    install_gl_hooks();
    install_stubs();
    pc_init();
    const char *fm = getenv("ABP_FAST");
    if (fm && strtoul(fm, NULL, 0) != 0) fast_apply((unsigned)strtoul(fm, NULL, 0));
    prof_start();
    cs_init();
    stack_dump_install();
    {
        void *warm[2];
        backtrace(warm, 2);   // loads the unwinder now, so the clone watchdog's handler does not have to
    }
    fprintf(stderr, "ABP_TURBO turbo=%d render_every=%ld render_gate=%d nullgl=%d stubs=%d start_seed=%d al_stopped=%d "
            "input_calls=%d pu_gate=%d fast=%u\n", turbo, render_every, render_patched, nullgl_count, stubs_applied,
            start_patched, al_stopped, input_patched, pu_patched, fast_flags);
    return real(main_fn, argc, argv, init, fini, rtld_fini, stack_end);
}
