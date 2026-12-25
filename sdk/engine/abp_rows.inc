enum {
    RC_T, RC_LIMIT, RC_FLOOR, RC_STALL, RC_PROGRESS, RC_STAGE0, RC_HP0, RC_PREV_DMG, RC_PREV_HP, RC_HAVE_PREV, RC_ROOM,
    RC_WAS_CLEAR, RC_ORIGIN_X, RC_ORIGIN_Y, RC_N_EXITS, RC_EXITS, RC_TVERSION = RC_EXITS + 16, RC_TSEEN, RC_HURT,
    RC_EPISODE, RC_SEED, RC_GROUP, RC_FIRST, RC_RUN, RC_ITEMS, RC_STALL_MODE, RC_HAVE_RES, RC_PREV_RES,
    RC_VIS = RC_PREV_RES + 4, RC_REWIND_ON, RC_RW_HAVE, RC_RW_COUNT, RC_CK_NONE, RC_NOHIT_ON, RC_NH,
    RC_FIRST_MODE = RC_NH + 3, RC_EVER, RC_POST = RC_EVER + 3, RC_PREV_A_HAVE, RC_PREV_A, RC_PREV_C, RC_PREV_MAXC,
    RC_MAX_CHARGE, RC_OUT_V3, RC_OUT_DIRTY, RC_COUNT
};
// offs: byte offsets of the ROW fields in this order (< 0: not written)
enum { RO_PLAYER, RO_ENT, RO_ENT_ID, RO_DOORS, RO_PATCH, RO_GRID, RO_MAP, RO_N_ENT, RO_N_DOORS, RO_T, RO_HURT, RO_DAMAGE,
       RO_DONE, RO_BOMBS, RO_EVENTS, RO_EPISODE, RO_SEED, RO_GROUP, RO_FIRST, RO_ENT_ITEM, RO_PCHARGE, RO_PCHAR,
       RO_ENT_PRICE, RO_PHEARTS, RO_ROOM_TYPE, RO_REWIND, RO_VIS_SCHEMA, RO_VIS_BYTES, RO_VIS_FRAME, RO_STAGE, RO_INV,
       RO_PITEM, RO_PINV, RO_COUNT };
#define RE_PHEART_F 3          // version 7: tok_obs.PHEART_F
#define RE_N_ROOM_TYPE 32      // version 7: tok_obs.N_ROOM_TYPE
#define RE_PCHARGE_F 12
#define RE_PLAYER_F 39         // doubles of a lean player record (version 6; 38 in versions 4 and 5)
#define RE_N_CHAR 32           // tok_obs.N_CHAR: 'pchar' is clipped to 0 .. RE_N_CHAR - 1
#define RE_ITEM_UNKNOWN 1023   // a pedestal's collectible id under Curse of the Blind (the game shows "?")
#define RE_N_COLLECTIBLE 1024  // version 9: tok_obs.N_COLLECTIBLE
#define RE_INV_CAP 16          // version 9: tok_obs.INV_CAP
#define RE_PINV_F 12           // version 9: tok_obs.PINV_F
#define RE_FRAME_ROOM 131072   // version 9: ROW 'visible_frame' bytes
#define RE_CAP 64
#define RE_F0 33            // the entity columns before version 5
#define RE_FLAG_F 16
#define RE_LASER_F 7
#define RE_F (RE_F0 + RE_FLAG_F + RE_LASER_F)
// tok_obs.TEAR_FLAG_MASKS / PROJ_FLAG_MASKS (bits: AB+ resources/scripts/enums.lua TearFlags / ProjectileFlags)
#define B64(k) ((uint64_t)1 << (k))
static const uint64_t RE_TEAR_MASKS[RE_FLAG_F] = {
    B64(0), B64(1), B64(2), B64(3), B64(4), B64(5), B64(6) | B64(18), B64(7), B64(8), B64(9),
    B64(10) | B64(26) | B64(44), B64(12), B64(16), B64(19), B64(22), B64(24)};
static const uint64_t RE_PROJ_MASKS[RE_FLAG_F] = {
    B64(13), B64(4), B64(0), B64(24), B64(2) | B64(8), B64(3) | B64(10) | B64(14), B64(16) | B64(29), B64(27), B64(6),
    B64(7), B64(5) | B64(21) | B64(22) | B64(23), B64(1), B64(11) | B64(12), B64(18) | B64(19) | B64(20), B64(15),
    B64(31)};
#define RE_DOOR_CAP 8
#define RE_DOOR_F 7
#define RE_PATCH 9
#define RE_GC 7
#define RE_GH 16
#define RE_GW 28
#define RE_MAP (8 * 13 * 13)

static inline double py_min(double a, double b) { return b < a ? b : a; }   // Python's min(a, b)
static inline double py_max(double a, double b) { return b > a ? b : a; }   // Python's max(a, b)
static inline double rd_d(const unsigned char *p) { double v; memcpy(&v, p, 8); return v; }
static inline float rd_f(const unsigned char *p) { float v; memcpy(&v, p, 4); return v; }
static inline int32_t rd_i(const unsigned char *p) { int32_t v; memcpy(&v, p, 4); return v; }
static inline uint32_t rd_u(const unsigned char *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline void wr_f(unsigned char *p, float v) { memcpy(p, &v, 4); }
static inline long floor_mod(long a, long m) { long r = a % m; return r < 0 ? r + m : r; }

// visible_producer.check_frame_header_v3(f, exact=True) and write_frame_v3's budget: 1 when encode_row takes the frame
// as it is (0: encode_row raises -- the record is handed back to it). *p_out: the bodies.
static int re_v3_frame_ok(const unsigned char *f, long nbytes, long *p_out) {
    if (nbytes % 4 || nbytes > ABP_V3_FRAME_BYTES || nbytes > RE_FRAME_ROOM) return 0;
    long nf = nbytes / 4;
    if (nf < ABP_V3_HEADER) return 0;
    double h[ABP_V3_HEADER];
    for (int i = 0; i < ABP_V3_HEADER; i++) {
        double v = (double)rd_f(f + 4 * i);
        if (!isfinite(v) || v != trunc(v) || fabs(v) > 1e15) return 0;   // (a larger whole word: encode_row decides)
        h[i] = v;
    }
    long long magic = (long long)h[ABP_V3_H_MAGIC], size = (long long)h[ABP_V3_H_SIZE];
    long long p = (long long)h[ABP_V3_H_P], e = (long long)h[ABP_V3_H_E], n = (long long)h[ABP_V3_H_N];
    long long s = (long long)h[ABP_V3_H_S], word = (long long)h[6];
    if (magic != ABP_V3_MAGIC || word != ABP_V3_VERSION_WORD) return 0;
    if (!(1 <= p && p <= ABP_V3_CAP_BODY && 0 <= e && e <= ABP_V3_CAP_ENTITY && 0 <= n && n <= 1000000000LL &&
          0 <= s && s <= 1000000000LL)) return 0;
    long long want = ABP_V3_FIXED + p * ABP_V3_BODY + e * ABP_V3_EF + n * ABP_V3_NF + s * ABP_V3_SF;
    if (size != want || want * 4 > ABP_V3_FRAME_BYTES || nf != want) return 0;
    *p_out = (long)p;
    return 1;
}

static inline int re_int_ok(double v) { return isfinite(v) && fabs(v) < 1e15; }   // (version 10: int() is safe)

int abp_row_encode_version(void) { return (11 << 16) | (RC_COUNT << 8) | RO_COUNT; }

int abp_row_encode(const unsigned char *pl, long len, unsigned char *row, double *ctx, const unsigned char *grid,
                   const unsigned char *padded, const unsigned char *map, const long *offs, const long *refs,
                   const long *ext) {
    if (len < 96 || rd_i(pl) != (int32_t)LEAN_MAGIC) return -1;
    int flags = pl[12], n_players = pl[13], n_doors = pl[14], n_lasers = pl[15];
    if (flags & (8 | 16)) return -2;                 // a map or inventory block: the decoder must see it
    if (flags & 32) return -13;                      // a visible block (v2, or a raw v3 one): encode_row's
    if (n_players < 1) return -1;
    if (!(ctx[RC_HAVE_PREV] != 0)) return -4;          // the episode's first record
    const unsigned char *room = pl + 16;
    int room_type = rd_i(room), room_idx = rd_i(room + 16), stage = rd_i(room + 20);
    if ((double)room_idx != ctx[RC_ROOM]) return -4;   // another room
    int floor_ep = ctx[RC_FLOOR] != 0;
    if (floor_ep && isnan(ctx[RC_STAGE0])) return -6;
    int run_ep = floor_ep && ctx[RC_RUN] != 0;
    if (run_ep && (double)stage != ctx[RC_STAGE0]) return -8;   // a run's next floor: encode_row's EV_EXIT
    int items = (int)ctx[RC_ITEMS];
    long doors_at = 96 + 8L * RE_PLAYER_F * n_players, ents_at = doors_at + 16L * n_doors;
    if (len < ents_at + 2) return -1;
    unsigned n_ent;
    {
        uint16_t c;
        memcpy(&c, pl + ents_at, 2);
        n_ent = c;
    }
    if (n_ent > RE_CAP) return -3;
    const unsigned char *ents = pl + ents_at + 2;
    if (len < ents_at + 2 + (long)LEAN_ENTITY_BYTES * n_ent) return -1;
    // the door records, against the ones the grid was built with (encode_row's _terrain key)
    if (refs[3] != 16L * n_doors || memcmp(pl + doors_at, (const void *)refs[2], (size_t)refs[3]) != 0) return -5;
    // the blocks after the entities, to the payload's end (abplus_lean.LeanDecoder.decode's order)
    long at = ents_at + 2 + (long)LEAN_ENTITY_BYTES * n_ent;
    for (int i = 0; i < n_lasers; i++) {   // <qBddddddq + k samples of 2 doubles
        if (len < at + 65) return -1;
        int64_t k;
        memcpy(&k, pl + at + 57, 8);
        if (k < 0 || k > 100000) return -1;
        at += 65 + 16 * k;
    }
    if (len < at) return -1;
    int tseen = 0;
    double tversion = 0;
    if (flags & 2) {   // a terrain block: only the same as the last one (the bridge resends it every 30 logic frames)
        if (len < at + 12) return -1;
        long tn = (long)rd_u(pl + at + 4);
        if (len < at + 12 + tn) return -1;
        long tn2 = (long)rd_u(pl + at + 8 + tn);
        long traw = 8 + tn + tn2;   // the block without its version (LeanDecoder.terrain_raw)
        if (len < at + 4 + traw) return -1;
        if (!refs[0] || traw != refs[1] || memcmp(pl + at + 4, (const void *)refs[0], (size_t)refs[1]) != 0) return -2;
        tversion = (double)rd_u(pl + at);
        tseen = 1;
        at += 4 + traw;
    }
    const unsigned char *frame = NULL;
    long frame_bytes = 0;
    if (flags & 64) {   // the native visible-v3 frame: <I size> + its bytes
        if (len < at + 4) return -1;
        frame_bytes = (long)rd_u(pl + at);
        at += 4;
        if (len < at + frame_bytes) return -1;
        frame = pl + at;
        at += frame_bytes;
    }
    int have_rw = 0;
    int32_t rw = 0;
    if (flags & 128) {   // the Glowing Hour Glass restore count: <i>
        if (len < at + 4) return -1;
        rw = rd_i(pl + at);
        have_rw = 1;
        at += 4;
    }
    if (at != len) return -1;   // (trailing bytes: LeanDecoder.decode raises)
    // the visible frame (encode_row's write_visible)
    int vis = (int)ctx[RC_VIS], v3_mode = vis & 1, no_vis = vis & 2;
    if (frame && !v3_mode) return -13;
    long bodies = 0;
    int v3 = 0;
    if (!no_vis) {
        if (frame) {
            if (!re_v3_frame_ok(frame, frame_bytes, &bodies)) return -13;
            v3 = 1;
        } else if (v3_mode) {
            return -13;
        }
    }
    // the rewind count (encode_row: a restore is the Python path's; otherwise the count is only kept)
    int rewind_on = ctx[RC_REWIND_ON] != 0;
    if (rewind_on && have_rw && ctx[RC_RW_HAVE] != 0 && (double)rw > ctx[RC_RW_COUNT]) return -11;
    if (rewind_on && floor_ep && ctx[RC_CK_NONE] != 0) return -12;   // the episode's first checkpoint: encode_row's
    int post = (int)ctx[RC_POST];
    double pv[RE_PLAYER_F];   // player 0 (abplus_lean.PLAYER_FIELDS)
    memcpy(pv, pl + 96, sizeof pv);
    if (post == 2 && !(isfinite(pv[24]) && fabs(pv[24]) < 1e15)) return -14;
    if (!re_int_ok(pv[8]) || !re_int_ok(pv[9]) || !re_int_ok(pv[15]) || pv[15] <= -1.0 || !re_int_ok(pv[37]) ||
        !re_int_ok(pv[38]) ||
        !re_int_ok((pv[1] - ctx[RC_ORIGIN_X]) / 40.0) || !re_int_ok((pv[2] - ctx[RC_ORIGIN_Y]) / 40.0))
        return -15;
    int dirty = 0;
    double px = pv[1], py = pv[2];
    double tlx = rd_f(room + 32), tly = rd_f(room + 36), brx = rd_f(room + 40), bry = rd_f(room + 44);
    double w = py_max(brx - tlx, 1.0), h = py_max(bry - tly, 1.0);
    double damage_taken = rd_d(pl + 64), monsters_hp = rd_d(pl + 72), blocking_count = rd_d(pl + 88);
    int clear = flags & 1;
    double units = ((pv[6] + pv[8]) + pv[11]) + 2 * pv[10];
    long t = (long)ctx[RC_T];
    double limit = ctx[RC_LIMIT], stall = ctx[RC_STALL], progress_t = ctx[RC_PROGRESS];
    if (v3) {   // write_frame_v3
        int32_t nb = (int32_t)frame_bytes, schema = ABP_V3_VERSION;
        memcpy(row + offs[RO_VIS_BYTES], &nb, 4);
        memcpy(row + offs[RO_VIS_FRAME], frame, (size_t)frame_bytes);
        memcpy(row + offs[RO_VIS_SCHEMA], &schema, 4);
    } else {
        int32_t zero = 0;
        memcpy(row + offs[RO_VIS_SCHEMA], &zero, 4);
    }
    double pvec[31] = {
        (px - tlx) / w, (py - tly) / h, pv[3] / 10, pv[4] / 10, pv[6] / 12, pv[8] / 12,
        pv[7] / 12, units / 12, py_min(pv[15], 10) / 10, py_min(pv[16], 10) / 10, py_min(pv[14], 50) / 50,
        pv[17] / 10, pv[18] / 20, pv[19] / 2, pv[20] / 500, pv[21] / 2,
        pv[22] / 5, pv[23], pv[27], py_max(-1.0, py_min(1.0, pv[34] / 20)),
        py_min(pv[35], 120) / 60, pv[24] != 0 ? 1.0 : 0.0, pv[26], clear ? 1.0 : 0.0,
        py_min((double)t / limit, 1.0), pv[5] / 20, rd_i(room + 8) / 28.0, rd_i(room + 12) / 16.0,
        (rd_i(room + 24) < 10 ? rd_i(room + 24) : 10) / 10.0,
        py_min(blocking_count, 10) / 10,
        (floor_ep && stall > 0) ? py_min((double)(t - (long)progress_t) / stall, 1.0) : 0.0,
    };
    unsigned char *pr = row + offs[RO_PLAYER];
    for (int i = 0; i < 31; i++) wr_f(pr + 4 * i, (float)pvec[i]);
    {
        double b = py_min((double)(long)pv[15], 255);   // min(int(p['bombs']), 255)
        row[offs[RO_BOMBS]] = (unsigned char)(long)b;
    }
    if (offs[RO_PCHARGE] >= 0) {   // tok_obs.encode_row's pcharge
        unsigned char *pc = row + offs[RO_PCHARGE];
        long mask = (long)pv[37];
        wr_f(pc, (float)(py_min(pv[36], 120) / 60));
        wr_f(pc + 4, (float)(py_min(pv[36] / py_max(pv[18], 1.0), 3.0) / 3));
        for (int w = 1; w <= 10; w++) wr_f(pc + 4 * (w + 1), (float)((mask >> w) & 1));
    }
    if (offs[RO_PCHAR] >= 0) {   // version 6: tok_obs.encode_row's pchar
        long c = (long)pv[38];
        int16_t ch = (int16_t)(c < 0 ? 0 : c > RE_N_CHAR - 1 ? RE_N_CHAR - 1 : c);
        memcpy(row + offs[RO_PCHAR], &ch, 2);
    }
    if (offs[RO_PHEARTS] >= 0) {   // version 7: tok_obs.encode_row's phearts
        long soul = (long)pv[8];
        unsigned long mask = (unsigned long)((long)pv[9] & 0xffffffffL);
        long black = 0;
        for (int k = 0; k < 32; k++)
            if (((mask >> k) & 1) && 2L * k < soul) black += soul - 2L * k < 2 ? soul - 2L * k : 2;
        float ph[RE_PHEART_F] = {(float)((double)black / 12), (float)pv[11], (float)(pv[10] / 6)};
        memcpy(row + offs[RO_PHEARTS], ph, sizeof ph);
    }
    if (offs[RO_ROOM_TYPE] >= 0)   // version 7: tok_obs.encode_row's room_type
        row[offs[RO_ROOM_TYPE]] = (unsigned char)(room_type < 0 ? 0 : room_type > RE_N_ROOM_TYPE - 1 ? RE_N_ROOM_TYPE - 1
                                                                                                   : room_type);
    // entities
    unsigned char *out = row + offs[RO_ENT];
    unsigned char *ids = row + offs[RO_ENT_ID];
    unsigned char *eitem = offs[RO_ENT_ITEM] >= 0 ? row + offs[RO_ENT_ITEM] : NULL;
    unsigned char *eprice = offs[RO_ENT_PRICE] >= 0 ? row + offs[RO_ENT_PRICE] : NULL;
    for (unsigned i = 0; i < n_ent; i++) {
        const unsigned char *e = ents + (long)LEAN_ENTITY_BYTES * i;
        unsigned char *o = out + 4L * RE_F * i;
        double ex = rd_d(e + 20), ey = rd_d(e + 28);
        float dx = (float)(ex - px), dy = (float)(ey - py);
        float dist = hypotf(dx, dy);
        float v[RE_F];
        memset(v, 0, sizeof v);
        int kind = e[84] < 6 ? e[84] : 6, fl = e[85];
        float size = rd_f(e + 52), cdmg = rd_f(e + 72);
        int32_t aframe = rd_i(e + 76), age = rd_i(e + 80);
        v[0] = dx / 200.0f;
        v[1] = dy / 200.0f;
        v[2] = dist / 300.0f;
        v[3] = (float)(rd_d(e + 36) / 10);
        v[4] = (float)(rd_d(e + 44) / 10);
        v[5] = (float)((ex - tlx) / w);
        v[6] = (float)((ey - tly) / h);
        v[7] = size / 20.0f;
        v[8] = rd_f(e + 56);
        v[9] = rd_f(e + 60);
        v[10] = (float)(rd_i(e + 64) / 4.0);
        v[11] = (float)(rd_i(e + 68) / 8.0);
        v[12] = cdmg > 0 ? 1.0f : 0.0f;
        v[13] = (isnan(cdmg) || cdmg < 4.0f ? cdmg : 4.0f) / 2.0f;   // np.minimum keeps a NaN
        v[14] = (float)((aframe < 120 ? aframe : 120) / 30.0);
        v[15] = (float)((age < 360 ? age : 360) / 90.0);
        v[16 + kind] = 1.0f;
        v[23] = (float)(fl & 1);
        v[24] = (float)((fl >> 1) & 1);
        v[25] = (float)((fl >> 2) & 1);
        v[26] = (float)((fl >> 3) & 1);
        v[27] = rd_f(e + 92);
        v[28] = rd_f(e + 96) / 30.0f;
        v[29] = rd_f(e + 100) / 10.0f;
        v[30] = rd_f(e + 104);
        v[31] = (float)(e[86] / 8.0);
        v[32] = (float)e[87];
        {   // version 5: flag columns, laser columns
            uint64_t word;
            memcpy(&word, e + 108, 8);
            if (word) {
                const uint64_t *m = kind == 2 ? RE_PROJ_MASKS : RE_TEAR_MASKS;
                for (int j = 0; j < RE_FLAG_F; j++) v[RE_F0 + j] = (word & m[j]) ? 1.0f : 0.0f;
            }
            if (e[84] == 3) {
                float *l = v + RE_F0 + RE_FLAG_F;
                l[0] = rd_f(e + 116);
                l[1] = rd_f(e + 120);
                l[2] = rd_f(e + 124) / 300.0f;
                l[3] = (float)(rd_f(e + 128) - px) / 200.0f;
                l[4] = (float)(rd_f(e + 132) - py) / 200.0f;
                l[5] = (float)rd_i(e + 140);
                l[6] = rd_f(e + 136) / 100.0f;
            }
        }
        memcpy(o, v, sizeof v);
        int32_t type = rd_i(e + 8);
        int16_t idv[3] = {(int16_t)(type < 0 ? 0 : type > 1023 ? 1023 : type), (int16_t)floor_mod(rd_i(e + 12), 1024),
                          (int16_t)floor_mod(rd_i(e + 16), 256)};
        memcpy(ids + 6L * i, idv, sizeof idv);
        if (eitem) {   // tok_obs.encode_row's ent_item
            int16_t it[2] = {0, 0};
            if (type == 5) {
                int32_t variant = rd_i(e + 12), sub = rd_i(e + 16);
                if (variant == 100)
                    it[0] = (int16_t)(items == 2 ? RE_ITEM_UNKNOWN : sub < 0 ? 0 : sub > 1023 ? 1023 : sub);
                else if (variant == 350) {
                    int32_t tr = sub & 0x7fff;   // without Repentance's golden-trinket flag (32768)
                    it[1] = (int16_t)(tr > 255 ? 255 : tr);
                }
            }
            memcpy(eitem + 4L * i, it, sizeof it);
        }
        if (eprice) {   // version 7: tok_obs.encode_row's ent_price (the price clipped to int16)
            int32_t pr = rd_i(e + 144);
            int16_t p16 = (int16_t)(pr < -32768 ? -32768 : pr > 32767 ? 32767 : pr);
            memcpy(eprice + 2L * i, &p16, 2);
        }
    }
    // doors
    int k = n_doors < RE_DOOR_CAP ? n_doors : RE_DOOR_CAP;
    if (k) {
        unsigned char *d = row + offs[RO_DOORS];
        float pxf = (float)px, pyf = (float)py;
        for (int i = 0; i < k; i++) {
            const unsigned char *dr = pl + doors_at + 16L * i;
            float v[RE_DOOR_F] = {(rd_f(dr + 4) - pxf) / 200.0f, (rd_f(dr + 8) - pyf) / 200.0f, (float)dr[1], (float)dr[2],
                                  (float)(rd_i(dr + 12) / 30.0), (float)(dr[3] & 1), (float)((dr[3] >> 1) & 1)};
            memcpy(d + 4L * RE_DOOR_F * i, v, sizeof v);
        }
    }
    {
        int32_t kk = k;
        memcpy(row + offs[RO_N_DOORS], &kk, 4);
    }
    // the floor's exits as entity tokens
    int n = (int)n_ent;
    int n_exits = (int)ctx[RC_N_EXITS];
    for (int i = 0; i < n_exits && i < 8; i++) {
        if (n >= RE_CAP) break;
        double ex = ctx[RC_EXITS + 2 * i], ey = ctx[RC_EXITS + 2 * i + 1];
        unsigned char *o = out + 4L * RE_F * n;
        float v[RE_F];
        memset(v, 0, sizeof v);
        v[0] = (float)((ex - px) / 200);
        v[1] = (float)((ey - py) / 200);
        v[2] = (float)(hypot(ex - px, ey - py) / 300);
        v[5] = (float)((ex - tlx) / w);
        v[6] = (float)((ey - tly) / h);
        v[7] = 1.0f;
        v[16] = 1.0f;
        memcpy(o, v, sizeof v);
        int16_t idv[3] = {1023, 0, 0};
        memcpy(ids + 6L * n, idv, sizeof idv);
        if (eitem) memset(eitem + 4L * n, 0, 4);
        if (eprice) memset(eprice + 2L * n, 0, 2);
        n++;
    }
    {
        int32_t nn = n;
        memcpy(row + offs[RO_N_ENT], &nn, 4);
    }
    memcpy(row + offs[RO_GRID], grid, RE_GC * RE_GH * RE_GW);
    if (floor_ep) memcpy(row + offs[RO_MAP], map, RE_MAP);
    else memset(row + offs[RO_MAP], 0, RE_MAP);
    {
        long col = (long)nearbyint((px - ctx[RC_ORIGIN_X]) / 40.0), r = (long)nearbyint((py - ctx[RC_ORIGIN_Y]) / 40.0);
        col = col < 0 ? 0 : col > RE_GW - 1 ? RE_GW - 1 : col;
        r = r < 0 ? 0 : r > RE_GH - 1 ? RE_GH - 1 : r;
        unsigned char *patch = row + offs[RO_PATCH];
        const int ph = RE_GH + RE_PATCH - 1, pw = RE_GW + RE_PATCH - 1;
        for (int c = 0; c < RE_GC; c++)
            for (int y = 0; y < RE_PATCH; y++)
                memcpy(patch + (c * RE_PATCH + y) * RE_PATCH, padded + ((long)c * ph + r + y) * pw + col, RE_PATCH);
    }
    // the rewind count kept (no restore here: those were handed back)
    if (rewind_on && have_rw) {
        if (!(ctx[RC_RW_HAVE] != 0) || ctx[RC_RW_COUNT] != (double)rw) dirty |= 1;
        ctx[RC_RW_HAVE] = 1;
        ctx[RC_RW_COUNT] = (double)rw;
    }
    // rewards and the episode's end (the same room as the record before)
    int events = 0;
    float hurt = (float)(damage_taken - ctx[RC_PREV_DMG]);
    float dmg = (float)py_min(py_max(0.0, ctx[RC_PREV_HP] - monsters_hp) / ctx[RC_HP0], 1.0);
    if (clear && !(ctx[RC_WAS_CLEAR] != 0)) events |= 1 | (room_type == 5 ? 4 : 0);
    if (ctx[RC_NOHIT_ON] != 0) {   // tok_obs.nohit_step for this room (the same room: no other room's entry moves)
        int h0 = ctx[RC_NH] != 0, h1 = ctx[RC_NH + 1] != 0, h2 = ctx[RC_NH + 2] != 0;
        int g0 = h0, g1 = h1, g2 = h2;
        if (hurt > 0) g1 = 1;
        if (monsters_hp > 0 || dmg > 0) g0 = 1;
        if ((events & 1) && g0 && !g1 && !g2) {
            events |= 128;   // EV_NOHIT
            g2 = 1;
        }
        if (g0 != h0 || g1 != h1 || g2 != h2) {
            ctx[RC_NH] = g0;
            ctx[RC_NH + 1] = g1;
            ctx[RC_NH + 2] = g2;
            dirty |= 2;
        }
    }
    wr_f(row + offs[RO_HURT], hurt);
    wr_f(row + offs[RO_DAMAGE], dmg);
    row[offs[RO_EVENTS]] = (unsigned char)events;
    row[offs[RO_REWIND]] = 0;   // (rewind on: no restore and no room change here; off: 0)
    ctx[RC_ROOM] = room_idx;
    ctx[RC_WAS_CLEAR] = clear ? 1 : 0;
    ctx[RC_PREV_DMG] = damage_taken;
    ctx[RC_PREV_HP] = monsters_hp;
    int dead = pv[33] != 0;
    int done;
    if (floor_ep) {
        int first_mode = ctx[RC_FIRST_MODE] != 0;
        if (first_mode) {   // --stall-progress first: what this episode does for the first time (this room's key)
            int prog = 0;
            if (!(ctx[RC_EVER] != 0)) {
                ctx[RC_EVER] = 1;
                prog = 1;
                dirty |= 4;
            }
            if ((events & 1) && !(ctx[RC_EVER + 1] != 0)) {
                ctx[RC_EVER + 1] = 1;
                prog = 1;
                dirty |= 4;
            }
            if (dmg > 0 && !(ctx[RC_EVER + 2] != 0)) {
                ctx[RC_EVER + 2] = 1;
                prog = 1;
                dirty |= 4;
            }
            if (prog) ctx[RC_PROGRESS] = (double)t;   // (an id held anew comes with an inventory block: handed back)
        } else if (events || dmg > 0) {
            ctx[RC_PROGRESS] = (double)t;   // a new or cleared room, or a monster hurt
        }
        if (ctx[RC_STALL_MODE] != 0 && !first_mode) {
            double res[4] = {pv[14], pv[16], pv[15], units};
            if (ctx[RC_HAVE_RES] != 0)
                for (int i = 0; i < 4; i++)
                    if (res[i] > ctx[RC_PREV_RES + i]) {
                        ctx[RC_PROGRESS] = (double)t;
                        break;
                    }
            for (int i = 0; i < 4; i++) ctx[RC_PREV_RES + i] = res[i];
            ctx[RC_HAVE_RES] = 1;
        }
        int stalled = stall > 0 && (double)t - ctx[RC_PROGRESS] >= stall;
        done = dead ? 2 : (!run_ep && (double)stage != ctx[RC_STAGE0]) ? 1 : ((double)t >= limit || stalled) ? 3 : 0;
    } else {
        done = dead ? 2 : clear ? 1 : (double)t >= limit ? 3 : 0;
    }
    if (v3) {   // v3_backfill_stall: P 40 / 53 of every body, with this record's progress counted
        int known = floor_ep && stall > 0;
        float share = known ? (float)py_min((double)(t - (long)ctx[RC_PROGRESS]) / stall, 1.0) : 0.0f;
        float kn = known ? 1.0f : 0.0f;
        unsigned char *fr = row + offs[RO_VIS_FRAME];
        for (long i = 0; i < bodies; i++) {
            long base = (ABP_V3_FIXED + i * ABP_V3_PF) * 4;
            wr_f(fr + base + ABP_V3_P_STALL_SHARE * 4, share);
            wr_f(fr + base + ABP_V3_P_STALL_KNOWN * 4, kn);
        }
    }
    int32_t tt = (int32_t)t;
    memcpy(row + offs[RO_T], &tt, 4);
    row[offs[RO_DONE]] = (unsigned char)done;
    if (post && offs[RO_STAGE] >= 0) {   // encode_row's _items_step
        row[offs[RO_STAGE]] = (unsigned char)(stage < 0 ? 0 : stage > 255 ? 255 : stage);
        if (post == 2) {
            double active = pv[24], charge = pv[25];
            long a = (long)active;   // int(active)
            int ev = 0;
            if (ctx[RC_PREV_A_HAVE] != 0) {
                double pa = ctx[RC_PREV_A], ad = (double)a;
                double pc = ctx[RC_PREV_C];
                if ((ad == pa && a != 0 && charge < pc) || (pa != 0 && a == 0 && ctx[RC_PREV_MAXC] == 0)) ev |= 32;
            }
            if (!(ctx[RC_PREV_A_HAVE] != 0) || ctx[RC_PREV_A] != (double)a || !(ctx[RC_PREV_C] == charge) ||
                ctx[RC_PREV_MAXC] != ctx[RC_MAX_CHARGE])
                dirty |= 8;
            ctx[RC_PREV_A_HAVE] = 1;
            ctx[RC_PREV_A] = (double)a;
            ctx[RC_PREV_C] = charge;
            ctx[RC_PREV_MAXC] = ctx[RC_MAX_CHARGE];
            int16_t *pitem = (int16_t *)ext[1];
            float *pinv = (float *)ext[2];
            pitem[0] = (int16_t)(a < 0 ? 0 : a > RE_N_COLLECTIBLE - 1 ? RE_N_COLLECTIBLE - 1 : a);
            double mc = ctx[RC_MAX_CHARGE];
            pinv[0] = mc > 0 ? (float)py_min(charge / mc, 1.0) : 0.0f;
            pinv[7] = (float)((double)stage / 12);
            memcpy(row + offs[RO_INV], (const void *)ext[0], RE_INV_CAP * 2 * 2);
            memcpy(row + offs[RO_PITEM], pitem, 6 * 2);
            memcpy(row + offs[RO_PINV], pinv, RE_PINV_F * 4);
            if (ev) row[offs[RO_EVENTS]] |= (unsigned char)ev;
        }
    }
    int64_t episode = (int64_t)ctx[RC_EPISODE], seed = (int64_t)ctx[RC_SEED];
    int32_t group = (int32_t)ctx[RC_GROUP];
    memcpy(row + offs[RO_EPISODE], &episode, 8);
    memcpy(row + offs[RO_SEED], &seed, 8);
    memcpy(row + offs[RO_GROUP], &group, 4);
    row[offs[RO_FIRST]] = (unsigned char)(ctx[RC_FIRST] != 0);
    ctx[RC_HURT] = hurt > 0;
    ctx[RC_TSEEN] = tseen;
    if (tseen) ctx[RC_TVERSION] = tversion;
    ctx[RC_OUT_V3] = v3;
    ctx[RC_OUT_DIRTY] = dirty;
    return done;
}
