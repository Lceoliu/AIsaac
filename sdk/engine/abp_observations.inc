// ---- ABP_OBS_INIT: native lean observation, see the header ----
// Lua 5.3 C API and game functions statically linked in isaac.x64. Every address is checked against its exported name
// (dladdr) before anything is registered; the getters are the very functions luabridge calls for the bridge's Lua code
// (found in register_classes, RVA 0x35C250), called here directly.
typedef struct lua_State lua_State;
typedef int (*lua_cfn)(lua_State *);
#define G_LUAENGINE 0xdbc380UL        // g_LuaEngine: LuaEngine*, whose first field is the lua_State*
#define GAME_ROOM 0x99e8UL            // Game: Room* (Game::GetRoom)
#define ROOM_ENTITIES 0x1640UL        // Room: Entity** of the room's entity list (what Isaac.GetRoomEntities returns,
#define ROOM_ENTITY_COUNT 0x164cUL    //   LuaEngine::lua_get_entities) and its count (uint32)
#define VT_CAN_SHUT_DOORS 0x78UL      // Entity vtable slots (luabridge registers e:CanShutDoors() / e:IsBoss() as the
#define VT_IS_BOSS 0x80UL             //   virtual member pointers 0x79 / 0x81)
// luabridge data members (addData offsets in register_classes)
#define PL_FIRE_DELAY 0x26dc          // Entity_Player: int FireDelay
#define PL_MAX_FIRE_DELAY 0x26e0      //   int MaxFireDelay
#define PL_SHOT_SPEED 0x26e4          //   float ShotSpeed
#define PL_DAMAGE 0x26f0              //   float Damage
#define PL_TEAR_HEIGHT 0x26f4         //   float TearHeight
#define PL_MOVE_SPEED 0x27e4          //   float MoveSpeed
#define PL_LUCK 0x27e8                //   float Luck
#define PL_CAN_FLY 0x27ec             //   bool CanFly

#define PL_CHARGE 0x2634              //   int: the charge counter the charge bar shows (Brimstone, Lung, Knife, ...)
#define PL_WEAPON_TYPES 0x2628        //   bool[11]: HasWeaponType(w) is the byte at +0x2628 + w
#define DOOR_TARGET_TYPE 0x538        // GridEntity_Door: int TargetRoomType
#define DOOR_TARGET_INDEX 0xa2c       //   int TargetRoomIndex
#define DESC_SAFE_GRID_INDEX 0x4      // RoomDescriptor: int SafeGridIndex
#define DESC_VISITED 0x4c             //   unsigned VisitedCount
#define LEAN_MAGIC 0x33504241u
#define LEAN_FULL_EVERY 30

#define OBS_FUNC_LIST(X) \
    X(PUSHLSTRING, 0x92e080, "lua_pushlstring") X(PUSHNUMBER, 0x92e040, "lua_pushnumber") \
    X(PUSHINTEGER, 0x92e060, "lua_pushinteger") X(PUSHNIL, 0x92e020, "lua_pushnil") \
    X(PUSHBOOLEAN, 0x92e320, "lua_pushboolean") X(PUSHCCLOSURE, 0x92e250, "lua_pushcclosure") \
    X(SETGLOBAL, 0x92e7a0, "lua_setglobal") X(TOINTEGERX, 0x92ddc0, "lua_tointegerx") \
    X(TOBOOLEAN, 0x92de10, "lua_toboolean") X(LUAENGINE, 0xdbc380, "g_LuaEngine") \
    X(E_TYPE, 0x780600, "_ZNK6Entity7GetTypeEv") X(E_VARIANT, 0x780610, "_ZNK6Entity10GetVariantEv") \
    X(E_SUBTYPE, 0x780630, "_ZNK6Entity10GetSubTypeEv") X(E_INDEX, 0x780810, "_ZNK6Entity8GetIndexEv") \
    X(E_POSITION, 0x780690, "_ZNK6Entity11GetPositionEv") X(E_VELOCITY, 0x7806a0, "_ZNK6Entity11GetVelocityEv") \
    X(E_SIZE, 0x746710, "_ZN15LuaProxyHelpers7GetSizeEPK6Entity") \
    X(E_SIZEMULTI, 0x7807a0, "_ZNK6Entity12GetSizeMultiEv") \
    X(E_ECC, 0x780840, "_ZNK6Entity23GetEntityCollisionClassEv") \
    X(E_GCC, 0x780830, "_ZNK6Entity21GetGridCollisionClassEv") \
    X(E_CDMG, 0x780870, "_ZNK6Entity18GetCollisionDamageEv") \
    X(E_FRAMECOUNT, 0x53a500, "_ZNK6Entity13GetFrameCountEv") X(E_FLIPX, 0x780750, "_ZNK6Entity8GetFlipXEv") \
    X(E_VISIBLE, 0x7806f0, "_ZNK6Entity10GetVisibleEv") X(E_HP, 0x7807e0, "_ZNK6Entity12GetHitPointsEv") \
    X(E_MAXHP, 0x7807d0, "_ZNK6Entity15GetMaxHitPointsEv") X(E_IS_DEAD, 0x780910, "_ZNK6Entity6IsDeadEv") \
    X(E_IS_ENEMY, 0x53b610, "_ZNK6Entity7IsEnemyEv") X(E_IS_VULNERABLE, 0x53b620, "_ZNK6Entity17IsVulnerableEnemyEv") \
    X(E_SPRITE, 0x7809c0, "_ZN6Entity9GetSpriteEv") X(E_CANSHUT_BASE, 0x541a80, "_ZNK6Entity12CanShutDoorsEv") \
    X(E_ISBOSS_BASE, 0x541a90, "_ZNK6Entity6IsBossEv") \
    X(ANM2_FRAME, 0x4f2ec0, "_ZNK4ANM28GetFrameEv") X(ANM2_PLAYING, 0x4f2ad0, "_ZNK4ANM29IsPlayingEPKc") \
    X(ANM2_FINISHED, 0x4f2b20, "_ZNK4ANM210IsFinishedEPKc") \
    X(NPC_CHAMPION, 0x781e60, "_ZNK10Entity_NPC19GetChampionColorIdxEv") \
    X(TEAR_HEIGHT, 0x7809d0, "_ZNK11Entity_Tear9GetHeightEv") \
    X(TEAR_FALL, 0x7809e0, "_ZNK11Entity_Tear15GetFallingSpeedEv") \
    X(TEAR_SCALE, 0x780a00, "_ZNK11Entity_Tear8GetScaleEv") \
    X(PROJ_HEIGHT, 0x781bb0, "_ZNK17Entity_Projectile9GetHeightEv") \
    X(PROJ_FALL, 0x781bf0, "_ZNK17Entity_Projectile15GetFallingSpeedEv") \
    X(PROJ_SCALE, 0x781d60, "_ZNK17Entity_Projectile8GetScaleEv") \
    X(TEAR_FLAGS, 0x780a10, "_ZNK11Entity_Tear12GetTearFlagsEv") \
    X(PROJ_FLAGS, 0x781da0, "_ZNK17Entity_Projectile18GetProjectileFlagsEv") \
    X(PICKUP_PRICE, 0x782250, "_ZNK13Entity_Pickup8GetPriceEv") \
    X(P_GET, 0x747190, "_ZN9LuaEngine14lua_get_playerEi") X(G_NUM_PLAYERS, 0x781ed0, "_ZN4Game13GetNumPlayersEv") \
    X(G_FRAME, 0x781f30, "_ZN4Game13GetFrameCountEv") X(G_PAUSED, 0x6dd5b0, "_ZNK4Game8IsPausedEv") \
    X(G_ROOM, 0x781ec0, "_ZN4Game7GetRoomEv") X(G_LEVEL, 0x781eb0, "_ZN4Game8GetLevelEv") \
    X(P_HEARTS, 0x781880, "_ZNK13Entity_Player9GetHeartsEv") X(P_MAXHEARTS, 0x781890, "_ZNK13Entity_Player12GetMaxHeartsEv") \
    X(P_SOUL, 0x7818a0, "_ZNK13Entity_Player13GetSoulHeartsEv") \
    X(P_BLACK, 0x7818b0, "_ZNK13Entity_Player14GetBlackHeartsEv") \
    X(P_BONE, 0x781b80, "_ZNK13Entity_Player13GetBoneHeartsEv") \
    X(P_ETERNAL, 0x7818c0, "_ZNK13Entity_Player16GetEternalHeartsEv") \
    X(P_GOLDEN, 0x781910, "_ZNK13Entity_Player15GetGoldenHeartsEv") \
    X(P_LIVES, 0x65a270, "_ZNK13Entity_Player13GetExtraLivesEv") X(P_COINS, 0x781920, "_ZNK13Entity_Player11GetNumCoinsEv") \
    X(P_BOMBS, 0x7818d0, "_ZNK13Entity_Player11GetNumBombsEv") X(P_KEYS, 0x7818e0, "_ZNK13Entity_Player10GetNumKeysEv") \
    X(P_ACTIVE, 0x781750, "_ZNK13Entity_Player13GetActiveItemEv") \
    X(P_CHARGE, 0x781760, "_ZNK13Entity_Player15GetActiveChargeEv") \
    X(P_NEEDS_CHARGE, 0x65a5e0, "_ZNK13Entity_Player11NeedsChargeEv") \
    X(P_DMG_COOLDOWN, 0x781a10, "_ZNK13Entity_Player17GetDamageCooldownEv") \
    X(P_CONTROLS, 0x7819f0, "_ZNK13Entity_Player18GetControlsEnabledEv") \
    X(P_HEAD_DIR, 0x7817f0, "_ZNK13Entity_Player16GetHeadDirectionEv") \
    X(P_FIRE_DIR, 0x7817e0, "_ZNK13Entity_Player16GetFireDirectionEv") \
    X(P_MOVE_DIR, 0x7817d0, "_ZNK13Entity_Player20GetMovementDirectionEv") \
    X(P_DAMAGE_TAKEN, 0x781ad0, "_ZNK13Entity_Player19GetTotalDamageTakenEv") \
    X(P_PLAYER_TYPE, 0x781930, "_ZNK13Entity_Player13GetPlayerTypeEv") \
    X(R_TYPE, 0x781060, "_ZNK4Room7GetTypeEv") X(R_SHAPE, 0x7810a0, "_ZNK4Room12GetRoomShapeEv") \
    X(R_WIDTH, 0x781120, "_ZNK4Room12GetGridWidthEv") X(R_HEIGHT, 0x781130, "_ZNK4Room13GetGridHeightEv") \
    X(R_SIZE, 0x781140, "_ZNK4Room11GetGridSizeEv") X(R_ALIVE, 0x7811b0, "_ZN4Room20GetAliveEnemiesCountEv") \
    X(R_FRAME, 0x82fb00, "_ZN4Room13GetFrameCountEv") X(R_TOPLEFT, 0x781180, "_ZNK4Room13GetTopLeftPosEv") \
    X(R_BOTTOMRIGHT, 0x781190, "_ZNK4Room17GetBottomRightPosEv") X(R_CLEAR, 0x781150, "_ZNK4Room7IsClearEv") \
    X(R_DOOR, 0x781030, "_ZN4Room7GetDoorE9eDoorSlot") X(R_COLLISION, 0x82d0a0, "_ZNK4Room16GetGridCollisionEi") \
    X(R_GRID_ENTITY, 0x781100, "_ZNK4Room13GetGridEntityEi") \
    X(L_STAGE, 0x781490, "_ZNK5Level8GetStageEv") X(L_ROOM_INDEX, 0x7813e0, "_ZNK5Level19GetCurrentRoomIndexEv") \
    X(L_ROOM_DESC, 0x734400, "_ZN5Level18GetCurrentRoomDescEv") X(L_ROOM_BY_IDX, 0x733cd0, "_ZN5Level12GetRoomByIdxEi") \
    X(D_CLEAR, 0x780ec0, "_ZNK14RoomDescriptor7IsClearEv") \
    X(GE_TYPE, 0x780d90, "_ZN10GridEntity7GetTypeEv") X(GE_VARIANT, 0x780da0, "_ZN10GridEntity10GetVariantEv") \
    X(GE_POSITION, 0x6f96f0, "_ZNK10GridEntity11GetPositionEv") \
    X(DOOR_OPEN, 0x780e40, "_ZNK15GridEntity_Door6IsOpenEv") X(DOOR_LOCKED, 0x7833b0, "_ZNK15GridEntity_Door8IsLockedEv")

#define OBS_ENUM(id, va, name) F_##id,
enum { OBS_FUNC_LIST(OBS_ENUM) F_COUNT };
#define OBS_ENTRY(id, va, name) [F_##id] = {(uintptr_t)va, name},
static const struct { uintptr_t va; const char *name; } OBS_FUNCS[F_COUNT] = { OBS_FUNC_LIST(OBS_ENTRY) };

typedef struct { float x, y; } vec2f;
typedef void *(*dyncast_fn)(const void *, const void *, const void *, ptrdiff_t);
static dyncast_fn obs_dyncast;
static const void *ti_entity, *ti_npc, *ti_tear, *ti_projectile, *ti_pickup;
static int obs_ready = -1;            // -1 not checked, 0 refused, 1 registered
static char obs_refusal[160];
static unsigned char *obs_buf;
static size_t obs_cap;
static uint64_t obs_calls, obs_fallbacks, obs_terrain_calls;

#define FN(id) ((void *)OBS_FUNCS[F_##id].va)
#define G0(T, id, obj) (((T (*)(const void *))FN(id))(obj))                       // T getter(this)
#define G1(T, id, obj, a) (((T (*)(const void *, int))FN(id))((obj), (a)))        // T getter(this, int)
#define FIELD(T, obj, off) (*(const T *)((const char *)(obj) + (off)))
#define LPUSHNIL(L) ((void (*)(lua_State *))FN(PUSHNIL))(L)
#define LPUSHSTR(L, s, n) ((const char *(*)(lua_State *, const void *, size_t))FN(PUSHLSTRING))((L), (s), (n))
#define LPUSHBOOL(L, b) ((void (*)(lua_State *, int))FN(PUSHBOOLEAN))((L), (b))
#define LPUSHINT(L, v) ((void (*)(lua_State *, long long))FN(PUSHINTEGER))((L), (v))
#define LTOINT(L, i) ((long long (*)(lua_State *, int, int *))FN(TOINTEGERX))((L), (i), NULL)
#define LTOBOOL(L, i) ((int (*)(lua_State *, int))FN(TOBOOLEAN))((L), (i))

static int obs_check(void) {
    for (int i = 0; i < F_COUNT; i++) {
        Dl_info info;
        if (!dladdr((void *)OBS_FUNCS[i].va, &info) || (uintptr_t)info.dli_saddr != OBS_FUNCS[i].va || !info.dli_sname ||
            strcmp(info.dli_sname, OBS_FUNCS[i].name) != 0) {
            snprintf(obs_refusal, sizeof obs_refusal, "%s not at 0x%lx", OBS_FUNCS[i].name,
                     (unsigned long)OBS_FUNCS[i].va);
            return 0;
        }
    }
    obs_dyncast = (dyncast_fn)dlsym(RTLD_DEFAULT, "__dynamic_cast");
    ti_entity = dlsym(RTLD_DEFAULT, "_ZTI6Entity");
    ti_npc = dlsym(RTLD_DEFAULT, "_ZTI10Entity_NPC");
    ti_tear = dlsym(RTLD_DEFAULT, "_ZTI11Entity_Tear");
    ti_projectile = dlsym(RTLD_DEFAULT, "_ZTI17Entity_Projectile");
    ti_pickup = dlsym(RTLD_DEFAULT, "_ZTI13Entity_Pickup");
    const uintptr_t *vt = (const uintptr_t *)dlsym(RTLD_DEFAULT, "_ZTV6Entity");
    if (!obs_dyncast || !ti_entity || !ti_npc || !ti_tear || !ti_projectile || !ti_pickup || !vt) {
        snprintf(obs_refusal, sizeof obs_refusal, "dynamic_cast / typeinfo / vtable not found");
        return 0;
    }
    // the base class's own slots are Entity::CanShutDoors / Entity::IsBoss (vtable entries start 16 bytes in)
    if (vt[2 + VT_CAN_SHUT_DOORS / 8] != OBS_FUNCS[F_E_CANSHUT_BASE].va ||
        vt[2 + VT_IS_BOSS / 8] != OBS_FUNCS[F_E_ISBOSS_BASE].va) {
        snprintf(obs_refusal, sizeof obs_refusal, "Entity vtable slots differ");
        return 0;
    }
    return 1;
}

static inline int vcall_bool(const void *e, uintptr_t slot) {
    const uintptr_t *vt = *(const uintptr_t *const *)e;
    return ((char (*)(const void *))vt[slot / 8])(e) != 0;
}

static inline int gbool(void *fn, const void *obj) {   // a bool getter (only AL is defined)
    return ((char (*)(const void *))fn)(obj) != 0;
}

static void obs_reserve(size_t need) {
    if (need <= obs_cap) return;
    size_t cap = obs_cap ? obs_cap : 8192;
    while (cap < need) cap *= 2;
    unsigned char *b = realloc(obs_buf, cap);
    if (!b) abort();
    obs_buf = b;
    obs_cap = cap;
}

#define PUT(off, v) do { __typeof__(v) put_tmp_ = (v); memcpy(obs_buf + (off), &put_tmp_, sizeof put_tmp_); } while (0)
// Lua numbers: luabridge hands an engine float to Lua as a double; string.pack writes a "d" field as that double and an
// "f" field as that double rounded to float. F2D / F2F do the same conversions (bit for bit, NaNs included).
#define F2D(f) ((double)(float)(f))
#define F2F(f) ((float)(double)(float)(f))

static int obs_fallback(lua_State *L, const char *why) {
    LPUSHNIL(L);
    LPUSHSTR(L, why, strlen(why));
    return 2;
}

static inline uintptr_t obs_game(void) { return *(volatile uintptr_t *)G_GAME; }

// lean_room_index: the current room's SafeGridIndex (as Level:GetCurrentRoomIndex() when that is negative).
static int obs_room_index(uintptr_t game) {
    const void *level = G0(const void *, G_LEVEL, (const void *)game);
    int idx = G0(int, L_ROOM_INDEX, level);
    if (idx >= 0) {
        const void *desc = G0(const void *, L_ROOM_DESC, level);
        if (desc) idx = FIELD(int32_t, desc, DESC_SAFE_GRID_INDEX);
    }
    return idx;
}

// ---- terrain change check (the bridge's lean_terrain_changed, same rules, its own state) ----
// The signatures are kept in binary, not as the Lua strings: two signatures are equal exactly when the Lua strings
// would be (the player's CanFly and Size, every cell's collision class, the eight door variants or -1, the cells holding
// a trapdoor or stairs). Each path keeps its own state; the bridge forces a full pass whenever it switches paths.
typedef struct { int32_t *v; size_t n, cap; int valid; } i32vec;
static i32vec tr_full_sig, tr_part_sig, tr_scratch, tr_cells;
static int tr_have_cells;
static long long tr_full_at = -100000;

static void iv_push(i32vec *a, int32_t x) {
    if (a->n == a->cap) {
        size_t cap = a->cap ? a->cap * 2 : 512;
        int32_t *v = realloc(a->v, cap * sizeof *v);
        if (!v) abort();
        a->v = v;
        a->cap = cap;
    }
    a->v[a->n++] = x;
}

static int iv_equal(const i32vec *a, const i32vec *b) {
    return a->valid && b->valid && a->n == b->n && memcmp(a->v, b->v, a->n * sizeof *a->v) == 0;
}

static void iv_copy(i32vec *dst, const i32vec *src) {
    dst->n = 0;
    for (size_t i = 0; i < src->n; i++) iv_push(dst, src->v[i]);
    dst->valid = 1;
}

static void door_variants(const void *room, i32vec *sig) {
    for (int slot = 0; slot < 8; slot++) {
        const void *d = G1(const void *, R_DOOR, room, slot);
        iv_push(sig, d ? (int32_t)G0(uint32_t, GE_VARIANT, d) : -1);
    }
}


#define GE_STATE 0x10
#define GE_COLLISION_CLASS 0x40
static i32vec tr_content_sig, tr_content_now;
static uint64_t tr_content_changes;

static int obs_terrain_content(const void *room) {
    i32vec *k = &tr_content_now;
    k->n = 0;
    k->valid = 1;
    int n = G0(int, R_SIZE, room);
    for (int i = 0; i < n; i++) {
        iv_push(k, G1(int, R_COLLISION, room, i));
        const void *g = G1(const void *, R_GRID_ENTITY, room, i);
        if (!g) {
            iv_push(k, -1);
            continue;
        }
        iv_push(k, G0(int, GE_TYPE, g));
        iv_push(k, G0(int, GE_VARIANT, g));
        iv_push(k, FIELD(int32_t, g, GE_STATE));
        iv_push(k, FIELD(int32_t, g, GE_COLLISION_CLASS));
    }
    int changed = tr_content_sig.valid && !iv_equal(k, &tr_content_sig);
    tr_content_changes += changed;
    iv_copy(&tr_content_sig, k);
    return changed;
}

static int obs_terrain_changed(const void *room, const void *player, long long lf, int force) {
    int changed = 0;
    if (force || !tr_have_cells || lf - tr_full_at >= LEAN_FULL_EVERY || lf < tr_full_at) {
        i32vec *sig = &tr_scratch;
        sig->n = 0;
        sig->valid = 1;
        double size = F2D(G0(float, E_SIZE, player));
        int32_t sz[2];
        memcpy(sz, &size, sizeof size);
        iv_push(sig, FIELD(unsigned char, player, PL_CAN_FLY) != 0);
        iv_push(sig, sz[0]);
        iv_push(sig, sz[1]);
        int n = G0(int, R_SIZE, room);
        for (int i = 0; i < n; i++) iv_push(sig, G1(int, R_COLLISION, room, i));
        door_variants(room, sig);
        for (int i = 0; i < n; i++) {
            const void *g = G1(const void *, R_GRID_ENTITY, room, i);
            if (g) {
                int gt = G0(int, GE_TYPE, g);
                if (gt == 17 || gt == 18) {
                    iv_push(sig, gt);
                    iv_push(sig, i);
                }
            }
        }
        tr_full_at = lf;
        if (force || !iv_equal(sig, &tr_full_sig)) {
            iv_copy(&tr_full_sig, sig);
            tr_cells.n = 0;
            for (int i = 0; i < n; i++) {
                int c = G1(int, R_COLLISION, room, i);
                if (c != 0 && c != 4) iv_push(&tr_cells, i);
            }
            tr_have_cells = 1;
            tr_part_sig.valid = 0;
            changed = 1;
        }
    }
    i32vec *part = &tr_scratch;
    part->n = 0;
    part->valid = 1;
    for (size_t k = 0; k < tr_cells.n; k++) iv_push(part, G1(int, R_COLLISION, room, tr_cells.v[k]));
    door_variants(room, part);
    if (tr_part_sig.valid && !iv_equal(part, &tr_part_sig)) changed = 1;
    iv_copy(&tr_part_sig, part);

    if (obs_terrain_content(room)) changed = 1;
    if (changed) tr_full_sig.valid = 0;
    return changed;
}

// Lua: resend, here, clear = abp_native_terrain(logic_frames, force)
static int obs_lua_terrain(lua_State *L) {
    obs_terrain_calls++;
    uintptr_t game = obs_game();
    const void *room = game ? G0(const void *, G_ROOM, (const void *)game) : NULL;
    const void *player0 = ((const void *(*)(int))FN(P_GET))(0);
    if (!room || !player0) {
        obs_fallbacks++;
        return obs_fallback(L, "no room or player");
    }
    int resend = obs_terrain_changed(room, player0, LTOINT(L, 1), LTOBOOL(L, 2));
    LPUSHBOOL(L, resend);
    LPUSHINT(L, obs_room_index(game));
    LPUSHBOOL(L, G0(char, R_CLEAR, room) != 0);
    return 3;
}

// Lua: same = abp_native_terrain_key(mark) -- the bridge's terrain block cache (abp_bridge.lua ABP_TERRAIN_CACHE): is
// everything the terrain block's two JSON strings are built from (terrain_record(room, player0, true), grid_records)
// the same as at the last marked call? mark: this call's key becomes the reference. The key: room shape, grid width,
// height and size, room index, stage, player 0's Size (as the double Lua sees) and CanFly; per cell the room's
// collision class and, with a grid entity, its type, variant, state (+0x10, GetState), collision class (+0x40, the
// CollisionClass property: luabridge data member, register_classes) and position (GE_STATE, GE_COLLISION_CLASS above).
static i32vec tk_ref, tk_now;
static uint64_t tk_calls, tk_same;

static int obs_lua_tkey(lua_State *L) {
    tk_calls++;
    int mark = LTOBOOL(L, 1);
    uintptr_t game = obs_game();
    const void *room = game ? G0(const void *, G_ROOM, (const void *)game) : NULL;
    const void *level = game ? G0(const void *, G_LEVEL, (const void *)game) : NULL;
    const void *player0 = ((const void *(*)(int))FN(P_GET))(0);
    if (!room || !level || !player0) {
        tk_ref.valid = 0;
        LPUSHBOOL(L, 0);
        return 1;
    }
    i32vec *k = &tk_now;
    k->n = 0;
    k->valid = 1;
    double size = F2D(G0(float, E_SIZE, player0));
    int32_t sz[2];
    memcpy(sz, &size, sizeof size);
    int n = G0(int, R_SIZE, room);
    iv_push(k, G0(int, R_SHAPE, room));
    iv_push(k, G0(int, R_WIDTH, room));
    iv_push(k, G0(int, R_HEIGHT, room));
    iv_push(k, n);
    iv_push(k, obs_room_index(game));
    iv_push(k, G0(int, L_STAGE, level));
    iv_push(k, sz[0]);
    iv_push(k, sz[1]);
    iv_push(k, FIELD(unsigned char, player0, PL_CAN_FLY) != 0);
    for (int i = 0; i < n; i++) {
        iv_push(k, G1(int, R_COLLISION, room, i));
        const void *g = G1(const void *, R_GRID_ENTITY, room, i);
        if (!g) {
            iv_push(k, -1);
            continue;
        }
        vec2f pos = G0(vec2f, GE_POSITION, g);
        int32_t px, py;
        memcpy(&px, &pos.x, 4);
        memcpy(&py, &pos.y, 4);
        iv_push(k, G0(int, GE_TYPE, g));
        iv_push(k, G0(int, GE_VARIANT, g));
        iv_push(k, FIELD(int32_t, g, GE_STATE));
        iv_push(k, FIELD(int32_t, g, GE_COLLISION_CLASS));
        iv_push(k, px);
        iv_push(k, py);
    }
    int same = iv_equal(k, &tk_ref);
    tk_same += same;
    if (mark) iv_copy(&tk_ref, k);
    LPUSHBOOL(L, same);
    return 1;
}

// ---- the fixed part of the lean observation (pack_lean up to the lasers) ----
static const char *const ANIM_MONSTRO[] = {"Walk", "JumpUp", "JumpDown", "Taunt", "Appear", "Death"};
static const char *const ANIM_BOMB[] = {"Pulse", "Idle", "Explode"};


#define LEAN_ENTITY_BYTES 148
static const char *obs_entities(uintptr_t room, size_t *off, double *monsters_hp, double *blocking_hp,
                                long long *blocking_count) {
    void *const *list = *(void *const *const *)(room + ROOM_ENTITIES);
    uint32_t n = *(const uint32_t *)(room + ROOM_ENTITY_COUNT);
    obs_reserve(*off + 2 + (size_t)n * LEAN_ENTITY_BYTES);
    size_t at = *off + 2;
    unsigned count = 0;
    for (uint32_t i = 0; i < n; i++) {
        const void *e = list[i];
        if (!e) continue;   // lua_get_entities pushes nil for it, which luaL_ref does not store
        int t = G0(int, E_TYPE, e);
        const void *npc = (t >= 10 && t < 1000) ? obs_dyncast(e, ti_entity, ti_npc, 0) : NULL;   // e:ToNPC()
        if (npc) {
            double hp = F2D(G0(float, E_HP, e));
            int blocks = vcall_bool(e, VT_CAN_SHUT_DOORS) && !gbool(FN(E_IS_DEAD), e);
            if (hp > 0) {
                if (t != 17 && t != 33 && t != 245 && t != 292) *monsters_hp = *monsters_hp + hp;   // is_monster
                if (blocks) {
                    *blocking_hp = *blocking_hp + hp;
                    (*blocking_count)++;
                }
            } else if (blocks) {
                (*blocking_count)++;
            }
        }
        if (t == 1) continue;
        uint32_t variant = G0(uint32_t, E_VARIANT, e);
        if (t == 1000) {
            switch (variant) {   // cfg.effect_whitelist
            case 1: case 22: case 23: case 26: case 30: case 45: case 46: case 51: case 53: case 55: break;
            default: continue;
            }
        }
        if (!gbool(FN(E_VISIBLE), e)) continue;
        int kind = 0, flags = 0, anim = 0;
        int32_t champion = -1;
        float hpf = 0.0f, a = 0.0f, b = 0.0f, c = 0.0f;
        uint64_t word = 0;
        int32_t price = 0;
        if (t == 2) {
            const void *x = obs_dyncast(e, ti_entity, ti_tear, 0);
            if (!x) return "ToTear";
            kind = 1;
            a = F2F(G0(float, TEAR_HEIGHT, x));
            b = F2F(G0(float, TEAR_FALL, x));
            c = F2F(G0(float, TEAR_SCALE, x));
            word = G0(uint64_t, TEAR_FLAGS, x);
        } else if (t == 9) {
            const void *x = obs_dyncast(e, ti_entity, ti_projectile, 0);
            if (!x) return "ToProjectile";
            kind = 2;
            a = F2F(G0(float, PROJ_HEIGHT, x));
            b = F2F(G0(float, PROJ_FALL, x));
            c = F2F(G0(float, PROJ_SCALE, x));
            word = G0(uint64_t, PROJ_FLAGS, x);
        } else if (t == 7) {
            return "laser";
        } else if (t == 4) {
            kind = 4;
        } else if (t == 5) {
            const void *x = obs_dyncast(e, ti_entity, ti_pickup, 0);   // e:ToPickup()
            if (!x) return "ToPickup";
            kind = 5;
            price = G0(int32_t, PICKUP_PRICE, x);
        } else if (npc) {
            kind = 6;
            int boss = vcall_bool(e, VT_IS_BOSS);
            if (gbool(FN(E_IS_ENEMY), e)) flags += 1;
            if (gbool(FN(E_IS_VULNERABLE), e)) flags += 2;
            if (boss) {
                flags += 4;
                double maxhp = F2D(G0(float, E_MAXHP, e));
                if (maxhp > 0) hpf = (float)(F2D(G0(float, E_HP, e)) / maxhp);
            }
            if (vcall_bool(e, VT_CAN_SHUT_DOORS) && !gbool(FN(E_IS_DEAD), e)) flags += 8;
            champion = G0(int32_t, NPC_CHAMPION, npc);
        }
        const void *spr = G0(const void *, E_SPRITE, e);
        const char *const *names = t == 20 ? ANIM_MONSTRO : t == 4 ? ANIM_BOMB : NULL;   // ANIMATIONS
        int n_names = t == 20 ? 6 : t == 4 ? 3 : 0;
        for (int k = 0; k < n_names; k++) {
            if (((char (*)(const void *, const char *))FN(ANM2_PLAYING))(spr, names[k]) ||
                ((char (*)(const void *, const char *))FN(ANM2_FINISHED))(spr, names[k])) {
                anim = k + 1;
                break;
            }
        }
        uint32_t subtype = G0(uint32_t, E_SUBTYPE, e);
        if (variant > 0x7fffffffu || subtype > 0x7fffffffu) return "int32 range";   // string.pack "i4" refuses it
        vec2f pos = G0(vec2f, E_POSITION, e), vel = G0(vec2f, E_VELOCITY, e), sm = G0(vec2f, E_SIZEMULTI, e);
        PUT(at + 0, (int64_t)G0(uint32_t, E_INDEX, e));
        PUT(at + 8, (int32_t)t);
        PUT(at + 12, (int32_t)variant);
        PUT(at + 16, (int32_t)subtype);
        PUT(at + 20, F2D(pos.x));
        PUT(at + 28, F2D(pos.y));
        PUT(at + 36, F2D(vel.x));
        PUT(at + 44, F2D(vel.y));
        PUT(at + 52, F2F(G0(float, E_SIZE, e)));
        PUT(at + 56, F2F(sm.x));
        PUT(at + 60, F2F(sm.y));
        PUT(at + 64, (int32_t)G0(int, E_ECC, e));
        PUT(at + 68, (int32_t)G0(int, E_GCC, e));
        PUT(at + 72, F2F(G0(float, E_CDMG, e)));
        PUT(at + 76, (int32_t)G0(int, ANM2_FRAME, spr));
        PUT(at + 80, (int32_t)G0(int, E_FRAMECOUNT, e));
        PUT(at + 84, (uint8_t)kind);
        PUT(at + 85, (uint8_t)flags);
        PUT(at + 86, (uint8_t)anim);
        PUT(at + 87, (uint8_t)gbool(FN(E_FLIPX), e));
        PUT(at + 88, champion);
        PUT(at + 92, hpf);
        PUT(at + 96, a);
        PUT(at + 100, b);
        PUT(at + 104, c);
        PUT(at + 108, (int64_t)word);   // Lua's integer: the same 64 bits
        memset(obs_buf + at + 116, 0, 144 - 116);
        PUT(at + 144, price);
        at += LEAN_ENTITY_BYTES;
        count++;
    }
    if (count > 0xffff) return "count";
    PUT(*off, (uint16_t)count);
    *off = at;
    return NULL;
}

// player p's weapon types as bits (bit w: HasWeaponType(w), w = 0 .. 10; the bridge's lean_weapons)
static int obs_weapon_mask(const void *p) {
    int mask = 0;
    for (int w = 0; w <= 10; w++)
        if (FIELD(unsigned char, p, PL_WEAPON_TYPES + w) != 0) mask |= 1 << w;
    return mask;
}


#define OBS_PLAYER_F 39
#define OBS_PLAYER_BYTES (8 * OBS_PLAYER_F)
static void obs_player(const void *p, size_t off) {
    vec2f pos = G0(vec2f, E_POSITION, p), vel = G0(vec2f, E_VELOCITY, p);
    double h = F2D(FIELD(float, p, PL_TEAR_HEIGHT));
    double range = h < 0 ? 260 * h / -23.75 : 260;   // tear_range
    int active = G0(int, P_ACTIVE, p);
    int cooldown = G0(int, P_DMG_COOLDOWN, p);
    double v[OBS_PLAYER_F] = {
        (double)G0(uint32_t, E_INDEX, p), F2D(pos.x), F2D(pos.y), F2D(vel.x), F2D(vel.y), F2D(G0(float, E_SIZE, p)),
        G0(int, P_HEARTS, p), G0(int, P_MAXHEARTS, p), G0(int, P_SOUL, p), G0(int, P_BLACK, p), G0(int, P_BONE, p),
        G0(int, P_ETERNAL, p), G0(int, P_GOLDEN, p), G0(int, P_LIVES, p), G0(int, P_COINS, p), G0(int, P_BOMBS, p),
        G0(int, P_KEYS, p), F2D(FIELD(float, p, PL_DAMAGE)), FIELD(int32_t, p, PL_MAX_FIRE_DELAY),
        F2D(FIELD(float, p, PL_SHOT_SPEED)), range, F2D(FIELD(float, p, PL_MOVE_SPEED)), F2D(FIELD(float, p, PL_LUCK)),
        FIELD(unsigned char, p, PL_CAN_FLY) != 0, active, G0(int, P_CHARGE, p),
        active != 0 && !gbool(FN(P_NEEDS_CHARGE), p), cooldown > 0, gbool(FN(P_CONTROLS), p),
        G0(int, P_HEAD_DIR, p), G0(int, P_FIRE_DIR, p), G0(int, P_MOVE_DIR, p),
        G0(int, ANM2_FRAME, G0(const void *, E_SPRITE, p)), gbool(FN(E_IS_DEAD), p),
        FIELD(int32_t, p, PL_FIRE_DELAY), cooldown, FIELD(int32_t, p, PL_CHARGE), obs_weapon_mask(p),
        G0(int, P_PLAYER_TYPE, p),
    };
    memcpy(obs_buf + off, v, sizeof v);
}

// Lua: charge = abp_player_charge(i): Isaac.GetPlayer(i)'s charge counter (the bridge's lean_charge), nil without it.
static int obs_lua_charge(lua_State *L) {
    const void *p = ((const void *(*)(int))FN(P_GET))((int)LTOINT(L, 1));
    if (!p) {
        LPUSHNIL(L);
        return 1;
    }
    LPUSHINT(L, FIELD(int32_t, p, PL_CHARGE));
    return 1;
}

// Lua: fixed = abp_native_lean(logic_frames, extra_flags) -- header (flags | extra_flags) .. room .. totals .. players
// .. doors .. entities, no lasers; or nil, reason (the Lua code then builds it). extra_flags: 2 terrain block, 8 map
// block (the parts the bridge appends). The bridge does not call it while a player has a cancelled lethal hit.
// The fixed part into obs_buf: NULL and its length in *len, or why the Lua code has to build it (obs_fallbacks counted).
static const char *obs_fixed(long long lf, int extra, size_t *len);

static int obs_lua_lean(lua_State *L) {
    obs_calls++;
    size_t len = 0;
    const char *why = obs_fixed(LTOINT(L, 1), (int)LTOINT(L, 2), &len);
    if (why) return obs_fallback(L, why);
    LPUSHSTR(L, obs_buf, len);
    return 1;
}


static int32_t rw_last = INT32_MIN;
static inline int32_t rw_now(void) {
    uintptr_t g = obs_game();
    return g ? *(volatile int32_t *)(g + GAME_GHG_RESTORES) : 0;
}
static int obs_lua_rewinds(lua_State *L) {
    rw_last = rw_now();
    LPUSHINT(L, rw_last);
    return 1;
}

// (every Lua caller syncs rw_last through abp_native_rewinds before it -- rewind_block in abp_bridge.lua; a new call
//  path that does not hands back here on every call: "rewind count changed" in the fallback reasons, slower, correct)
static const char *obs_fixed(long long lf, int extra, size_t *len) {
    const char *why = NULL;
#define OBS_GIVE_UP(reason) do { why = (reason); goto give_up; } while (0)
    uintptr_t game = obs_game();
    if (rw_now() != rw_last) OBS_GIVE_UP("rewind count changed");
    const void *room = game ? G0(const void *, G_ROOM, (const void *)game) : NULL;
    const void *level = game ? G0(const void *, G_LEVEL, (const void *)game) : NULL;
    const void *player0 = ((const void *(*)(int))FN(P_GET))(0);
    if (!room || !level || !player0) OBS_GIVE_UP("no room or player");
    if (lf < 0 || lf > 0xffffffffLL) OBS_GIVE_UP("logic frames");
    uint32_t n_players = (uint32_t)G0(long, G_NUM_PLAYERS, (const void *)game);
    if (n_players > 255) OBS_GIVE_UP("players");
    int game_frame = G0(int, G_FRAME, (const void *)game);
    if (game_frame < 0) OBS_GIVE_UP("game frame");   // string.pack "I4" refuses it
    // header 16 bytes, room 48, totals 32; the players start at 96 (Isaac.GetPlayer(i)), OBS_PLAYER_BYTES each
    obs_reserve(96 + OBS_PLAYER_BYTES * (size_t)n_players + 8 * 16);
    size_t off = 96;
    for (uint32_t i = 0; i < n_players; i++) {
        const void *p = ((const void *(*)(int))FN(P_GET))((int)i);
        if (!p) OBS_GIVE_UP("player nil");
        obs_player(p, off);
        off += OBS_PLAYER_BYTES;
    }
    // doors (visible ones: not DOOR_HIDDEN)
    int n_doors = 0;
    for (int slot = 0; slot < 8; slot++) {
        const void *d = G1(const void *, R_DOOR, room, slot);
        if (!d || G0(uint32_t, GE_VARIANT, d) == 7) continue;
        vec2f pos = G0(vec2f, GE_POSITION, d);
        int seen = 0;
        const void *behind = G1(const void *, L_ROOM_BY_IDX, level, FIELD(int32_t, d, DOOR_TARGET_INDEX));
        if (behind && FIELD(uint32_t, behind, DESC_VISITED) > 0) seen = gbool(FN(D_CLEAR), behind) ? 3 : 1;
        obs_buf[off] = (uint8_t)slot;
        obs_buf[off + 1] = (uint8_t)gbool(FN(DOOR_OPEN), d);
        obs_buf[off + 2] = (uint8_t)gbool(FN(DOOR_LOCKED), d);
        obs_buf[off + 3] = (uint8_t)seen;
        PUT(off + 4, F2F(pos.x));
        PUT(off + 8, F2F(pos.y));
        PUT(off + 12, FIELD(int32_t, d, DOOR_TARGET_TYPE));
        off += 16;
        n_doors++;
    }
    double monsters_hp = 0, blocking_hp = 0;
    long long blocking_count = 0;
    why = obs_entities((uintptr_t)room, &off, &monsters_hp, &blocking_hp, &blocking_count);
    if (why) goto give_up;
    // header, room, totals
    int clear = gbool(FN(R_CLEAR), room);

    int flags = (clear ? 1 : 0) + (extra & 250) + (gbool(FN(G_PAUSED), (const void *)game) ? 4 : 0);
    PUT(0, (uint32_t)LEAN_MAGIC);
    PUT(4, (uint32_t)lf);
    PUT(8, (uint32_t)game_frame);
    obs_buf[12] = (uint8_t)flags;
    obs_buf[13] = (uint8_t)n_players;
    obs_buf[14] = (uint8_t)n_doors;
    obs_buf[15] = 0;   // lasers: the native path has none
    vec2f tl = G0(vec2f, R_TOPLEFT, room), br = G0(vec2f, R_BOTTOMRIGHT, room);
    int32_t r[8] = {G0(int, R_TYPE, room), G0(int, R_SHAPE, room), G0(int, R_WIDTH, room), G0(int, R_HEIGHT, room),
                    obs_room_index(game), G0(int, L_STAGE, level), G0(int, R_ALIVE, room), G0(int, R_FRAME, room)};
    memcpy(obs_buf + 16, r, sizeof r);
    PUT(48, F2F(tl.x));
    PUT(52, F2F(tl.y));
    PUT(56, F2F(br.x));
    PUT(60, F2F(br.y));
    PUT(64, (double)G0(uint32_t, P_DAMAGE_TAKEN, player0));
    PUT(72, monsters_hp);
    PUT(80, blocking_hp);
    PUT(88, (double)blocking_count);
    *len = off;
    return NULL;
give_up:
    obs_fallbacks++;
    return why;
#undef OBS_GIVE_UP
}

// ---- native step (abp_bridge.lua native_step_obs) ----
// Lua: code, ... = abp_native_step(fd, logic_frames, seq). Builds the fixed part (as abp_native_lean(logic_frames, 0)),
// writes "L <len> step <seq>\n" + payload to the client socket fd (luasocket's, non-blocking; its own buffer is empty),
// then waits for the next command. A step line ("S <repeat> <move> <shoot> <bomb> <item>\n") is consumed and returned:
// 1, repeat, move, shoot, bomb, item. Anything else stays in the socket for luasocket: 2. A malformed step line
// (consumed): 3. Nothing sent because the Lua code has to build the fixed part: 0, why. Socket error or closed: -1, why.
static uint64_t step_calls, step_lines, step_other, step_bad, step_io_errors;
// ABP_STEP_PROF=1 (environment, diagnostic): thread CPU time per part of a native step (getenv("ABP_STEP_PROF") reads
// it): building the fixed part, writing it, waiting for and parsing the next command, and everything between two native
// steps (the frames, the bridge's per-frame callbacks and its per-step Lua).
static int step_prof = -1;
static uint64_t sp_build, sp_send, sp_recv, sp_between, sp_n, sp_last;
static inline uint64_t thread_ns(void) {
    if (step_prof <= 0) return 0;
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int step_wait(int fd, short events) {
    struct pollfd p = {fd, events, 0};
    for (;;) {
        int r = poll(&p, 1, -1);
        if (r >= 0) return 0;
        if (errno != EINTR) return -1;
    }
}

static int step_write_all(int fd, struct iovec *iov, int n) {
    while (n > 0) {
        struct msghdr m;
        memset(&m, 0, sizeof m);
        m.msg_iov = iov;
        m.msg_iovlen = (size_t)n;
        ssize_t w = sendmsg(fd, &m, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            if ((errno == EAGAIN || errno == EWOULDBLOCK) && step_wait(fd, POLLOUT) == 0) continue;
            return -1;
        }
        while (n > 0 && (size_t)w >= iov->iov_len) {
            w -= (ssize_t)iov->iov_len;
            iov++;
            n--;
        }
        if (n > 0) {
            iov->iov_base = (char *)iov->iov_base + w;
            iov->iov_len -= (size_t)w;
        }
    }
    return 0;
}

// Only the bytes of a step line are consumed (never past its newline): luasocket reads every other command itself.
#include "abp_step_line.h"
static int step_read(int fd, long long v[7], const char **why) {
    char line[64];
    size_t have = 0;
    for (;;) {
        char peek[64];
        ssize_t n = recv(fd, peek, sizeof peek, MSG_PEEK);
        if (n == 0) {
            *why = "closed";
            return -1;
        }
        if (n < 0) {
            if (errno == EINTR) continue;
            if ((errno == EAGAIN || errno == EWOULDBLOCK) && step_wait(fd, POLLIN) == 0) continue;
            *why = "recv failed";
            return -1;
        }
        if (have == 0 && peek[0] != 'S') return 2;
        char *nl = memchr(peek, '\n', (size_t)n);
        size_t take = nl ? (size_t)(nl - peek) + 1 : (size_t)n;
        if (have + take >= sizeof line) {
            *why = "step line too long";
            return -1;
        }
        size_t got = 0;
        while (got < take) {
            ssize_t r = recv(fd, line + have + got, take - got, 0);
            if (r > 0) {
                got += (size_t)r;
            } else if (r < 0 && errno == EINTR) {
                continue;
            } else {
                *why = "recv failed";
                return -1;
            }
        }
        have += take;
        if (nl) break;
        if (step_wait(fd, POLLIN) != 0) {
            *why = "poll failed";
            return -1;
        }
    }
    line[have - 1] = 0;
    // the numbers as the bridge's Lua parse reads them (abp_step_line.h: the 6th and 7th optional, 0 when absent)
    return abp_step_line_parse(line, v);
}

// (G) the native visible block (vis_build, below): the state the native step reads
static int vis_ready = -1;       // -1 not checked, 0 refused, 1 ready
static uint64_t vis_calls, vis_fallbacks;
static char *vis_buf;
static size_t vis_len;
static const char *vis_build(void);

static int obs_lua_step(lua_State *L) {
    if (step_prof < 0) {
        const char *e = real_getenv ? real_getenv("ABP_STEP_PROF") : NULL;
        step_prof = e && atoi(e) > 0;
    }
    uint64_t p0 = thread_ns();
    if (step_prof && sp_last && LTOBOOL(L, 4)) {   // 4th argument: the step before was a native one too
        sp_between += p0 - sp_last;
        sp_n++;
    }
    step_calls++;
    obs_calls++;
    int fd = (int)LTOINT(L, 1);
    long long lf = LTOINT(L, 2), seq = LTOINT(L, 3);

    int vis = vis_ready == 1 && LTOBOOL(L, 5);
    if (vis) {
        const char *vwhy = vis_build();
        if (vwhy) {
            vis_fallbacks++;
            LPUSHINT(L, 0);
            LPUSHSTR(L, vwhy, strlen(vwhy));
            return 2;
        }
        vis_calls++;
    }
    size_t len = 0;
    const char *why = obs_fixed(lf, vis ? 32 : 0, &len);
    if (why) {
        LPUSHINT(L, 0);
        LPUSHSTR(L, why, strlen(why));
        return 2;
    }
    char head[64];
    int hn = snprintf(head, sizeof head, "L %zu step %lld\n", len + (vis ? vis_len : 0), seq);
    struct iovec iov[3] = {{head, (size_t)hn}, {obs_buf, len}, {vis_buf, vis ? vis_len : 0}};
    uint64_t p1 = thread_ns();
    int wrote = step_write_all(fd, iov, vis ? 3 : 2);
    uint64_t p2 = thread_ns();
    if (wrote != 0) {
        step_io_errors++;
        LPUSHINT(L, -1);
        LPUSHSTR(L, "send failed", 11);
        return 2;
    }
    long long v[7];
    const char *err = "";
    int r = step_read(fd, v, &err);
    if (step_prof) {
        uint64_t p3 = thread_ns();
        sp_build += p1 - p0;
        sp_send += p2 - p1;
        sp_recv += p3 - p2;
        sp_last = p3;
    }
    if (r == 1) {
        step_lines++;
        LPUSHINT(L, 1);
        for (int i = 0; i < 7; i++) LPUSHINT(L, v[i]);
        return 8;
    }
    if (r == 2 || r == 3) {
        if (r == 2) step_other++; else step_bad++;
        LPUSHINT(L, r);
        return 1;
    }
    step_io_errors++;
    LPUSHINT(L, -1);
    LPUSHSTR(L, err, strlen(err));
    return 2;
}


#define VIS_FUNC_LIST(X) \
    X(V_NUM_HELD, 0x65cc20, "_ZNK13Entity_Player18NumCollectibleHeldE16eCollectibleType") \
    X(V_HAS_COLL, 0x656020, "_ZNK13Entity_Player14HasCollectibleE16eCollectibleType") \
    X(V_BATTERY, 0x781770, "_ZNK13Entity_Player16GetBatteryChargeEv") \
    X(V_MAX_TRINKETS, 0x655c90, "_ZNK13Entity_Player14GetMaxTrinketsEv") \
    X(V_TRINKET, 0x657d40, "_ZNK13Entity_Player10GetTrinketEj") \
    X(V_MAX_POCKET, 0x658df0, "_ZNK13Entity_Player16GetMaxPoketItemsEv") \
    X(V_PILL, 0x657c10, "_ZNK13Entity_Player7GetPillEi") \
    X(V_CARD, 0x657bf0, "_ZNK13Entity_Player7GetCardEi") \
    X(V_CTRL, 0x781970, "_ZNK13Entity_Player18GetControllerIndexEv") \
    X(V_ITEMCONFIG, 0x746680, "_ZN9LuaEngine18lua_get_itemconfigEv") \
    X(V_IC_COLL, 0x7207d0, "_ZNK10ItemConfig14GetCollectibleEi") \
    X(V_IC_COLLS, 0x780590, "_ZNK10ItemConfig15GetCollectiblesEv") \
    X(V_ITEMPOOL, 0x781f00, "_ZN4Game11GetItemPoolEv") \
    X(V_PILL_ID, 0x7815b0, "_ZNK8ItemPool16IsPillIdentifiedE10ePillColor") \
    X(V_PILL_EFFECT, 0x728920, "_ZN8ItemPool13GetPillEffectE10ePillColor") \
    X(V_CURSES, 0x732540, "_ZNK5Level9GetCursesEv")
#define VIS_ENUM(id, va, name) VF_##id,
enum { VIS_FUNC_LIST(VIS_ENUM) VF_COUNT };
#define VIS_ENTRY(id, va, name) [VF_##id] = {(uintptr_t)va, name},
static const struct { uintptr_t va; const char *name; } VIS_FUNCS[VF_COUNT] = { VIS_FUNC_LIST(VIS_ENTRY) };
#define VFN(id) ((void *)VIS_FUNCS[VF_##id].va)
#define PL_SECONDARY 0x38e8      // Entity_Player: ActiveItemDesc SecondaryActiveItem (Item, Charge, BatteryCharge: ints)
#define IC_MAX_CHARGES 0x44      // ItemConfig::Item: int MaxCharges
static char vis_refusal[160];
static size_t vis_cap;

static int vis_check(void) {
    for (int i = 0; i < VF_COUNT; i++) {
        Dl_info info;
        if (!dladdr((void *)VIS_FUNCS[i].va, &info) || (uintptr_t)info.dli_saddr != VIS_FUNCS[i].va || !info.dli_sname ||
            strcmp(info.dli_sname, VIS_FUNCS[i].name) != 0) {
            snprintf(vis_refusal, sizeof vis_refusal, "%s not at 0x%lx", VIS_FUNCS[i].name, (unsigned long)VIS_FUNCS[i].va);
            return 0;
        }
    }
    return 1;
}

static void vis_put(const char *t, size_t n) {
    if (vis_len + n + 1 > vis_cap) {
        size_t cap = vis_cap ? vis_cap : 4096;
        while (cap < vis_len + n + 1) cap *= 2;
        char *b = realloc(vis_buf, cap);
        if (!b) abort();
        vis_buf = b;
        vis_cap = cap;
    }
    memcpy(vis_buf + vis_len, t, n);
    vis_len += n;
}
static void vis_str(const char *t) { vis_put(t, strlen(t)); }
static void vis_int(long long v) { char t[24]; int n = snprintf(t, sizeof t, "%lld", v); vis_put(t, (size_t)n); }
static void vis_ints(const long long *v, int n) {   // "[a,b,...]"
    vis_put("[", 1);
    for (int k = 0; k < n; k++) {
        if (k) vis_put(",", 1);
        vis_int(v[k]);
    }
    vis_put("]", 1);
}

// The block into vis_buf[0 .. vis_len): 4 length bytes, then the JSON text. NULL, or why the Lua code builds it.
static const char *vis_build(void) {
    static const char *const ANIMS[14] = {"WalkDown", "WalkUp", "WalkLeft", "WalkRight", "HeadDown", "HeadUp", "HeadLeft",
                                          "HeadRight", "Hit", "Death", "Appear", "TeleportUp", "TeleportDown", "Trapdoor"};
    uintptr_t game = obs_game();
    const void *level = game ? G0(const void *, G_LEVEL, (const void *)game) : NULL;
    if (!level) return "no game or level";
    const void *config = ((const void *(*)(void))VFN(V_ITEMCONFIG))();
    const void *pool = ((const void *(*)(const void *))VFN(V_ITEMPOOL))((const void *)game);
    if (!config || !pool) return "no item config or pool";
    const void *colls = ((const void *(*)(const void *))VFN(V_IC_COLLS))(config);   // (std::vector<Item *>)
    long size = (long)((*(const char *const *)((const char *)colls + 8) - *(const char *const *)colls) / (ptrdiff_t)sizeof(void *));
    int n_players = (int)G0(long, G_NUM_PLAYERS, (const void *)game);
    // three parts, as the Lua code appends them per player: bodies, inventory, slots
    static char *parts[3];
    static size_t pcap[3], plen[3];
    plen[0] = plen[1] = plen[2] = 0;
#define PART_PUT(k, t, n) do { \
        size_t n_ = (n); \
        if (plen[k] + n_ + 1 > pcap[k]) { \
            size_t c_ = pcap[k] ? pcap[k] : 1024; \
            while (c_ < plen[k] + n_ + 1) { c_ *= 2; } \
            char *b_ = realloc(parts[k], c_); \
            if (!b_) abort(); \
            parts[k] = b_; \
            pcap[k] = c_; \
        } \
        memcpy(parts[k] + plen[k], (t), n_); \
        plen[k] += n_; \
    } while (0)
    vis_len = 0;
    for (int i = 0; i < n_players; i++) {
        const void *p = ((const void *(*)(int))FN(P_GET))(i);
        if (!p) return "no player";
        const void *sprite = G0(const void *, E_SPRITE, p);
        int animation = 0;
        for (int k = 0; k < 14 && sprite; k++) {
            if (((char (*)(const void *, const char *))FN(ANM2_PLAYING))(sprite, ANIMS[k]) ||
                ((char (*)(const void *, const char *))FN(ANM2_FINISHED))(sprite, ANIMS[k])) {
                animation = k + 1;
                break;
            }
        }
        unsigned controller = ((unsigned (*)(const void *))VFN(V_CTRL))(p);
        char t[160];
        int n = snprintf(t, sizeof t, "%s{\"controller\":%u,\"controller_known\":1,\"animation\":%d,\"animation_known\":%d}",
                         plen[0] ? "," : "", controller, animation, animation != 0 ? 1 : 0);
        PART_PUT(0, t, (size_t)n);
        for (long id = 1; id <= size - 1; id++) {
            int count = ((int (*)(const void *, int))VFN(V_NUM_HELD))(p, (int)id);
            if (count > 0) {
                n = snprintf(t, sizeof t, "%s[%d,%ld,%d,1]", plen[1] ? "," : "", i, id, count);
                PART_PUT(1, t, (size_t)n);
            }
        }
        vis_len = 0;   // (vis_buf: this player's slot records, then copied into parts[2])
        int active = G0(int, P_ACTIVE, p), charge = G0(int, P_CHARGE, p);
        const void *ac = active != 0 ? ((const void *(*)(const void *, int))VFN(V_IC_COLL))(config, active) : NULL;
        int maxcharge = ac ? FIELD(int32_t, ac, IC_MAX_CHARGES) : 0;
        long long r0[13] = {i, 1, 0, active, active != 0, 1, charge, maxcharge, 1, 1, 1, 0,
                            ((int (*)(const void *))VFN(V_BATTERY))(p)};
        vis_ints(r0, 13);
        const char *sec = (const char *)p + PL_SECONDARY;
        int has534 = ((char (*)(const void *, int))VFN(V_HAS_COLL))(p, 534) != 0;   // (Schoolbag)
        int sid = *(const int32_t *)sec;
        if (has534 || sid != 0) {
            const void *desc = sid != 0 ? ((const void *(*)(const void *, int))VFN(V_IC_COLL))(config, sid) : NULL;
            long long r1[13] = {i, 1, 1, sid, sid != 0, 0, *(const int32_t *)(sec + 4), desc ? FIELD(int32_t, desc, IC_MAX_CHARGES) : 0,
                                1, 1, 1, 0, *(const int32_t *)(sec + 8)};
            vis_put(",", 1);
            vis_ints(r1, 13);
        }
        int max_tr = ((int (*)(const void *))VFN(V_MAX_TRINKETS))(p);
        for (int slot = 0; slot <= max_tr - 1; slot++) {
            int id = ((int (*)(const void *, unsigned))VFN(V_TRINKET))(p, (unsigned)slot);
            long long r2[13] = {i, 2, slot, id, id != 0, 0, 0, 0, 1, 1, 0, 0, 0};
            vis_put(",", 1);
            vis_ints(r2, 13);
        }
        int max_pk = ((int (*)(const void *))VFN(V_MAX_POCKET))(p);
        for (int slot = 0; slot <= max_pk - 1; slot++) {
            int pill = ((int (*)(const void *, int))VFN(V_PILL))(p, slot), card = ((int (*)(const void *, int))VFN(V_CARD))(p, slot);
            int identified = pill != 0 && ((char (*)(const void *, int))VFN(V_PILL_ID))(pool, pill) != 0;
            int effect = identified ? ((int (*)(const void *, int))VFN(V_PILL_EFFECT))(pool, pill) + 1 : 0;
            long long r3[13] = {i, card != 0 ? 4 : 3, slot, card != 0 ? card : effect, (pill != 0 || card != 0), slot == 0,
                                0, 0, (pill == 0 || identified), 1, 0, pill, 0};
            vis_put(",", 1);
            vis_ints(r3, 13);
        }
        if (plen[2]) PART_PUT(2, ",", 1);
        PART_PUT(2, vis_buf, vis_len);
    }
    long curses = (long)((unsigned (*)(const void *))VFN(V_CURSES))(level);
    long stage = (long)G0(int, L_STAGE, level);
    vis_len = 0;
    vis_put("\0\0\0\0", 4);
    vis_str("{\"schema\":\"isaac-visible-prlmens-g-v2\",\"bodies\":[");
    vis_put(parts[0] ? parts[0] : "", plen[0]);
    vis_str("],\"inventory\":[");
    vis_put(parts[1] ? parts[1] : "", plen[1]);
    vis_str("],\"slots\":[");
    vis_put(parts[2] ? parts[2] : "", plen[2]);
    vis_str("],\"curses\":");
    vis_int(curses);
    vis_str(",\"stage\":");
    vis_int(stage);
    vis_str(",\"capabilities\":1}");
    uint32_t body = (uint32_t)(vis_len - 4);
    memcpy(vis_buf, &body, 4);
#undef PART_PUT
    return NULL;
}

static int vis_lua(lua_State *L) {
    vis_calls++;
    const char *why = vis_build();
    if (why) {
        vis_fallbacks++;
        LPUSHNIL(L);
        LPUSHSTR(L, why, strlen(why));
        return 2;
    }
    LPUSHSTR(L, vis_buf, vis_len);
    return 1;
}

// Lua: abp_pu_arm(n): the next n MC_POST_UPDATE calls are answered by pu_gate (0 disarms); abp_pu_take() -> how many
// were answered since the last take (the bridge adds them to its frame count and its step's frames left).
static int obs_lua_pu_arm(lua_State *L) {
    long long n = LTOINT(L, 1);
    pu_skip = n > 0 ? (long)n : 0;
    pu_arms += n > 0;
    return 0;
}

static int obs_lua_pu_take(lua_State *L) {
    long k = pu_skipped;
    pu_skipped = 0;
    LPUSHINT(L, k);
    return 1;
}


#include "abp_v3_native.c"

static char *obs_init(void) {
    if (obs_ready < 0) obs_ready = obs_check();
    if (!obs_ready) return NULL;
    uintptr_t engine = *(volatile uintptr_t *)G_LUAENGINE;
    lua_State *L = engine ? *(lua_State **)engine : NULL;
    if (!L) return NULL;
    ((void (*)(lua_State *, lua_cfn, int))FN(PUSHCCLOSURE))(L, obs_lua_lean, 0);
    ((void (*)(lua_State *, const char *))FN(SETGLOBAL))(L, "abp_native_lean");
    ((void (*)(lua_State *, lua_cfn, int))FN(PUSHCCLOSURE))(L, obs_lua_terrain, 0);
    ((void (*)(lua_State *, const char *))FN(SETGLOBAL))(L, "abp_native_terrain");
    ((void (*)(lua_State *, lua_cfn, int))FN(PUSHCCLOSURE))(L, obs_lua_step, 0);
    ((void (*)(lua_State *, const char *))FN(SETGLOBAL))(L, "abp_native_step");
    ((void (*)(lua_State *, lua_cfn, int))FN(PUSHCCLOSURE))(L, obs_lua_tkey, 0);
    ((void (*)(lua_State *, const char *))FN(SETGLOBAL))(L, "abp_native_terrain_key");
    ((void (*)(lua_State *, lua_cfn, int))FN(PUSHCCLOSURE))(L, obs_lua_charge, 0);
    ((void (*)(lua_State *, const char *))FN(SETGLOBAL))(L, "abp_player_charge");

    ((void (*)(lua_State *, lua_cfn, int))FN(PUSHCCLOSURE))(L, obs_lua_rewinds, 0);
    ((void (*)(lua_State *, const char *))FN(SETGLOBAL))(L, "abp_native_rewinds");

    LPUSHINT(L, OBS_PLAYER_F);
    ((void (*)(lua_State *, const char *))FN(SETGLOBAL))(L, "abp_native_player_f");

    LPUSHINT(L, LEAN_ENTITY_BYTES);
    ((void (*)(lua_State *, const char *))FN(SETGLOBAL))(L, "abp_native_entity_bytes");

    if (v3_ready < 0) v3_ready = v3_check();
    if (v3_ready == 1) {
        ((void (*)(lua_State *, lua_cfn, int))FN(PUSHCCLOSURE))(L, v3_lua, 0);
        ((void (*)(lua_State *, const char *))FN(SETGLOBAL))(L, "abp_native_v3");
    }

    if (vis_ready < 0) vis_ready = vis_check();
    if (vis_ready == 1) {
        ((void (*)(lua_State *, lua_cfn, int))FN(PUSHCCLOSURE))(L, vis_lua, 0);
        ((void (*)(lua_State *, const char *))FN(SETGLOBAL))(L, "abp_native_visible");
    }
    if (pu_patched) {
        ((void (*)(lua_State *, lua_cfn, int))FN(PUSHCCLOSURE))(L, obs_lua_pu_arm, 0);
        ((void (*)(lua_State *, const char *))FN(SETGLOBAL))(L, "abp_pu_arm");
        ((void (*)(lua_State *, lua_cfn, int))FN(PUSHCCLOSURE))(L, obs_lua_pu_take, 0);
        ((void (*)(lua_State *, const char *))FN(SETGLOBAL))(L, "abp_pu_take");
    }
    return getenv_ok;
}
