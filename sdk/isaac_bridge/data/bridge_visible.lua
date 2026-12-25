local function lean_handles()
	local game = Game()
	return game, game:GetRoom(), game:GetLevel(), Isaac.GetPlayer(0)
end


local V3_DECORATIVE_SPEC = {
	[2] = "BLOOD_EXPLOSION: the splash of a death: drawn after the kill, no collision, no damage",
	[3] = "FLY_EXPLOSION: the splash of a fly dying: after the kill, no collision, no damage",
	[4] = "ROCK_PARTICLE: debris of a broken rock: the rock cell is in the room canvas",
	[5] = "BLOOD_PARTICLE: blood debris of a hit: no collision, no damage",
	[7] = "BLOOD_SPLAT: a blood stain on the floor: no collision, no damage",
	[11] = "BULLET_POOF: the poof of a projectile ending: the projectile itself was sent",
	[12] = "TEAR_POOF_A: the poof of a tear ending: the tear itself was sent",
	[13] = "TEAR_POOF_B: the poof of a tear ending: the tear itself was sent",
	[14] = "CROSS_POOF: a poof animation: no collision, no damage",
	[15] = "POOF01: a poof animation (spawn / death): no collision, no damage",
	[16] = "POOF02: a poof animation (spawn / death): no collision, no damage",
	[17] = "POOF04: a poof animation (spawn / death): no collision, no damage",
	[18] = "BOMB_CRATER: the scorch mark a bomb leaves: no collision, no damage",
	[21] = "TINY_BUG: ambient critter: no collision, no damage",
	[27] = "WOOD_PARTICLE: debris of a broken object: no collision, no damage",
	[33] = "TINY_FLY: ambient critter: no collision, no damage",
	[35] = "TOOTH_PARTICLE: debris of a hit: no collision, no damage",
	[38] = "SPIDER_EXPLOSION: the splash of a spider dying: after the kill, no collision",
	[41] = "WATER_DROPLET: a drop falling from the ceiling (V1: above the grid): no collision, no damage",
	[43] = "POOP_EXPLOSION: debris of a broken poop: the poop cell is in the room canvas",
	[50] = "LASER_IMPACT: the flash where a laser hits: the laser itself (and its end point) was sent",
	[58] = "POOP_PARTICLE: debris of a broken poop: no collision, no damage",
	[62] = "ROCK_EXPLOSION: the burst of a broken rock: the rock cell is in the room canvas",
	[63] = "WORM: ambient critter: no collision, no damage",
	[64] = "BEETLE: ambient critter: no collision, no damage",
	[66] = "EMBER_PARTICLE: sparks of a fire place: the fire itself (an entity) was sent",
	[68] = "WALL_BUG: ambient critter on the walls: no collision, no damage",
	[69] = "BUTTERFLY: ambient critter: no collision, no damage",
	[70] = "BLOOD_DROP: a blood drop of a hit: no collision, no damage",
	[75] = "BAR_PARTICLE: debris particles: no collision, no damage",
	[77] = "LARGE_BLOOD_EXPLOSION: the splash of a big death: after the kill, no collision",
	[79] = "TEAR_POOF_SMALL: the poof of a tear ending: the tear itself was sent",
	[80] = "TEAR_POOF_VERYSMALL: the poof of a tear ending: the tear itself was sent",
	[85] = "DIAMOND_PARTICLE: debris particles: no collision, no damage",
	[86] = "NAIL_PARTICLE: debris particles: no collision, no damage",
	[87] = "FALLING_EMBER: ambient embers: no collision, no damage",
	[88] = "DARK_BALL_SMOKE_PARTICLE: smoke particles of a projectile: the projectile itself was sent",
	[95] = "GOLD_PARTICLE: sparkle particles: no collision, no damage",
	[98] = "COIN_PARTICLE: sparkle of a coin: the coin itself (a pickup) was sent",
	[99] = "WATER_SPLASH: a splash in water: no collision, no damage",
	[114] = "FORGOTTEN_CHAIN: the chain drawn between the Soul and the Forgotten body: both ends (the controlled body and the familiar 3.900) are sent; 9 segments, no new information (the coordinator, 2026-11-17)",
	[130] = "LEECH_EXPLOSION: Rep: the splash of a leech dying: after the kill, no collision",
	[131] = "MAGGOT_EXPLOSION: Rep: the splash of a maggot dying: after the kill, no collision",
	[132] = "BIG_SPLASH: Rep: a splash in water: no collision, no damage",
	[133] = "WATER_RIPPLE: Rep: a ripple in water: no collision, no damage",
	[135] = "RAIN_DROP: Rep: a rain drop: no collision, no damage",
	[140] = "BACKDROP_DECORATION: Rep: backdrop decoration: no collision, no damage",
	[145] = "ROCK_POOF: Rep: the poof of a broken rock: the rock cell is in the room canvas",
}
local V3_DECORATIVE = {}
for v, _ in pairs(V3_DECORATIVE_SPEC) do V3_DECORATIVE[v] = true end
V3_DECORATIVE_LIST = V3_DECORATIVE
-- The argument ranges of every indexed engine call of this block on AB+ (schema_v3.ABP_RANGES, the same values; a
-- test compares them and checks that no loop bound here is a bare number). An index past a getter's own table reads
-- other fields (HasWeaponType: no bounds check, golden7 / golden8), so every loop takes its bound from here.
local V3_ABP = { weapon_type_max = 10, heart_slots = 24, door_slots = 8, collectibles = 553, pills = 14,
	pocket_slots = 2, trinket_slots = 2, grid_cells = 448 }
V3_ABP_RANGES = V3_ABP
local V3_BODY_ANIMS = { "WalkDown", "WalkUp", "WalkLeft", "WalkRight", "HeadDown", "HeadUp", "HeadLeft", "HeadRight",
	"Hit", "Death", "Appear", "TeleportUp", "TeleportDown", "Trapdoor" }

local function v3_words(value, n)
	local out = {}
	local v = math.tointeger(value) or 0
	for k = 0, n - 1 do out[k + 1] = (v >> (16 * k)) & 0xffff end
	return out
end

local function v3_try(f, default)
	local ok, v = pcall(f)
	if ok and v ~= nil then return v end
	return default
end

local function v3_body(p, index, role, n_players, cfg_players)
	local pos, vel = p.Position, p.Velocity
	local spr = p:GetSprite()
	local animation = 0
	for k, name in ipairs(V3_BODY_ANIMS) do
		if spr:IsPlaying(name) or spr:IsFinished(name) then animation = k; break end
	end
	local controller = p.ControllerIndex
	local bone_bits, weapon_bits = 0, 0
	-- IsBoneHeart(i) over the heart slots only, (max + soul + 1) // 2 + bones (the engine's own limit, 0x667400; its
	-- mask is a 32-bit field read as bit i & 31, so no bit past the slots is read)
	local slots = math.min(V3_ABP.heart_slots, (p:GetMaxHearts() + p:GetSoulHearts() + 1) // 2 + p:GetBoneHearts())
	for i = 0, slots - 1 do
		if v3_try(function() return p:IsBoneHeart(i) end, false) then bone_bits = bone_bits | (1 << i) end
	end
	-- HasWeaponType only over AB+'s WeaponType 0..10 (no bounds check: an id past it reads other fields -- the
	-- Forgotten sub-player's bit 11 differed between two runs of the same state, golden7 / golden8); bits above 0
	for i = 0, V3_ABP.weapon_type_max do
		if v3_try(function() return p:HasWeaponType(i) end, false) then weapon_bits = weapon_bits | (1 << i) end
	end
	-- the black-heart mask over the soul-heart slots only, (soul + 1) // 2 (a bit per full soul heart)
	local black = p:GetBlackHearts() & ((1 << math.min(V3_ABP.heart_slots, (p:GetSoulHearts() + 1) // 2)) - 1)
	local charge, charge_known = 0, 0
	if index ~= nil and type(abp_player_charge) == "function" then charge, charge_known = abp_player_charge(index) or 0, 1 end
	-- (no Entity.Index: on AB+ a player's Index is not reproducible -- 4294967295 / 1172069600 for the same state,
	-- golden7 / golden7b; InitSeed identifies the body)
	return { init_seed = p.InitSeed, x = pos.X, y = pos.Y, vx = vel.X, vy = vel.Y, size = p.Size,
		hearts = p:GetHearts(), max_hearts = p:GetMaxHearts(), soul = p:GetSoulHearts(), bone = p:GetBoneHearts(),
		eternal = p:GetEternalHearts(), golden = p:GetGoldenHearts(), broken = 0, rotten = 0,
		extra_lives = p:GetExtraLives(), coins = p:GetNumCoins(), bombs = p:GetNumBombs(), keys = p:GetNumKeys(),
		giga_bombs = 0, golden_bomb = 0, golden_key = 0, poop_mana = 0, soul_charge = 0, blood_charge = 0,
		damage = p.Damage, max_fire_delay = p.MaxFireDelay, shot_speed = p.ShotSpeed, range = tear_range(p),
		move_speed = p.MoveSpeed, luck = p.Luck, can_fly = B(p.CanFly), invulnerable = B(p:GetDamageCooldown() > 0),
		controls = B(p.ControlsEnabled), dead = B(p:IsDead() or state.lethal[p.Index] == true),
		head_dir = p:GetHeadDirection(), fire_dir = p:GetFireDirection(), move_dir = p:GetMovementDirection(),
		sprite_frame = spr:GetFrame(), weapon_charge = charge, weapon_charge_known = charge_known,
		ptype = p:GetPlayerType(), role = role, controller = controller or -1, controller_known = controller ~= nil and 1 or 0,
		animation = animation, animation_known = animation ~= 0 and 1 or 0, black = black,
		bone_bits = bone_bits, weapon_bits = weapon_bits, bone_slots_known = 1 }
end

local function v3_bodies(game)

	local bodies, players, seen = {}, {}, {}

	local in_room = {}
	for _, e in ipairs(Isaac.GetRoomEntities()) do if e.Type == 1 then in_room[e.InitSeed] = true end end
	local n = game:GetNumPlayers()
	for i = 0, n - 1 do
		local p = Isaac.GetPlayer(i)
		if not seen[p.InitSeed] then
			seen[p.InitSeed] = #bodies + 1
			bodies[#bodies + 1] = v3_body(p, i, 1)
			bodies[#bodies].position_known = in_room[p.InitSeed] and 1 or 0
			players[#players + 1] = p
		end
		local sub = v3_try(function() return p:GetSubPlayer() end, nil)   -- (the Forgotten / the Soul; linked both ways)
		if sub ~= nil and not seen[sub.InitSeed] then
			seen[sub.InitSeed] = #bodies + 1
			bodies[#bodies + 1] = v3_body(sub, nil, 3)
			bodies[#bodies].position_known = in_room[sub.InitSeed] and 1 or 0
			players[#players + 1] = sub
			local main = seen[p.InitSeed]
			bodies[#bodies].linked = main
			if main then bodies[main].linked = #bodies end
		end
	end
	return bodies, players
end

local function v3_entities(room, curses)
	local ents = {}
	for _, e in ipairs(Isaac.GetRoomEntities()) do
		local t = e.Type

		if t ~= 1 and e.Visible and not (t == 1000 and V3_DECORATIVE[e.Variant] and e.CollisionDamage == 0 and
				e.EntityCollisionClass == 0) then
			local npc = t >= 10 and t < 1000 and e:ToNPC() or nil
			local kind = 0
			local rec = { type = t, variant = e.Variant, subtype = e.SubType, x = e.Position.X, y = e.Position.Y,
				vx = e.Velocity.X, vy = e.Velocity.Y, size = e.Size, size_mx = e.SizeMulti.X, size_my = e.SizeMulti.Y,
				coll = e.EntityCollisionClass, gcoll = e.GridCollisionClass, cdmg = e.CollisionDamage,
				sprite_frame = e:GetSprite():GetFrame(), age = e.FrameCount, flip_x = B(e.FlipX),
				identity_known = 1, npc_flags = 0, champion = 0, boss_hp = 0, height = 0, fall = 0, scale = 0,
				l_cos = 0, l_sin = 0, l_len = 0, l_ex = 0, l_ey = 0, l_radius = 0, l_circle = 0, price = 0,
				tear = { 0, 0, 0, 0 }, proj = { 0, 0, 0, 0 }, flags_known = 4,
				eflags = v3_words(v3_try(function() return e:GetEntityFlags() end, 0), 4) }
			local spr = e:GetSprite()
			local anim, names = 0, ANIMATIONS[t]
			if names then
				for k = 1, #names do
					if spr:IsPlaying(names[k]) or spr:IsFinished(names[k]) then anim = k; break end
				end
			end
			rec.anim = anim
			if t == 2 then
				local x = e:ToTear()
				kind, rec.height, rec.fall, rec.scale = 1, x.Height, x.FallingSpeed, x.Scale
				rec.tear, rec.flags_known = v3_words(x.TearFlags, 4), 4 | 1
			elseif t == 9 then
				local x = e:ToProjectile()
				kind, rec.height, rec.fall, rec.scale = 2, x.Height, x.FallingSpeed, x.Scale
				rec.proj, rec.flags_known = v3_words(x.ProjectileFlags, 4), 4 | 2
			elseif t == 7 then
				kind = 3
				local l = laser_record(e)
				local rad = math.rad(l.angle)
				rec.l_cos, rec.l_sin, rec.l_len, rec.l_radius = math.cos(rad), math.sin(rad), l.length, l.radius
				if l.circle then rec.l_circle, rec.l_ex, rec.l_ey = 1, e.Position.X, e.Position.Y
				else rec.l_ex, rec.l_ey = l["end"][1], l["end"][2] end
				rec.tear = v3_words(v3_try(function() return e:ToLaser().TearFlags end, 0), 4)
				rec.flags_known = 4 | 1
			elseif t == TYPE_BOMB then
				kind = 4

				local ok, f = pcall(function() return e:ToBomb().Flags end)
				if ok and f ~= nil then rec.tear, rec.flags_known = v3_words(f, 4), 4 | 1 end
			elseif t == 5 then
				kind = 5
				local pk = e:ToPickup()
				rec.price = pk and math.tointeger(pk.Price) or 0
				if (curses & 64) ~= 0 and e.Variant == 100 then rec.subtype, rec.identity_known = 0, 0 end
			elseif t == 8 then
				kind = 7
				local ok, f = pcall(function() return e:ToKnife().TearFlags end)   -- (as bombs)
				if ok and f ~= nil then rec.tear, rec.flags_known = v3_words(f, 4), 4 | 1 end
			elseif t == 3 then
				kind = 8
			elseif t == 1000 then
				kind = 9
			elseif npc then
				kind = 6
				local f = 0
				if e:IsEnemy() then f = f + 1 end
				if e:IsVulnerableEnemy() then f = f + 2 end
				if e:IsBoss() then
					f = f + 4
					if e.MaxHitPoints > 0 then rec.boss_hp = e.HitPoints / e.MaxHitPoints end
				end
				if e:CanShutDoors() and not e:IsDead() then f = f + 8 end
				rec.npc_flags = f
				rec.champion = npc:GetChampionColorIdx() + 2
			end
			rec.kind = kind
			ents[#ents + 1] = rec
		end
	end
	return ents
end

local function v3_cells(room, level)
	local cells = {}
	local hazards = {}
	for _, e in ipairs(Isaac.GetRoomEntities()) do
		if e.Visible and e.Type == 1000 and e.CollisionDamage > 0 then   -- (a decorative effect has none)
			hazards[#hazards + 1] = e
		end
	end
	for i = 0, math.min(room:GetGridSize(), V3_ABP.grid_cells) - 1 do   -- (GetGridCollision has no upper bound check)
		local pos = room:GetGridPosition(i)
		local collision = room:GetGridCollision(i)
		local g = room:GetGridEntity(i)
		local gt, gv, gs = 0, 0, 0
		if g then
			gt = g:GetType()
			if gt == GridEntityType.GRID_DOOR and g:GetVariant() == DOOR_HIDDEN then gt = GridEntityType.GRID_WALL
			elseif gt ~= GridEntityType.GRID_NULL and gt ~= GridEntityType.GRID_DECORATION then gv, gs = g:GetVariant(), g.State
			else gt = 0 end
		end
		local pit = collision == GridCollisionClass.COLLISION_PIT
		local solid = collision ~= GridCollisionClass.COLLISION_NONE and not pit
		local destructible = solid and g ~= nil and (g:ToRock() ~= nil or g:ToPoop() ~= nil or g:ToTNT() ~= nil)
		local hazard = gt == GridEntityType.GRID_SPIKES or gt == GridEntityType.GRID_SPIKES_ONOFF
		for _, e in ipairs(hazards) do
			if pos:Distance(e.Position) <= e.Size + 28.3 then hazard = true end
		end
		cells[i + 1] = { B(room:IsPositionInRoom(pos, 0)), collision, B(solid), B(pit), B(destructible), B(hazard),
			gt, gv, gs }
	end
	local doors = {}
	for slot = 0, V3_ABP.door_slots - 1 do
		local d = room:GetDoor(slot)
		if d and visible_door(d) then
			local visited, clear = 0, 0
			pcall(function()
				local behind = level:GetRoomByIdx(d.TargetRoomIndex)
				if behind.VisitedCount > 0 then visited = 1; clear = behind.Clear and 1 or 0 end
			end)
			doors[#doors + 1] = { slot = slot, x = d.Position.X, y = d.Position.Y, open = B(d:IsOpen()),
				locked = B(d:IsLocked()), target = math.tointeger(d.TargetRoomType) or 0, visited = visited, clear = clear,
				variant = d:GetVariant(), state = d.State }
		end
	end
	return cells, doors
end

local function v3_map(level, here)
	local out = {}
	if (level:GetCurses() & 4) ~= 0 then return out end   -- Curse of the Lost: no map
	local rooms = level:GetRooms()
	for i = 0, rooms.Size - 1 do
		local r = rooms:Get(i)
		local display, gi = r.DisplayFlags, r.GridIndex
		if display ~= 0 and gi >= 0 and gi < 169 then
			local d = r.Data
			local visited = r.VisitedCount > 0
			local known = visited or (display & 4) ~= 0
			out[#out + 1] = { gi, d.Shape, known and d.Type or 0, B(visited), B(visited and r.Clear),
				B(r.SafeGridIndex == here), ABP_GYM_FULL and B((display & 4) ~= 0) or nil }
		end
	end
	return out
end

local function v3_items(players)
	local game, config = Game(), Isaac.GetItemConfig()
	local pool = game:GetItemPool()
	local inventory, slots = {}, {}
	for b, p in ipairs(players) do
		local owner = b - 1
		do
			-- (GetCollectibleNum reads the player's count table at id without a check: ids below NUM_COLLECTIBLES only)
			local ncoll = math.min(config:GetCollectibles().Size, V3_ABP.collectibles)
			for id = 1, ncoll - 1 do
				local count = p:GetCollectibleNum(id)
				if count > 0 then inventory[#inventory + 1] = { owner, id, count } end
			end
			local active, charge = p:GetActiveItem(), p:GetActiveCharge()

			local ac = active > 0 and active < ncoll and config:GetCollectible(active) or nil
			slots[#slots + 1] = { owner = owner, family = 1, slot = 0, id = active, occupied = B(active ~= 0), selected = 1,
				charge = charge, max_charge = ac and ac.MaxCharges or 0, battery = p:GetBatteryCharge() }
			local secondary = p.SecondaryActiveItem
			if p:HasCollectible(534) or secondary.Item ~= 0 then   -- Schoolbag (AB+ 534)
				local id = secondary.Item
				local desc = id > 0 and id < ncoll and config:GetCollectible(id) or nil
				slots[#slots + 1] = { owner = owner, family = 1, slot = 1, id = id, occupied = B(id ~= 0), selected = 0,
					charge = secondary.Charge, max_charge = desc and desc.MaxCharges or 0, battery = secondary.BatteryCharge }
			end
			for slot = 0, math.min(p:GetMaxTrinkets(), V3_ABP.trinket_slots) - 1 do
				local id = p:GetTrinket(slot)
				slots[#slots + 1] = { owner = owner, family = 2, slot = slot, id = id & 0x7fff, occupied = B(id ~= 0),
					selected = 0, golden = B((id & 0x8000) ~= 0), charge_known = 0 }
			end
			for slot = 0, math.min(p:GetMaxPoketItems(), V3_ABP.pocket_slots) - 1 do   -- (GetCard / GetPill: no check)
				local pill, card = p:GetPill(slot), p:GetCard(slot)
				-- IsPillIdentified reads a byte table at the colour without a check: colours 1 .. NUM_PILLS - 1 only
				local identified = pill > 0 and pill < V3_ABP.pills and pool:IsPillIdentified(pill)
				local effect = identified and (pool:GetPillEffect(pill) + 1) or 0
				slots[#slots + 1] = { owner = owner, family = card ~= 0 and 4 or 3, slot = slot,
					id = card ~= 0 and card or effect, occupied = B(pill ~= 0 or card ~= 0), selected = B(slot == 0),
					id_known = B(pill == 0 or identified), charge_known = 0, pill_colour = pill & 0x7ff,
					giant = B((pill & 0x800) ~= 0) }
			end
		end
	end
	return inventory, slots
end

-- (visible-v3 native) v3_map's rooms packed for abp_native_v3: GridIndex, Shape, icon, visited, clear, current (6 bytes)
local function v3_map_bytes()
	local level = Game():GetLevel()
	local here = v3_try(function() return level:GetCurrentRoomDesc().SafeGridIndex end, -1)
	local parts = {}
	local format = ABP_GYM_FULL and "<BBBBBBB" or "<BBBBBB"
	for _, m in ipairs(v3_map(level, here)) do
		parts[#parts + 1] = spack(format, m[1], m[2], m[3], m[4], m[5], m[6], m[7])
	end
	return table.concat(parts)
end
V3_MAP_BYTES = v3_map_bytes   -- (for the probes: abp_native_v3(V3_MAP_BYTES(), V3_LASER_BYTES()) in a lua command)

-- (visible-v3 native) laser_record's values per laser (Isaac.FindByType(7)) for abp_native_v3: InitSeed, circle, radius,
-- angle, length, end point, TearFlags (53 bytes); the native side finds them by InitSeed
local function v3_laser_bytes()
	local parts = {}
	for _, e in ipairs(Isaac.FindByType(7, -1, -1, false, false)) do
		local l = laser_record(e)
		local tf = v3_try(function() return e:ToLaser().TearFlags end, 0)
		parts[#parts + 1] = spack("<I4Bdddddi8", e.InitSeed, l.circle and 1 or 0, l.radius, l.angle, l.length,
			l["end"][1], l["end"][2], math.tointeger(tf) or 0)
	end
	return table.concat(parts)
end
V3_LASER_BYTES = v3_laser_bytes

-- (visible-v3) the raw block's JSON with every number exact: the game's json.encode writes numbers with tostring
-- (Lua 5.3: "%.14g"), which loses a float's last bits, and a position minus the origin can sit exactly between two
-- floats (|world| < 128, |canvas| >= 128): the reference then rounded the other way than the native frame (accept10k2,
-- one value in 8,923 records). Integers as such, other numbers "%.17g" (exact for a double), keys sorted.
local function v3_json(v)
	local t = type(v)
	if t == "number" then
		if math.type(v) == "integer" then return string.format("%d", v) end
		if v ~= v then return "NaN" end
		if v == math.huge then return "Infinity" end
		if v == -math.huge then return "-Infinity" end
		if v == math.floor(v) and math.abs(v) < 2 ^ 53 then return string.format("%.1f", v) end
		return string.format("%.17g", v)
	elseif t == "string" then
		return json.encode(v)
	elseif t == "boolean" then
		return v and "true" or "false"
	elseif t == "table" then
		local n = #v
		if n > 0 or next(v) == nil then
			local parts = {}
			for i = 1, n do parts[i] = v3_json(v[i]) end
			return "[" .. table.concat(parts, ",") .. "]"
		end
		local keys = {}
		for k in pairs(v) do keys[#keys + 1] = tostring(k) end
		table.sort(keys)
		local parts = {}
		for i, k in ipairs(keys) do parts[i] = json.encode(k) .. ":" .. v3_json(v[k]) end
		return "{" .. table.concat(parts, ",") .. "}"
	end
	return "null"
end

function visible_v3_raw()
	local game = Game()
	local room, level = game:GetRoom(), game:GetLevel()
	local g0 = room:GetGridPosition(0)
	local curses = level:GetCurses()
	local here = v3_try(function() return level:GetCurrentRoomDesc().SafeGridIndex end, -1)
	local bodies, players = v3_bodies(game)
	local cells, doors = v3_cells(room, level)
	local inventory, slots = v3_items(players)
	return v3_json({ schema = "isaac-visible-raw-v3", version = 2026111803, game_version = 1, control_scheme = 0,
		origin = { g0.X - 20, g0.Y - 20 }, gw = room:GetGridWidth(), gh = room:GetGridHeight(),
		room_type = room:GetType(), shape = room:GetRoomShape(), stage = level:GetStage(),
		stage_type = v3_try(function() return level:GetStageType() end, 0),
		difficulty = v3_try(function() return game.Difficulty end, 0), curses = curses, here = here,
		frame = game:GetFrameCount(), bodies = bodies, entities = v3_entities(room, curses), cells = cells,
		doors = doors, map = v3_map(level, here), inventory = inventory, slots = slots })
end

-- New visible contract: full per-body inventory on every decision. A changed item
-- with the same total count cannot hide behind the legacy inventory cache.
function visible_input_block()
	local game, config = Game(), Isaac.GetItemConfig()
	local result = { schema = "isaac-visible-prlmens-g-v2", bodies = {}, inventory = {}, slots = {},
		curses = game:GetLevel():GetCurses(), stage = game:GetLevel():GetStage(), capabilities = 1 }
	local pool = game:GetItemPool()
	local animations = { "WalkDown", "WalkUp", "WalkLeft", "WalkRight", "HeadDown", "HeadUp",
		"HeadLeft", "HeadRight", "Hit", "Death", "Appear", "TeleportUp", "TeleportDown", "Trapdoor" }
	for i = 0, game:GetNumPlayers() - 1 do
		local p, animation = Isaac.GetPlayer(i), 0
		local sprite = p:GetSprite()
		for k, name in ipairs(animations) do
			if sprite:IsPlaying(name) or sprite:IsFinished(name) then animation = k; break end
		end
		-- ControllerIndex is a public AB+ property; absent binding is unknown, not player 0.
		local controller = p.ControllerIndex
		result.bodies[#result.bodies+1] = { controller = controller or -1,
			controller_known = controller ~= nil and 1 or 0, animation = animation,
			animation_known = animation ~= 0 and 1 or 0 }
		for id = 1, config:GetCollectibles().Size - 1 do
			local count = p:GetCollectibleNum(id)
			if count > 0 then result.inventory[#result.inventory+1] = { i, id, count, 1 } end
		end
		local active, charge = p:GetActiveItem(), p:GetActiveCharge()
		local ac = active ~= 0 and config:GetCollectible(active) or nil
		local maxcharge = ac and ac.MaxCharges or 0
		result.slots[#result.slots+1] = {i,1,0,active,active ~= 0 and 1 or 0,1,charge,maxcharge,1,1,1,0,p:GetBatteryCharge()}
		local secondary = p.SecondaryActiveItem
		if p:HasCollectible(534) or secondary.Item ~= 0 then -- Schoolbag, AB+ catalog ID 534
			local id = secondary.Item
			local desc = id ~= 0 and config:GetCollectible(id) or nil
			result.slots[#result.slots+1] = {i,1,1,id,id ~= 0 and 1 or 0,0,secondary.Charge,
				desc and desc.MaxCharges or 0,1,1,1,0,secondary.BatteryCharge}
		end
		for slot = 0, p:GetMaxTrinkets()-1 do
			local id = p:GetTrinket(slot)
			result.slots[#result.slots+1] = {i,2,slot,id,id ~= 0 and 1 or 0,0,0,0,1,1,0,0,0}
		end
		for slot = 0, p:GetMaxPoketItems()-1 do
			local pill, card = p:GetPill(slot), p:GetCard(slot)
			local identified = pill ~= 0 and pool:IsPillIdentified(pill)
			local effect = identified and (pool:GetPillEffect(pill)+1) or 0
			-- AB+ has two real pocket records; only slot 0 is selected for use.
			result.slots[#result.slots+1] = {i,card ~= 0 and 4 or 3,slot,card ~= 0 and card or effect,
				(pill ~= 0 or card ~= 0) and 1 or 0,slot == 0 and 1 or 0,0,0,(pill == 0 or identified) and 1 or 0,1,0,pill,0}
		end
	end
	return spack("<s4", json.encode(result))
end

-- (G) deep equality of two decoded JSON values (check mode 2); the path of the first difference
local function same_json(a, b, path)
	if type(a) ~= type(b) then return false, path end
	if type(a) ~= "table" then
		if a == b then return true end
		return false, path
	end
	for k, v in pairs(a) do
		local ok, where = same_json(v, b[k], path .. "." .. tostring(k))
		if not ok then return false, where end
	end
	for k, _ in pairs(b) do
		if a[k] == nil then return false, path .. "." .. tostring(k) end
	end
	return true
end

-- The visible block as the mode says (see ABP_NATIVE_VIS); the Lua block when the native one hands over
function visible_block()
	if state.visible_v3 ~= 0 then   -- (v3: the raw block and / or the native frame; their flags in ABP_NATIVE_V3.flags)
		local m, v = state.visible_v3, ABP_NATIVE_V3
		local out, flags = "", 0
		if m == 1 or m == 3 or native_v3 == nil then out, flags = spack("<s4", visible_v3_raw()), 32 end
		local lethal = false   -- (a cancelled lethal hit: only the Lua block knows it, as for the native lean part)
		for _, lv in pairs(state.lethal) do if lv == true then lethal = true end end
		if (m == 2 or m == 3) and native_v3 ~= nil and not lethal then
			local frame, why = native_v3(v3_map_bytes(), v3_laser_bytes(), ABP_GYM_FULL and "full" or nil)
			if frame ~= nil then
				out, flags = out .. spack("<s4", frame), flags + 64
				v.native = v.native + 1
			else
				v.fallbacks, v.last_fallback = v.fallbacks + 1, why
				v.reasons[tostring(why)] = (v.reasons[tostring(why)] or 0) + 1
				if flags == 0 then out, flags = spack("<s4", visible_v3_raw()), 32 end
			end
		elseif (m == 2 or m == 3) and native_v3 ~= nil and lethal then
			v.fallbacks, v.last_fallback = v.fallbacks + 1, "lethal hit cancelled"
			v.reasons["lethal hit cancelled"] = (v.reasons["lethal hit cancelled"] or 0) + 1
			if flags == 0 then out, flags = spack("<s4", visible_v3_raw()), 32 end
		end
		v.flags = flags
		return out
	end
	local mode = native_visible ~= nil and ABP_NATIVE_VIS.mode or 0
	if mode == 0 then return visible_input_block() end
	local v = ABP_NATIVE_VIS
	local nb, why = native_visible()
	if nb == nil then
		v.fallbacks, v.last_fallback = v.fallbacks + 1, why
		return visible_input_block()
	end
	if mode == 1 then
		v.native = v.native + 1
		return nb
	end
	local ref = visible_input_block()
	v.checks = v.checks + 1
	local ok, where = same_json(json.decode(ref:sub(5)), json.decode(nb:sub(5)), "")
	getenv(ok and "ABP_VIS_CHECK:0" or "ABP_VIS_CHECK:1")   -- (counted across the instance's clones: ABP_CLONE_STATS)
	if not ok then
		v.mismatches = v.mismatches + 1
		if v.first == nil then v.first = { frame = state.logic_frames, where = where, lua = ref:sub(5), c = nb:sub(5) } end
	end
	return ref
end

function pack_lean(event)
	local mode = native_lean ~= nil and state.native_obs or 0
	local force = event ~= "step" or state.terrain_dirty
	local game, room, level, player0   -- mode 1 needs them only for the rare Lua-built parts
	if mode ~= 1 then game, room, level, player0 = lean_handles() end
	local resend, here, clear
	if mode ~= 0 then resend, here, clear = native_terrain(state.logic_frames, force) end
	if resend == nil or mode == 2 then
		if game == nil then game, room, level, player0 = lean_handles() end
		local lr = lean_terrain_changed(room, player0, force)
		local lh, lc = lean_room_index(level), room:IsClear()
		if resend ~= nil then
			native_check("terrain", resend == lr and here == lh and clear == lc,
				tostring(resend) .. "," .. tostring(here) .. "," .. tostring(clear),
				tostring(lr) .. "," .. tostring(lh) .. "," .. tostring(lc))
		end
		resend, here, clear = lr, lh, lc
	end
	state.terrain_dirty = false
	local terrain, map, inv, visible = lean_blocks(event, resend, here, clear)
	local rw, rwf = rewind_block(event)
	return lean_fixed(mode, here, (state.visible_v3 ~= 0 and ABP_NATIVE_V3.flags or 32) + (resend and 2 or 0) + (map ~= "" and 8 or 0) + (inv ~= "" and 16 or 0) + rwf) .. terrain
		.. map .. inv .. visible .. rw
end

-- The terrain block (when the terrain check says resend) and the map block (when it is due and changed) of a lean
-- observation; "" for a block that is not sent.
function lean_blocks(event, resend, here, clear, novis)
	local terrain = ""
	if resend then
		local _, room, _, player0 = lean_handles()
		terrain_cache.version = terrain_cache.version + 1
		terrain_cache.sig = nil
		local tc, mode = ABP_TERRAIN_CACHE, native_tkey ~= nil and state.terrain_cache or 0
		local same = false
		if mode ~= 0 then same = native_tkey(true) and lean.tblock ~= nil end
		local tj, gj
		if same and mode == 1 then
			tj, gj = lean.tblock[1], lean.tblock[2]
			tc.hits = tc.hits + 1
		else
			tj, gj = json.encode(terrain_record(room, player0, true)), json.encode(grid_records(room))
			tc.builds = tc.builds + 1
			if same then
				tc.checks = tc.checks + 1
				if tj ~= lean.tblock[1] or gj ~= lean.tblock[2] then tc.mismatches = tc.mismatches + 1 end
			end
			lean.tblock = mode ~= 0 and { tj, gj } or nil
		end
		terrain = spack("<I4s4s4", terrain_cache.version, tj, gj)
	end
	local map = ""
	local map_key = here * 2 + (clear and 1 or 0)
	-- items / run mode: a new floor's start room may have the index of the room the trapdoor was in
	if state.lean_items then map_key = map_key + 1000 * Game():GetLevel():GetStage() end
	if event ~= "step" or map_key ~= lean.map_key or state.logic_frames - lean.map_at >= LEAN_FULL_EVERY
		or state.logic_frames < lean.map_at then
		lean.map_key, lean.map_at = map_key, state.logic_frames
		local ok, block = pcall(lean_map, Game():GetLevel(), here)
		if not ok then block = spack("<B", 0) end
		if event ~= "step" or block ~= lean.map_sig then
			lean.map_sig = block
			map = block
		end
	end
	local inv = state.lean_items and lean_inventory(event, here) or ""
	-- (G: novis: the native step appends the native visible block itself)
	return terrain, map, inv, novis and "" or visible_block()
end


function lean_fixed(mode, here, extra)
	if mode ~= 0 and next(state.lethal) == nil then
		local s = ABP_NATIVE_OBS
		local fixed, why = native_lean(state.logic_frames, extra)
		if fixed ~= nil then
			if mode == 1 then
				s.native = s.native + 1
				return fixed
			end
			local ref = lean_fixed_lua(Game(), Game():GetRoom(), Game():GetLevel(), Isaac.GetPlayer(0), here, extra)
			native_check("fixed", fixed == ref, fixed, ref)
			return ref
		end
		s.fallbacks = s.fallbacks + 1
		s.last_fallback = why
	end
	local game, room, level, player0 = lean_handles()
	return lean_fixed_lua(game, room, level, player0, here, extra)
end
