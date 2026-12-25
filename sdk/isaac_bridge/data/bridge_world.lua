local function player_record(p)
	local spr = p:GetSprite()
	local rec = {
		id = p.Index, pos = vec(p.Position), size = p.Size,
		hearts = p:GetHearts(), max_hearts = p:GetMaxHearts(), soul = p:GetSoulHearts(), black = p:GetBlackHearts(),
		bone = p:GetBoneHearts(), eternal = p:GetEternalHearts(), golden = p:GetGoldenHearts(), lives = p:GetExtraLives(),
		coins = p:GetNumCoins(), bombs = p:GetNumBombs(), keys = p:GetNumKeys(),
		damage = p.Damage, fire_delay_max = p.MaxFireDelay, shot_speed = p.ShotSpeed, range = tear_range(p),
		speed = p.MoveSpeed, luck = p.Luck, can_fly = p.CanFly,
		active = p:GetActiveItem(), active_charge = p:GetActiveCharge(),
		active_ready = p:GetActiveItem() ~= 0 and not p:NeedsCharge(),
		invulnerable = p:GetDamageCooldown() > 0, controls = p.ControlsEnabled,
		head_dir = p:GetHeadDirection(), fire_dir = p:GetFireDirection(), move_dir = p:GetMovementDirection(),
		anim = nil, aframe = spr:GetFrame(), flip = p.FlipX,
		dead = p:IsDead() or state.lethal[p.Index] == true, ptype = p:GetPlayerType(),
	}
	if cfg.engine_velocity then rec.vel = vec(p.Velocity) end
	return rec
end

local function laser_record(e)
	local laser = e:ToLaser()
	local rec = { circle = false, radius = 0, angle = 0, length = 0, width = 2 * e.Size, ["end"] = vec(e.Position), samples = {} }
	pcall(function()
		rec.circle = laser:IsCircleLaser(); rec.radius = laser.Radius; rec.angle = laser.AngleDegrees
		rec.length = laser.LaserLength; rec["end"] = vec(laser:GetEndPoint())
		local samples = laser:GetSamples()
		for i = 0, #samples - 1 do rec.samples[#rec.samples + 1] = vec(samples:Get(i)) end
	end)
	return rec
end

local function entity_record(e)
	local t = e.Type
	if t == EntityType.ENTITY_PLAYER then return nil end
	if t == EntityType.ENTITY_EFFECT and not cfg.effect_whitelist[e.Variant] then return nil end
	if not e.Visible then return nil end
	local spr = e:GetSprite()
	local rec = {
		id = e.Index, type = t, variant = e.Variant, subtype = e.SubType,
		pos = vec(e.Position), size = e.Size, size_multi = vec(e.SizeMulti),
		coll = e.EntityCollisionClass, gcoll = e.GridCollisionClass, cdmg = e.CollisionDamage,
		anim = sprite_anim(spr, t), aframe = spr:GetFrame(), flip = e.FlipX, age = e.FrameCount,
	}
	if cfg.engine_velocity then rec.vel = vec(e.Velocity) end
	if t == EntityType.ENTITY_TEAR then
		local tear = e:ToTear()
		rec.height = tear.Height; rec.fall = tear.FallingSpeed; rec.scale = tear.Scale
	elseif t == EntityType.ENTITY_PROJECTILE then
		local pr = e:ToProjectile()
		rec.projectile = true
		rec.height = pr.Height; rec.fall = pr.FallingSpeed; rec.scale = pr.Scale
	elseif t == EntityType.ENTITY_LASER then
		rec.laser = laser_record(e)
	elseif t == TYPE_BOMB then
		rec.bomb = true
	elseif t == EntityType.ENTITY_PICKUP then
		rec.pickup = true
	else
		local npc = e:ToNPC()
		if npc then
			rec.enemy = e:IsEnemy(); rec.vulnerable = e:IsVulnerableEnemy(); rec.boss = e:IsBoss()
			rec.champion = npc:GetChampionColorIdx()
			if rec.boss and e.MaxHitPoints > 0 then rec.boss_hp = e.HitPoints / e.MaxHitPoints end
			rec.lineage = in_lineage(e); rec.blocking = e:CanShutDoors() and not e:IsDead()
		end
	end
	return rec
end

local function grid_records(room)
	local cells, doors = {}, {}
	local n = room:GetGridSize()
	for i = 0, n - 1 do
		local g = room:GetGridEntity(i)
		if g then
			local gt = g:GetType()
			if gt == GridEntityType.GRID_DOOR and g:GetVariant() == DOOR_HIDDEN then
				cells[#cells + 1] = { i, GridEntityType.GRID_WALL, 0, 0, g.CollisionClass, g.Position.X, g.Position.Y }
			elseif gt ~= GridEntityType.GRID_NULL and gt ~= GridEntityType.GRID_DECORATION then
				cells[#cells + 1] = { i, gt, g:GetVariant(), g.State, g.CollisionClass, g.Position.X, g.Position.Y }
			end
		end
	end
	for slot = 0, 7 do
		local d = room:GetDoor(slot)
		if d and visible_door(d) then
			doors[#doors + 1] = { slot = slot, open = d:IsOpen(), locked = d:IsLocked(), pos = vec(d.Position),
				target_type = d.TargetRoomType }
		end
	end
	return cells, doors
end

local function terrain_record(room, player, static_only)
	-- static_only (binary v2): spikes only; the client adds hazard effects from the entity list.
	local cells = {}
	local hazards = {}
	for _, e in ipairs(static_only and {} or Isaac.GetRoomEntities()) do
		if e.Visible and e.Type == EntityType.ENTITY_EFFECT and cfg.effect_whitelist[e.Variant]
			and e.CollisionDamage > 0 then
			hazards[#hazards + 1] = e
		end
	end
	for i = 0, room:GetGridSize() - 1 do
		local pos = room:GetGridPosition(i)
		local collision = room:GetGridCollision(i)
		local inside = room:IsPositionInRoom(pos, player.Size)
		local pit = collision == GridCollisionClass.COLLISION_PIT
		local fly_over = player.CanFly and (pit or collision == GridCollisionClass.COLLISION_OBJECT
			or collision == GridCollisionClass.COLLISION_SOLID)
		local walkable = inside and (collision == GridCollisionClass.COLLISION_NONE
			or collision == GridCollisionClass.COLLISION_WALL_EXCEPT_PLAYER or fly_over)
		local grid = room:GetGridEntity(i)
		local kind = grid and grid:GetType() or GridEntityType.GRID_NULL
		local spikes = kind == GridEntityType.GRID_SPIKES or kind == GridEntityType.GRID_SPIKES_ONOFF
		local solid = collision ~= GridCollisionClass.COLLISION_NONE and not pit
		local destructible = solid and grid and (grid:ToRock() ~= nil or grid:ToPoop() ~= nil or grid:ToTNT() ~= nil)
		local hazard = spikes
		for _, e in ipairs(hazards) do
			if pos:Distance(e.Position) <= e.Size + 28.3 then hazard = true end
		end
		cells[#cells + 1] = { i, pos.X, pos.Y, collision, inside and 1 or 0,
			walkable and 1 or 0, pit and 1 or 0, hazard and 1 or 0,
			solid and 1 or 0, destructible and 1 or 0 }
	end
	return { width = room:GetGridWidth(), height = room:GetGridHeight(), cells = cells }
end

local function room_record(game)
	local room = game:GetRoom()
	local level = game:GetLevel()
	local rec = {
		type = room:GetType(), shape = room:GetRoomShape(), gw = room:GetGridWidth(), gh = room:GetGridHeight(),
		top_left = vec(room:GetTopLeftPos()), bottom_right = vec(room:GetBottomRightPos()),
		clear = room:IsClear(), alive = room:GetAliveEnemiesCount(), frame = room:GetFrameCount(),
		stage = level:GetStage(), stage_type = level:GetStageType(), curses = level:GetCurses(),
		room_idx = level:GetCurrentRoomIndex(),
	}
	local ok, desc = pcall(function() return level:GetCurrentRoomDesc() end)
	if ok and desc and desc.Data then
		pcall(function() rec.variant = desc.Data.Variant; rec.name = desc.Data.Name; rec.subtype = desc.Data.Subtype end)
	end
	return rec
end


local function duel_npc()
	for _, e in ipairs(Isaac.GetRoomEntities()) do
		if entity_key(e) == duel.key then return e end
	end
	return nil
end

local function duel_record()
	if duel.key == nil then return nil end
	local e = duel_npc()
	local p = Isaac.GetPlayer(0)
	return {
		active = duel.active, dead = duel.dead, npc = e and e.Index or -1, pos = e and vec(e.Position) or { 0, 0 },
		size = e and e.Size or 0, hp = (e ~= nil and not duel.dead) and math.max(0, e.HitPoints) or 0,
		max_hp = e and e.MaxHitPoints or 0,
		-- frames of the coming ones in which damage is still blocked (both sides: 29 right after a hit)
		iframes = duel.hit_frame and math.max(0, DUEL.iframes - (state.logic_frames - duel.hit_frame)) or 0,
		player_iframes = math.max(0, p:GetDamageCooldown() // 2 - 1),
		cooldown = duel.cooldown, vel = { duel.vx, duel.vy }, move = duel.move, shoot = duel.shoot,
		player = duel.side[1], npc_side = duel.side[2],
	}
end


function AbpDuelPlace(x, y)
	local e = duel_npc()
	if e == nil then return "no duel NPC" end
	e.Position, e.Velocity = Vector(x, y), Vector(0, 0)
	duel.vx, duel.vy, duel.kick_x, duel.kick_y, duel.intended = 0, 0, 0, 0, nil
	duel.last = Vector(x, y)
	return "ok"
end


local function nav_record()
	local level = Game():GetLevel()
	return { goal_hit = state.nav.hit, room_changed = state.nav.changed, leave_door = level.LeaveDoor,
		enter_door = level.EnterDoor, goal_min_dist = state.nav.min }
end

local function build_obs()
	local game = Game()
	local obs = {
		combat_schema = 3, engine = "abplus-1.06",
		game_frame = game:GetFrameCount(), paused = game:IsPaused(),
		logic_frames = state.logic_frames,
		events = { damage = state.events.damage, tears = state.events.tears,
			npc_deaths = state.events.npc_deaths, clears = state.events.clears },
		players = {}, entities = {},
	}
	for i = 0, game:GetNumPlayers() - 1 do
		obs.players[#obs.players + 1] = player_record(Isaac.GetPlayer(i))
	end
	for _, e in ipairs(Isaac.GetRoomEntities()) do
		local rec = entity_record(e)
		if rec then obs.entities[#obs.entities + 1] = rec end
	end
	obs.room = room_record(game)
	obs.nav = nav_record()
	obs.grid, obs.doors = grid_records(game:GetRoom())
	obs.terrain = terrain_record(game:GetRoom(), Isaac.GetPlayer(0))
	obs.combat = { player_damage_events = state.combat.player_damage_events,
		player_damage = state.combat.player_damage, enemy_damage_events = state.combat.enemy_damage_events,
		enemy_damage = state.combat.enemy_damage, enemy_damage_fraction = state.combat.enemy_damage_fraction,
		blocking_hp = state.combat.blocking_hp, blocking_points = state.combat.blocking_points,
		blocking_count = state.combat.blocking_count, lineage_damage = state.combat.lineage_damage,
		lineage_kills = state.combat.lineage_kills, lineage_count = state.combat.lineage_count,
		lineage_hp = state.combat.lineage_hp, tear_hits = state.combat.tear_hits,
		blocked_hits = state.combat.blocked_hits, tear_misses = state.combat.tear_misses,
		miss_units = state.combat.miss_units, miss_streak = state.combat.miss_streak,
		credits = credit_list(),
		monster_damage = state.combat.monster_damage }
	obs.duel = duel_record()
	return obs
end

local function build_info()
	local game = Game()
	local info = { npcs = {}, players = {} }
	for _, e in ipairs(Isaac.GetRoomEntities()) do
		local npc = e:ToNPC()
		if npc then
			info.npcs[#info.npcs + 1] = { id = e.Index, type = e.Type, variant = e.Variant, hp = e.HitPoints, max_hp = e.MaxHitPoints,
				state = npc.State, state_frame = npc.StateFrame, pcool = npc.ProjectileCooldown, pdelay = npc.ProjectileDelay,
				i1 = npc.I1, i2 = npc.I2, v1 = vec(npc.V1), v2 = vec(npc.V2), vel = vec(e.Velocity), visible = e.Visible }
		end
	end
	for i = 0, game:GetNumPlayers() - 1 do
		local p = Isaac.GetPlayer(i)
		info.players[#info.players + 1] = { id = p.Index, fire_delay = p.FireDelay, vel = vec(p.Velocity),
			damage_cooldown = p:GetDamageCooldown(), total_damage_taken = p:GetTotalDamageTaken() }
	end
	local ok, seedstr = pcall(function() return game:GetSeeds():GetStartSeedString() end)
	if ok then info.start_seed = seedstr end
	local ok2, desc = pcall(function() return game:GetLevel():GetCurrentRoomDesc() end)
	if ok2 and desc then info.room_spawn_seed = desc.SpawnSeed; info.room_clear_count = desc.ClearCount end
	return info
end


local OBS_MAGIC = 0x32504241 -- "ABP2"
local spack = string.pack
local terrain_cache = { sig = nil, version = 0 }

local function I(x)
	local v = math.tointeger(x)
	if v == nil then error("integer field expected, got " .. tostring(x)) end
	return v
end

local function B(x) return x and 1 or 0 end

-- string.pack with the offending record spelled out when a value does not fit its format.
local function packf(fmt, ...)
	local ok, result = pcall(spack, fmt, ...)
	if ok then return result end
	local values = {}
	for i = 1, select("#", ...) do
		local v = select(i, ...)
		values[#values + 1] = tostring(v) .. ":" .. (math.type(v) or type(v))
	end
	error(tostring(result) .. " | " .. fmt .. " | " .. table.concat(values, " "), 2)
end

local function terrain_signature(room, player)
	local parts = { tostring(player.CanFly), tostring(player.Size) }
	for i = 0, room:GetGridSize() - 1 do parts[#parts + 1] = room:GetGridCollision(i) end

	for slot = 0, 7 do
		local d = room:GetDoor(slot)
		parts[#parts + 1] = d and d:GetVariant() or -1
	end
	return table.concat(parts, ",")
end

local function pack_laser(e, l)
	l = l or laser_record(e)
	local parts = { packf("<Bddddddi8", B(l.circle), l.radius, l.angle, l.length, l.width, l["end"][1], l["end"][2],
		#l.samples) }
	for _, s in ipairs(l.samples) do parts[#parts + 1] = packf("<dd", s[1], s[2]) end
	return table.concat(parts)
end

local function pack_entity(e)
	local t = e.Type
	if t == EntityType.ENTITY_PLAYER then return nil end
	if t == EntityType.ENTITY_EFFECT and not cfg.effect_whitelist[e.Variant] then return nil end
	if not e.Visible then return nil end
	local spr = e:GetSprite()
	local anim = sprite_anim(spr, t)
	local kind, extra = 0, ""
	if t == EntityType.ENTITY_TEAR then
		local x = e:ToTear()
		kind, extra = 1, packf("<ddd", x.Height, x.FallingSpeed, x.Scale)
	elseif t == EntityType.ENTITY_PROJECTILE then
		local x = e:ToProjectile()
		kind, extra = 2, packf("<ddd", x.Height, x.FallingSpeed, x.Scale)
	elseif t == EntityType.ENTITY_LASER then
		kind, extra = 3, pack_laser(e)
	elseif t == TYPE_BOMB then
		kind = 4
	elseif t == EntityType.ENTITY_PICKUP then
		kind = 5
	else
		local npc = e:ToNPC()
		if npc then
			local boss = e:IsBoss()
			local has_hp = boss and e.MaxHitPoints > 0
			kind, extra = 6, packf("<BBBi8BdBB", B(e:IsEnemy()), B(e:IsVulnerableEnemy()), B(boss),
				I(npc:GetChampionColorIdx()), B(has_hp), has_hp and e.HitPoints / e.MaxHitPoints or 0,
				B(in_lineage(e)), B(e:CanShutDoors() and not e:IsDead()))
		end
	end
	local vel = cfg.engine_velocity and packf("<Bdd", 1, e.Velocity.X, e.Velocity.Y) or packf("<B", 0)
	return packf("<i8i8i8i8dddddi8i8dBs1i8Bi8B", I(e.Index), I(t), I(e.Variant), I(e.SubType),
		e.Position.X, e.Position.Y, e.Size, e.SizeMulti.X, e.SizeMulti.Y,
		I(e.EntityCollisionClass), I(e.GridCollisionClass), e.CollisionDamage,
		B(anim ~= nil), anim or "", I(spr:GetFrame()), B(e.FlipX), I(e.FrameCount), kind) .. vel .. extra
end

local function pack_player(p)
	local vel = cfg.engine_velocity and packf("<Bdd", 1, p.Velocity.X, p.Velocity.Y) or packf("<B", 0)
	return packf("<i8ddd" .. "i8i8i8i8i8i8i8i8i8i8i8" .. "dddddd" .. "Bi8i8B" .. "BB" .. "i8i8i8" .. "i8B" .. "Bi8",
		I(p.Index), p.Position.X, p.Position.Y, p.Size,
		I(p:GetHearts()), I(p:GetMaxHearts()), I(p:GetSoulHearts()), I(p:GetBlackHearts()), I(p:GetBoneHearts()),
		I(p:GetEternalHearts()), I(p:GetGoldenHearts()), I(p:GetExtraLives()), I(p:GetNumCoins()),
		I(p:GetNumBombs()), I(p:GetNumKeys()),
		p.Damage, p.MaxFireDelay, p.ShotSpeed, tear_range(p), p.MoveSpeed, p.Luck,
		B(p.CanFly), I(p:GetActiveItem()), I(p:GetActiveCharge()), B(p:GetActiveItem() ~= 0 and not p:NeedsCharge()),
		B(p:GetDamageCooldown() > 0), B(p.ControlsEnabled),
		I(p:GetHeadDirection()), I(p:GetFireDirection()), I(p:GetMovementDirection()),
		I(p:GetSprite():GetFrame()), B(p.FlipX),
		B(p:IsDead() or state.lethal[p.Index] == true), I(p:GetPlayerType())) .. vel
end


local function pack_credits()
	local list = credit_list()
	local parts = { packf("<I2", #list) }
	for _, r in ipairs(list) do parts[#parts + 1] = packf("<i8ddd", I(r[1]), r[2], r[3], r[4]) end
	return table.concat(parts)
end


local function pack_duel()
	local r = duel_record()
	if r == nil then return packf("<B", 0) end
	local parts = { packf("<BBBi8ddddd" .. "i8i8i8ddBB", 1, B(r.active), B(r.dead), I(r.npc), r.pos[1], r.pos[2], r.size, r.hp,
		r.max_hp, I(r.iframes), I(r.player_iframes), I(r.cooldown), r.vel[1], r.vel[2], I(r.move), I(r.shoot)) }
	for _, s in ipairs({ r.player, r.npc_side }) do
		parts[#parts + 1] = packf("<dddddddd", s.shots, s.hits, s.misses, s.miss_units, s.miss_streak, s.damage, s.hurt,
			s.hurt_amount)
	end
	return table.concat(parts)
end

local function pack_nav()
	local r = nav_record()
	return packf("<BBi8i8d", B(r.goal_hit), B(r.room_changed), I(r.leave_door), I(r.enter_door), r.goal_min_dist)
end

local function pack_obs(event)
	local game = Game()
	local room, level = game:GetRoom(), game:GetLevel()
	local player0 = Isaac.GetPlayer(0)
	local c = state.combat
	local tl, br = room:GetTopLeftPos(), room:GetBottomRightPos()
	local parts = {
		packf("<I4I4I4Bi8i8i8i8", OBS_MAGIC, I(state.logic_frames), I(game:GetFrameCount()), B(game:IsPaused()),
			I(state.events.damage), I(state.events.tears), I(state.events.npc_deaths), I(state.events.clears)),
		packf("<dddddddddddddddddd", c.player_damage_events, c.player_damage, c.enemy_damage_events, c.enemy_damage,
			c.enemy_damage_fraction, c.blocking_hp, c.blocking_points, c.blocking_count,
			c.lineage_damage, c.lineage_kills, c.lineage_count, c.lineage_hp, c.tear_hits, c.blocked_hits,
			c.tear_misses, c.miss_units, c.miss_streak, c.monster_damage),
		pack_credits(),
		packf("<i8i8i8i8ddddBi8i8i8i8i8i8", I(room:GetType()), I(room:GetRoomShape()), I(room:GetGridWidth()),
			I(room:GetGridHeight()), tl.X, tl.Y, br.X, br.Y, B(room:IsClear()), I(room:GetAliveEnemiesCount()),
			I(room:GetFrameCount()), I(level:GetStage()), I(level:GetStageType()), I(level:GetCurses()),
			I(level:GetCurrentRoomIndex())),
	}
	local variant, name, subtype
	pcall(function()
		local desc = level:GetCurrentRoomDesc()
		if desc and desc.Data then variant = desc.Data.Variant; name = desc.Data.Name; subtype = desc.Data.Subtype end
	end)
	if variant ~= nil then
		parts[#parts + 1] = packf("<Bi8i8s2", 1, I(variant), I(subtype), tostring(name))
	else
		parts[#parts + 1] = packf("<B", 0)
	end
	local doors = {}
	for slot = 0, 7 do
		local d = room:GetDoor(slot)
		if d and visible_door(d) then
			doors[#doors + 1] = packf("<BBBddi8", slot, B(d:IsOpen()), B(d:IsLocked()), d.Position.X, d.Position.Y,
				I(d.TargetRoomType))
		end
	end
	parts[#parts + 1] = packf("<B", #doors)
	for _, d in ipairs(doors) do parts[#parts + 1] = d end
	local sig = terrain_signature(room, player0)
	if event ~= "step" or state.terrain_dirty or sig ~= terrain_cache.sig then
		terrain_cache.sig, state.terrain_dirty = sig, false
		terrain_cache.version = terrain_cache.version + 1
		local cells = grid_records(room)
		parts[#parts + 1] = packf("<I4Bs4s4", terrain_cache.version, 1,
			json.encode(terrain_record(room, player0, true)), json.encode(cells))
	else
		parts[#parts + 1] = packf("<I4B", terrain_cache.version, 0)
	end
	local n = game:GetNumPlayers()
	parts[#parts + 1] = packf("<B", n)
	for i = 0, n - 1 do parts[#parts + 1] = pack_player(Isaac.GetPlayer(i)) end
	local ents = {}
	for _, e in ipairs(Isaac.GetRoomEntities()) do
		local rec = pack_entity(e)
		if rec then ents[#ents + 1] = rec end
	end
	parts[#parts + 1] = packf("<I2", #ents)
	for _, rec in ipairs(ents) do parts[#parts + 1] = rec end
	parts[#parts + 1] = pack_duel()
	parts[#parts + 1] = pack_nav()
	return table.concat(parts)
end


local LEAN_MAGIC = 0x33504241
local LEAN_ENTITY = "<i8i4i4i4ddddfffi4i4fi4i4BBBBi4ffff" .. "i8ffffffi4"
	.. "i4"
local LEAN_ENTITY_BYTES = 148
local LEAN_PLAYER = "<" .. string.rep("d", 39)
local LEAN_PLAYER_F = 39
local LEAN_FULL_EVERY = 30
local lean = { cells = nil, full_at = -100000, full_sig = nil, part_sig = nil, map_key = nil, map_at = -100000,
	map_sig = nil }
