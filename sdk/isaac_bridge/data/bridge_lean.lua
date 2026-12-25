local function lean_room_index(level)
	local idx = level:GetCurrentRoomIndex()
	if idx >= 0 then
		local ok, safe = pcall(function() return level:GetCurrentRoomDesc().SafeGridIndex end)
		if ok and math.tointeger(safe) then idx = math.tointeger(safe) end
	end
	return idx
end

local function lean_map(level, here)
	-- items / run mode (state.lean_items): under Curse of the Lost the game shows no map
	if state.lean_items and (level:GetCurses() & 4) ~= 0 then return spack("<B", 0) end
	local rooms = level:GetRooms()
	local recs = {}
	for i = 0, rooms.Size - 1 do
		local r = rooms:Get(i)
		local display, gi = r.DisplayFlags, r.GridIndex
		if display ~= 0 and gi >= 0 and gi < 169 then
			local d = r.Data
			local visited = r.VisitedCount > 0
			local known = visited or (display & 4) ~= 0
			recs[#recs + 1] = spack("<BBBBB", gi, d.Shape & 255, known and (d.Type & 255) or 0, display & 255,
				(visited and 1 or 0) + ((visited and r.Clear) and 2 or 0) + (r.SafeGridIndex == here and 4 or 0))
		end
	end
	return spack("<B", #recs) .. table.concat(recs)
end


local INV_CAP = 64
local INV = { n = nil, order = {}, counts = {}, key = nil, at = -100000, block = nil, sent = nil, scans = 0,
	checks = 0, misses = 0, first_miss = nil }
ABP_INV = INV
local INV_CHECK = getenv("ISAAC_RL_INV_CHECK") == "1"

local function inv_ids()
	if INV.n == nil then
		local ok, size = pcall(function() return Isaac.GetItemConfig():GetCollectibles().Size end)
		size = ok and math.tointeger(size) or 553
		INV.n = math.min(1023, size - 1)
	end
	return INV.n
end

local function inv_held(p)
	local held = {}
	for id = 1, inv_ids() do
		local c = p:GetCollectibleNum(id)
		if c > 0 then held[id] = c end
	end
	return held
end

local function inv_order(held)
	local new, isnew = {}, {}
	for id, c in pairs(held) do
		if (INV.counts[id] or 0) < c then new[#new + 1] = id; isnew[id] = true end
	end
	table.sort(new)
	local order = new
	for _, id in ipairs(INV.order) do
		if held[id] and not isnew[id] then order[#order + 1] = id end
	end
	INV.order, INV.counts = order, held
end

local function inv_header(p, level, n)
	local active = p:GetActiveItem()
	local maxc = 0
	if active ~= 0 then
		pcall(function() maxc = math.tointeger(Isaac.GetItemConfig():GetCollectible(active).MaxCharges) or 0 end)
	end
	local pill = p:GetPill(0)
	local effect = 0
	if pill ~= 0 then
		pcall(function()
			local pool = Game():GetItemPool()
			if pool:IsPillIdentified(pill) then effect = (math.tointeger(pool:GetPillEffect(pill)) or -1) + 1 end
		end)
	end
	return spack("<BBHHHHHHI4", n, 1, maxc, p:GetTrinket(0) & 0xFFFF, p:GetTrinket(1) & 0xFFFF, pill & 0xFFFF, effect,
		p:GetCard(0) & 0xFFFF, level:GetCurses())
end

local function inv_block(p, level)
	local n = math.min(#INV.order, INV_CAP)
	local parts = {}
	for k = 1, n do
		local id = INV.order[k]
		parts[k] = spack("<HB", id, math.min(INV.counts[id], 255))
	end
	return inv_header(p, level, n) .. table.concat(parts)
end

local function lean_inventory(event, here)
	local p = Isaac.GetPlayer(0)
	local level = Game():GetLevel()
	local key = table.concat({ p:GetCollectibleCount(), p:GetActiveItem(), p:GetPill(0), p:GetCard(0), p:GetTrinket(0),
		p:GetTrinket(1), level:GetCurses(), here, level:GetStage() }, ",")
	local due = event ~= "step" or INV.block == nil or key ~= INV.key or state.logic_frames - INV.at >= LEAN_FULL_EVERY
		or state.logic_frames < INV.at
	if INV_CHECK and not due then   -- diagnostic: the cached block against a full scan
		INV.checks = INV.checks + 1
		local held, same = inv_held(p), true
		for id, c in pairs(held) do if INV.counts[id] ~= c then same = false end end
		for id, c in pairs(INV.counts) do if held[id] ~= c then same = false end end
		if inv_header(p, level, math.min(#INV.order, INV_CAP)) ~= INV.block:sub(1, 18) then same = false end
		if not same then
			INV.misses = INV.misses + 1
			if INV.first_miss == nil then INV.first_miss = state.logic_frames end
		end
	end
	if due then
		INV.key, INV.at = key, state.logic_frames
		inv_order(inv_held(p))
		INV.scans = INV.scans + 1
		INV.block = inv_block(p, level)
	end
	if event ~= "step" or INV.block ~= INV.sent then
		INV.sent = INV.block
		return INV.block
	end
	return ""
end

-- Per cell the room's collision class and, with a grid entity, its type, variant, State and CollisionClass, else -1
-- (abp_turbo's obs_terrain_content reads the same values).
local function terrain_content_sig(room)
	local parts, k = {}, 0
	for i = 0, room:GetGridSize() - 1 do
		k = k + 1
		parts[k] = room:GetGridCollision(i)
		local g = room:GetGridEntity(i)
		if g then
			parts[k + 1], parts[k + 2], parts[k + 3], parts[k + 4] = g:GetType(), g:GetVariant(), g.State, g.CollisionClass
			k = k + 4
		else
			k = k + 1
			parts[k] = -1
		end
	end
	return table.concat(parts, ",")
end

local function lean_terrain_changed(room, player, force)
	local changed = false
	if force or lean.cells == nil or state.logic_frames - lean.full_at >= LEAN_FULL_EVERY
		or state.logic_frames < lean.full_at then
		local sig = terrain_signature(room, player)
		-- a trapdoor or stairs appearing (the floor's exit after the boss) changes no collision class
		for i = 0, room:GetGridSize() - 1 do
			local g = room:GetGridEntity(i)
			if g then
				local gt = g:GetType()
				if gt == 17 or gt == 18 then sig = sig .. ";" .. gt .. "@" .. i end
			end
		end
		lean.full_at = state.logic_frames
		if force or sig ~= lean.full_sig then
			lean.full_sig = sig
			local cells = {}
			for i = 0, room:GetGridSize() - 1 do
				local c = room:GetGridCollision(i)
				if c ~= 0 and c ~= 4 then cells[#cells + 1] = i end   -- not empty, not a wall
			end
			lean.cells, lean.part_sig = cells, nil
			changed = true
		end
	end
	local parts, cells = {}, lean.cells
	for k = 1, #cells do parts[k] = room:GetGridCollision(cells[k]) end
	for slot = 0, 7 do
		local d = room:GetDoor(slot)
		parts[#parts + 1] = d and d:GetVariant() or -1
	end
	local sig = table.concat(parts, ",")
	if lean.part_sig ~= nil and sig ~= lean.part_sig then changed = true end
	lean.part_sig = sig

	local content = terrain_content_sig(room)
	if lean.content_sig ~= nil and content ~= lean.content_sig then changed = true end
	lean.content_sig = content
	if changed then lean.full_sig = nil end   -- the next full pass re-reads the cells to watch
	return changed
end


local native_lean, native_terrain = nil, nil

if getenv("ABP_OBS_INIT") == "1" and type(abp_native_lean) == "function" and type(abp_native_terrain) == "function"
		and abp_native_player_f == LEAN_PLAYER_F and abp_native_entity_bytes == LEAN_ENTITY_BYTES then
	native_lean, native_terrain = abp_native_lean, abp_native_terrain
end

local pu_arm, pu_take = nil, nil
if native_lean ~= nil and type(abp_pu_arm) == "function" and type(abp_pu_take) == "function" then
	pu_arm, pu_take = abp_pu_arm, abp_pu_take
end
ABP_PU = { available = pu_arm ~= nil, enabled = pu_arm ~= nil and getenv("ISAAC_RL_PU_SKIP") == "1", armed = 0 }

ABP_PU.play = ABP_PU.enabled and getenv("ISAAC_RL_PU_PLAY") == "1"
ABP_PU.play_armed = 0
state.native_obs = math.tointeger(tonumber(getenv("ISAAC_RL_NATIVE_OBS") or "1")) or 1
ABP_NATIVE_OBS = { available = native_lean ~= nil, native = 0, fallbacks = 0, last_fallback = nil, checks = 0,
	mismatches = 0, first = nil }

local native_visible = native_lean ~= nil and type(abp_native_visible) == "function" and abp_native_visible or nil
-- (visible-v3) abp_native_v3(): the v3 frame bytes, or nil, why (abp_v3_native.c)
local native_v3 = native_lean ~= nil and type(abp_native_v3) == "function" and abp_native_v3 or nil

local native_rewinds = native_lean ~= nil and type(abp_native_rewinds) == "function" and abp_native_rewinds or nil
function rewind_block(event)
	if native_rewinds == nil then return "", 0 end
	local n = native_rewinds()
	if event ~= "step" or n ~= lean.rewinds then
		lean.rewinds = n
		return spack("<i4", n), 128
	end
	return "", 0
end
ABP_NATIVE_V3 = { available = native_v3 ~= nil, native = 0, fallbacks = 0, last_fallback = nil, flags = 32, reasons = {} }
-- (the mode lives in the global ABP_NATIVE_VIS.mode: probes switch it in one clone with a lua command)
ABP_NATIVE_VIS = { available = native_visible ~= nil, native = 0, fallbacks = 0, last_fallback = nil, checks = 0,
	mismatches = 0, first = nil, step = 0, mode = math.tointeger(tonumber(getenv("ISAAC_RL_NATIVE_VISIBLE") or "0")) or 0 }

local native_tkey = native_lean ~= nil and type(abp_native_terrain_key) == "function" and abp_native_terrain_key or nil
state.terrain_cache = math.tointeger(tonumber(getenv("ISAAC_RL_TERRAIN_CACHE") or "1")) or 1
ABP_TERRAIN_CACHE = { available = native_tkey ~= nil, hits = 0, builds = 0, checks = 0, mismatches = 0 }

-- The entity part of the lean observation in Lua: (<I2 count .. records, laser blocks, monsters' HP, door-blocking HP,
-- door-blocking count).
local function lean_entities()
	local ents, lasers = {}, {}
	local monsters_hp, blocking_hp, blocking_count = 0, 0, 0
	local whitelist = cfg.effect_whitelist
	for _, e in ipairs(Isaac.GetRoomEntities()) do
		local t = e.Type
		local npc = t >= 10 and t < 1000 and e:ToNPC() or nil
		if npc then
			local hp = e.HitPoints
			if hp > 0 then
				if is_monster(e) then monsters_hp = monsters_hp + hp end
				if e:CanShutDoors() and not e:IsDead() then
					blocking_hp = blocking_hp + hp
					blocking_count = blocking_count + 1
				end
			elseif e:CanShutDoors() and not e:IsDead() then
				blocking_count = blocking_count + 1
			end
		end
		if t ~= 1 and (t ~= 1000 or whitelist[e.Variant]) and e.Visible then
			local kind, flags, hpf, a, b, c, champion = 0, 0, 0.0, 0.0, 0.0, 0.0, -1

			local word, lcos, lsin, llen, lex, ley, lrad, lcirc = 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
			local price = 0
			if t == 2 then
				local x = e:ToTear()
				kind, a, b, c = 1, x.Height, x.FallingSpeed, x.Scale
				word = x.TearFlags
			elseif t == 9 then
				local x = e:ToProjectile()
				kind, a, b, c = 2, x.Height, x.FallingSpeed, x.Scale
				word = x.ProjectileFlags
			elseif t == 7 then
				kind = 3
				local l = laser_record(e)
				lasers[#lasers + 1] = spack("<i8", e.Index) .. pack_laser(e, l)
				pcall(function() word = e:ToLaser().TearFlags end)
				local rad = math.rad(l.angle)
				lcos, lsin, llen, lrad = math.cos(rad), math.sin(rad), l.length, l.radius
				if l.circle then
					lcirc, lex, ley = 1, e.Position.X, e.Position.Y
				else
					lex, ley = l["end"][1], l["end"][2]
				end
			elseif t == TYPE_BOMB then
				kind = 4
			elseif t == 5 then
				kind = 5
				local pk = e:ToPickup()
				price = pk and math.tointeger(pk.Price) or 0
			elseif npc then
				kind = 6
				local boss = e:IsBoss()
				if e:IsEnemy() then flags = flags + 1 end
				if e:IsVulnerableEnemy() then flags = flags + 2 end
				if boss then
					flags = flags + 4
					if e.MaxHitPoints > 0 then hpf = e.HitPoints / e.MaxHitPoints end
				end
				if e:CanShutDoors() and not e:IsDead() then flags = flags + 8 end
				champion = npc:GetChampionColorIdx()
			end
			local spr = e:GetSprite()
			local anim, names = 0, ANIMATIONS[t]
			if names then
				for k = 1, #names do
					if spr:IsPlaying(names[k]) or spr:IsFinished(names[k]) then anim = k; break end
				end
			end
			local pos, vel, sm = e.Position, e.Velocity, e.SizeMulti
			ents[#ents + 1] = spack(LEAN_ENTITY, e.Index, t, e.Variant, e.SubType, pos.X, pos.Y, vel.X, vel.Y, e.Size,
				sm.X, sm.Y, e.EntityCollisionClass, e.GridCollisionClass, e.CollisionDamage, spr:GetFrame(),
				e.FrameCount, kind, flags, anim, B(e.FlipX), champion, hpf, a, b, c, word, lcos, lsin, llen, lex, ley,
				lrad, lcirc, price)
		end
	end
	return spack("<I2", #ents) .. table.concat(ents), lasers, monsters_hp, blocking_hp, blocking_count
end


local function lean_charge(i)
	if type(abp_player_charge) ~= "function" then return 0 end
	return abp_player_charge(i) or 0
end

local function lean_weapons(p)
	local mask = 0
	for w = 0, 10 do
		if p:HasWeaponType(w) then mask = mask | (1 << w) end
	end
	return mask
end

local function lean_players(n_players)
	local players = {}
	for i = 0, n_players - 1 do
		local p = Isaac.GetPlayer(i)
		local pos, vel = p.Position, p.Velocity
		players[#players + 1] = spack(LEAN_PLAYER, p.Index, pos.X, pos.Y, vel.X, vel.Y, p.Size,
			p:GetHearts(), p:GetMaxHearts(), p:GetSoulHearts(), p:GetBlackHearts(), p:GetBoneHearts(),
			p:GetEternalHearts(), p:GetGoldenHearts(), p:GetExtraLives(), p:GetNumCoins(), p:GetNumBombs(),
			p:GetNumKeys(), p.Damage, p.MaxFireDelay, p.ShotSpeed, tear_range(p), p.MoveSpeed, p.Luck, B(p.CanFly),
			p:GetActiveItem(), p:GetActiveCharge(), B(p:GetActiveItem() ~= 0 and not p:NeedsCharge()),
			B(p:GetDamageCooldown() > 0), B(p.ControlsEnabled), p:GetHeadDirection(), p:GetFireDirection(),
			p:GetMovementDirection(), p:GetSprite():GetFrame(), B(p:IsDead() or state.lethal[p.Index] == true),
			p.FireDelay, p:GetDamageCooldown(), lean_charge(i), lean_weapons(p), p:GetPlayerType())
	end
	return players
end

local function lean_doors(room, level)
	local doors = {}
	for slot = 0, 7 do
		local d = room:GetDoor(slot)
		if d and visible_door(d) then
			local pos = d.Position
			local seen = 0
			pcall(function()
				local behind = level:GetRoomByIdx(d.TargetRoomIndex)
				if behind.VisitedCount > 0 then
					seen = behind.Clear and 3 or 1
				end
			end)
			doors[#doors + 1] = spack("<BBBBffi4", slot, B(d:IsOpen()), B(d:IsLocked()), seen, pos.X, pos.Y,
				math.tointeger(d.TargetRoomType) or 0)
		end
	end
	return doors
end

local function hex16(s, at)
	return (s:sub(at, at + 15):gsub(".", function(ch) return string.format("%02x", ch:byte()) end))
end

-- mode 2: one comparison of a native result with the Lua one.
local function native_check(what, equal, native, lua)
	local s = ABP_NATIVE_OBS
	s.checks = s.checks + 1
	if equal then return end
	s.mismatches = s.mismatches + 1
	if s.first ~= nil then return end
	if what == "fixed" then
		local at = 1
		while at <= #native and native:byte(at) == lua:byte(at) do at = at + 1 end
		s.first = string.format("%s frame=%d byte=%d len=%d/%d native=%s lua=%s", what, state.logic_frames, at - 1,
			#native, #lua, hex16(native, at), hex16(lua, at))
	else
		s.first = string.format("%s frame=%d native=%s lua=%s", what, state.logic_frames, native, lua)
	end
end

-- The fixed part in Lua: header .. room .. totals .. players .. doors .. entities .. lasers.
local function lean_fixed_lua(game, room, level, player0, here, extra_flags)
	local n_players = game:GetNumPlayers()
	local tl, br = room:GetTopLeftPos(), room:GetBottomRightPos()
	local players = lean_players(n_players)
	local doors = lean_doors(room, level)
	local ents_blob, lasers, monsters_hp, blocking_hp, blocking_count = lean_entities()
	local flags = (room:IsClear() and 1 or 0) + extra_flags + (game:IsPaused() and 4 or 0)
	return table.concat({
		spack("<I4I4I4BBBB", LEAN_MAGIC, state.logic_frames, game:GetFrameCount(), flags, n_players, #doors, #lasers),
		spack("<i4i4i4i4i4i4i4i4ffff", room:GetType(), room:GetRoomShape(), room:GetGridWidth(), room:GetGridHeight(),
			here, level:GetStage(), room:GetAliveEnemiesCount(), room:GetFrameCount(),
			tl.X, tl.Y, br.X, br.Y),
		spack("<dddd", player0:GetTotalDamageTaken() + state.virtual_hurt, monsters_hp, blocking_hp, blocking_count),
		table.concat(players), table.concat(doors), ents_blob, table.concat(lasers) })
end

local pack_lean, lean_blocks, lean_fixed   -- defined below; lean_profile times pack_lean

-- Diagnostic (the `lean_profile` command; use a throw-away clone: it moves the terrain checks' state): os.clock
-- milliseconds of each part of pack_lean in the current state, n times each.
local function lean_profile(n)
	local game = Game()
	local room, level = game:GetRoom(), game:GetLevel()
	local player0 = Isaac.GetPlayer(0)
	local ms, t = {}, 0
	local function timed(name, f)
		t = os.clock()
		for _ = 1, n do f() end
		ms[name] = 1000 * (os.clock() - t) / n
	end
	timed("players", function() lean_players(game:GetNumPlayers()) end)
	timed("doors", function() lean_doors(room, level) end)
	timed("entities_lua", lean_entities)
	timed("fixed_lua", function() lean_fixed_lua(game, room, level, player0, lean_room_index(level), 0) end)
	timed("terrain_step", function() lean_terrain_changed(room, player0, false) end)
	timed("terrain_full", function() lean.full_at = -100000; lean_terrain_changed(room, player0, false) end)
	timed("room_index", function() lean_room_index(level) end)
	timed("map", function() lean_map(level, lean_room_index(level)) end)
	local mode = state.native_obs
	if native_lean then
		timed("fixed_native", function() native_lean(state.logic_frames, 0) end)
		timed("terrain_native_step", function() native_terrain(state.logic_frames, false) end)
		local k = 0
		timed("terrain_native_full", function() k = k + 100; native_terrain(state.logic_frames + k, false) end)
	end
	for m = 0, (native_lean and 1 or 0) do
		state.native_obs = m
		timed("pack_lean_mode" .. m, function() pack_lean("step") end)
	end
	state.native_obs = mode

	local line = '{"cmd":"step","repeat":4,"move":3,"shoot":2,"bomb":0,"item":0}'
	timed("cmd_json_decode", function() json.decode(line) end)
	local cmd = json.decode(line)
	local held0, trig0 = state.held, state.triggered
	timed("apply_action", function() apply_action(cmd) end)
	timed("push_input", push_input)
	timed("step_prelude", function()
		state.nav = { hit = false, changed = false, min = -1 }
		state.was_clear = Game():GetRoom():IsClear()
	end)
	local payload = pack_lean("step")
	timed("frame_header", function() return "L " .. #payload .. " step " .. state.seq .. "\n" .. payload end)
	-- the terrain block (resent every LEAN_FULL_EVERY logic frames once anything changed): Lua tables, JSON
	timed("terrain_block_tables", function() terrain_record(room, player0, true); grid_records(room) end)
	timed("terrain_block_build", function()
		return spack("<I4s4s4", 1, json.encode(terrain_record(room, player0, true)), json.encode(grid_records(room)))
	end)
	if native_tkey then timed("terrain_key_native", function() native_tkey(false) end) end
	state.held, state.triggered = held0, trig0
	push_input()
	state.terrain_dirty = true
	return ms
end
