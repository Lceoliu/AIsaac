local function send_raw(data)
	if not state.client then return false end
	local sent, err = state.client:send(data)
	if not sent then
		log("send failed: " .. tostring(err))
		state.client:close(); state.client = nil
		return false
	end
	return true
end


local PRIV_MAGIC = 0x56495250
local PRIV_CLASS = { [10] = 0, [20] = 1, [30] = 2, [40] = 3, [50] = 4, [51] = 4, [52] = 4, [53] = 4, [54] = 4, [55] = 4,
	[60] = 4, [360] = 4, [70] = 6, [300] = 6, [350] = 7, [100] = 8 }   -- anything else: 5 (other)
local PRIV = { key = nil, floor = nil, here = nil, last = nil, left = {}, spawns = nil, sig = nil, sig2 = nil, sig3 = nil,
	sent = 0, skipped = 0 }
ABP_PRIV = PRIV

local function priv_reset()
	PRIV.key, PRIV.floor, PRIV.here, PRIV.last, PRIV.spawns = nil, nil, nil, nil, nil
	PRIV.sig, PRIV.sig2, PRIV.sig3 = nil, nil, nil
	PRIV.left = {}
end

-- room SafeGridIndex -> pickups per class of its layout's spawn list (once per floor)
local function priv_floor_spawns(rooms)
	local out = {}
	for i = 0, rooms.Size - 1 do
		local r = rooms:Get(i)
		local counts = { 0, 0, 0, 0, 0, 0, 0, 0, 0 }
		local ok = pcall(function()
			local sp = r.Data.Spawns
			for j = 0, sp.Size - 1 do
				local e = sp:Get(j):PickEntry(0)
				if e.Type == 5 then
					local c = (PRIV_CLASS[e.Variant] or 5) + 1
					counts[c] = counts[c] + 1
				end
			end
		end)
		out[r.SafeGridIndex] = ok and counts or nil
	end
	return out
end

local function priv_layout(rooms, here)
	local recs, left, unv = {}, { 0, 0, 0, 0, 0, 0, 0, 0, 0 }, { 0, 0, 0, 0, 0, 0, 0, 0, 0 }
	for i = 0, rooms.Size - 1 do
		local r = rooms:Get(i)
		local gi, safe = r.GridIndex, r.SafeGridIndex
		local visited = r.VisitedCount > 0
		if gi >= 0 and gi < 169 then
			local d = r.Data
			recs[#recs + 1] = spack("<BBBB", gi, d.Shape & 255, d.Type & 255,
				(visited and 1 or 0) + (r.Clear and 2 or 0) + (safe == here and 4 or 0))
		end
		local counts
		if visited then
			counts = safe ~= here and PRIV.left[safe] or nil
			if counts then for c = 1, 9 do left[c] = left[c] + counts[c] end end
		else
			counts = PRIV.spawns[safe]
			if counts then for c = 1, 9 do unv[c] = unv[c] + counts[c] end end
		end
	end
	return spack("<B", #recs) .. table.concat(recs) .. spack("<" .. string.rep("H", 18), left[1], left[2], left[3], left[4], left[5], left[6],
		left[7], left[8], left[9], unv[1], unv[2], unv[3], unv[4], unv[5], unv[6], unv[7], unv[8], unv[9])
end

-- nil when nothing changed since the last frame. here, clear: the room's index and clear state (the native terrain check's
-- when the caller has them, nil otherwise). The first pass over the room's entities only sums (no strings, no packing);
-- the records are built on a change.
local function priv_payload(here, clear)
	local game = Game()
	local level = game:GetLevel()
	local blind = (level:GetCurses() & 64) ~= 0
	local ents = Isaac.GetRoomEntities()
	local hp_sig, pick_sig, total, n_mon = 0.0, 0, 0.0, 0
	for i = 1, #ents do
		local e = ents[i]
		local t = e.Type
		if t == 5 then
			-- (per class a digit of 64; a pedestal's id under the curse on top: a room's pickups fit)
			pick_sig = pick_sig + (1 << (6 * (PRIV_CLASS[e.Variant] or 5)))
			if blind and e.Variant == 100 then pick_sig = pick_sig ~ (e.SubType << 54) end
		elseif t >= 10 and t < 1000 and e:ToNPC() then
			local hp = e.HitPoints
			if hp > 0 and is_monster(e) then
				n_mon = n_mon + 1
				total = total + hp
				hp_sig = hp_sig + hp * n_mon
			end
		end
	end
	if here == nil then
		here, clear = lean_room_index(level), game:GetRoom():IsClear()
	end
	local stage = level:GetStage()
	local key = stage * 1000000 + here * 2 + (clear and 1 or 0)
	if key == PRIV.key and hp_sig == PRIV.sig and pick_sig == PRIV.sig2 and n_mon == PRIV.sig3 then
		PRIV.skipped = PRIV.skipped + 1
		return nil
	end
	PRIV.sig, PRIV.sig2, PRIV.sig3 = hp_sig, pick_sig, n_mon
	PRIV.sent = PRIV.sent + 1
	local npcs, peds, counts = {}, {}, { 0, 0, 0, 0, 0, 0, 0, 0, 0 }
	local n_npc, n_ped = 0, 0
	for i = 1, #ents do
		local e = ents[i]
		local t = e.Type
		if t == 5 then
			local v = e.Variant
			local c = (PRIV_CLASS[v] or 5) + 1
			counts[c] = counts[c] + 1
			if blind and v == 100 and e.SubType > 0 and n_ped < 8 then
				n_ped = n_ped + 1
				peds[n_ped] = spack("<H", e.SubType)
			end
		elseif t >= 10 and t < 1000 and e:ToNPC() and e.HitPoints > 0 and is_monster(e) and n_npc < 32 then
			n_npc = n_npc + 1
			npcs[n_npc] = spack("<ffB", e.HitPoints, e.MaxHitPoints, e:IsBoss() and 1 or 0)
		end
	end
	local layout, flags = "", 0
	if key ~= PRIV.key then
		local rooms = level:GetRooms()
		if stage ~= PRIV.floor then
			PRIV.floor, PRIV.here, PRIV.last, PRIV.left = stage, nil, nil, {}
			PRIV.spawns = priv_floor_spawns(rooms)
		end
		if PRIV.here ~= nil and PRIV.here ~= here then PRIV.left[PRIV.here] = PRIV.last end
		PRIV.here, PRIV.key = here, key
		layout, flags = priv_layout(rooms, here), 1
	end
	PRIV.last = counts
	return spack("<IBBfHHHHHHHHHHH", PRIV_MAGIC, flags, blind and 1 or 0, total, n_npc, n_ped, counts[1], counts[2], counts[3],
		counts[4], counts[5], counts[6], counts[7], counts[8], counts[9]) .. table.concat(npcs) .. table.concat(peds)
		.. layout
end

-- The frame before a lean observation of a connection that asked; a failure is logged and the record goes without one.
local function send_priv(here, clear)
	local ok, payload = pcall(priv_payload, here, clear)
	if not ok then
		log("priv pack failed: " .. tostring(payload))
		priv_reset()   -- (the next one complete)
		return
	end
	if payload ~= nil then send_raw("P " .. #payload .. "\n" .. payload) end
end

local function send_obs_now(event)
	state.seq = state.seq + 1
	if state.lean then
		if state.priv then send_priv() end
		local ok, payload = pcall(pack_lean, event)
		if not ok then
			log("lean pack failed: " .. tostring(payload))
			return send({ type = "error", msg = "pack: " .. tostring(payload) })
		end
		return send_raw("L " .. #payload .. " " .. event .. " " .. state.seq .. "\n" .. payload)
	end
	if state.obs_format == 2 then
		if state.obs_validate then
			-- Validation: the JSON message first, then the binary frame of the same state.
			local msg = { type = "obs", event = event, seq = state.seq, obs = build_obs() }
			if not send(msg) then return false end
		end
		local ok, payload = pcall(pack_obs, event)
		if not ok then
			log("pack failed: " .. tostring(payload))
			return send({ type = "error", msg = "pack: " .. tostring(payload) })
		end
		return send_raw("B " .. #payload .. " " .. event .. " " .. state.seq .. "\n" .. payload)
	end
	local msg = { type = "obs", event = event, seq = state.seq, obs = build_obs() }
	if cfg.privileged then msg.info = build_info() end
	return send(msg)
end


local function send_obs(event)
	local sent = send_obs_now(event)
	if event == "step" then state.credits = {} end
	return sent
end

------------------------------------------------------------------ command loop

local function do_reset(cmd)
	state.held = {}; state.triggered = {}; state.frames_left = 0; state.play = nil
	push_input()
	state.goal, state.nav = nil, { hit = false, changed = false, min = -1 }
	state.stop_clear = false
	state.terrain_dirty = true
	state.stats.resets = state.stats.resets + 1
	zero_events()
	state.pending_reset = true
	state.room_ready = (cmd.wait_room == false)
	state.settle = tonumber(cmd.settle) or 2
	for _, c in ipairs(cmd.commands or {}) do
		Isaac.ExecuteCommand(tostring(c))
	end
end

local function run_lua(code)
	local chunk, err = load(tostring(code or ""), "=abp_lua", "t")
	if not chunk then return false, err end
	return pcall(chunk)
end


local function play_next()
	local p = state.play
	p.i = p.i + 1
	local code = math.floor(tonumber(p.codes[p.i]) or 0)

	apply_action({ move = code % 9, shoot = (code // 9) % 5, bomb = (code // 45) % 2, item = (code // 90) % 2,
		pill = (code // 180) % 2, drop = (code // 360) % 2 })
	state.frames_left = math.max(1, math.floor(tonumber(p.repeats and p.repeats[p.i]) or p.rep))
	state.stats.steps = state.stats.steps + 1
	if ABP_PU.play and state.frames_left > 1 and state.lean and state.native_input and not state.stop_clear
		and (state.client ~= nil or state.headless) and duel.key == nil and state.goal == nil then
		pu_arm(state.frames_left - 1)   -- see ABP_PU.play
		ABP_PU.play_armed = ABP_PU.play_armed + 1
	end
end


local function play_continue()
	local p = state.play
	local player = Isaac.GetPlayer(0)
	local stop = nil
	if player ~= nil and (player:IsDead() or state.lethal[player.Index] == true) then stop = "dead"
	elseif state.nav.changed and p.stop_room then stop = "room"
	elseif p.stop_clear and Game():GetRoom():IsClear() then stop = "clear"
	elseif p.i >= #p.codes then stop = "done" end
	if stop == nil then

		if state.nav.changed then state.nav = { hit = false, changed = false, min = -1 } end
		play_next()
		return true
	end
	state.play = nil
	if state.headless then   -- fork_many: kept for the report, no message
		state.headless.played, state.headless.stop = p.i, stop
	else
		send({ type = "ok", cmd = "play", played = p.i, stop = stop })
	end
	return false
end
