local function fork_clone(cmd)
	state.clone = true
	if tonumber(cmd.alarm) then getenv("ABP_ALARM:" .. math.floor(tonumber(cmd.alarm))) end   -- real seconds it may live
	-- reseed: the clone's global MT starts anew, so clones of one state differ in the game's later random draws
	if tonumber(cmd.reseed) then getenv("ABP_RESEED:" .. math.floor(tonumber(cmd.reseed))) end
	if cmd.lean ~= nil then state.lean = cmd.lean == true end
	state.priv = false
	local gcpause = state.lean and math.tointeger(tonumber(getenv("ISAAC_RL_LUA_GCPAUSE") or "")) or nil
	if gcpause and gcpause > 0 then collectgarbage("setpause", gcpause) end
	state.terrain_dirty = true   -- the clone's first observation carries the terrain: its client may be a new one
	if state.lean_items then   -- items / run mode: and the map and inventory blocks (a restore clone's first observation
		lean.map_key, lean.map_sig, INV.sent = nil, nil, nil   -- is a play's step observation)
	end
	pcall(function() state.client:close() end)
	pcall(function() state.server:close() end)
	state.server = true   -- never accepts: MC_POST_UPDATE only checks that it is set
	state.client = nil
	local c = socket.connect(tostring(cmd.host or cfg.host), math.floor(tonumber(cmd.port) or 0))
	if not c then getenv("ABP_EXIT"); return end
	c:settimeout(nil)
	c:setoption("tcp-nodelay", true)
	state.client = c
	set_native_input(state.lean)   -- needs the connection: without a client the engine reads the real devices
	send({ type = "hello", version = VERSION, engine = "abplus-1.06", clone = true, tag = cmd.tag,
		game_frame = Game():GetFrameCount(), logic_frames = state.logic_frames, turbo = getenv("ABP_FORK_COUNTERS"),
		step_line = true, fork_many = FM_AVAILABLE, items = true, lean_items = state.lean_items, drop = true })
end


local function fork_headless(cmd, i, codes)
	state.clone = true
	if tonumber(cmd.alarm) then getenv("ABP_ALARM:" .. math.floor(tonumber(cmd.alarm))) end   -- real seconds it may live
	pcall(function() state.client:close() end)
	pcall(function() state.server:close() end)
	state.server = true   -- never accepts
	state.client = nil
	state.headless = { batch = i, played = 0, stop = "?", stat = cmd.stat == true }
	state.goal, state.nav = nil, { hit = false, changed = false, min = -1 }
	state.play = { codes = codes, repeats = nil, i = 0, stop_clear = cmd.stop_clear == true,
		stop_room = cmd.stop_room == true, rep = math.max(1, math.floor(tonumber(cmd["repeat"]) or cfg.default_repeat)) }
	play_next()
end

local function fork_many(cmd)
	local batches = cmd.batches
	local ok = FM_AVAILABLE and state.lean and state.native_input and duel.key == nil and type(batches) == "table"
		and #batches > 0
	for _, codes in ipairs(ok and batches or {}) do
		if type(codes) ~= "table" or #codes == 0 then ok = false end
	end
	if not ok then
		send({ type = "error", msg = "fork_many: needs lean mode, native input, abp_turbo ABP_FM and non-empty batches" })
		return false
	end
	if getenv("ABP_FM_OPEN") ~= "1" then
		send({ type = "error", msg = "fork_many: no pipe" })
		return false
	end
	-- self_last: this process plays the last batch itself (no fork for it) and answers at its end; it is no longer in
	-- the state it was cloned in afterwards (the teacher closes it)
	local own = cmd.self_last == true and #batches or nil
	local n = 0
	getenv("ABP_FORK_PURPOSE:" .. (cmd.purpose and tostring(cmd.purpose) or "fork_many"))
	for i, codes in ipairs(batches) do
		if i == own then break end
		local answer = getenv("ABP_FORK")
		if answer == "0" then
			fork_headless(cmd, i, codes)
			return true   -- the clone: its frames run
		elseif answer == nil or answer == "-1" then
			own = nil
			break
		end
		n = n + 1
	end
	if own ~= nil then
		state.headless = { batch = own, played = 0, stop = "?", parent = true, forked = n, stat = cmd.stat == true }
		state.goal, state.nav = nil, { hit = false, changed = false, min = -1 }
		state.play = { codes = batches[own], repeats = nil, i = 0, stop_clear = cmd.stop_clear == true,
			stop_room = cmd.stop_room == true, rep = math.max(1, math.floor(tonumber(cmd["repeat"]) or cfg.default_repeat)) }
		play_next()
		return true   -- its frames run; headless_report answers
	end
	send({ type = "ok", cmd = "fork_many", forked = n, results = getenv("ABP_FM_COLLECT:" .. n) or "" })
	return false
end


local PICKUP_BLOCK = nil   -- { seeds = {InitSeed = true}, places = {{room, x, y}}, contacts = n }
local function pickup_blocked(pickup)
	local b = PICKUP_BLOCK
	if b.seeds[pickup.InitSeed] then return true end
	if #b.places == 0 then return false end
	local here = lean_room_index(Game():GetLevel())
	local pos = pickup.Position
	for _, pl in ipairs(b.places) do
		if pl[1] == here and math.abs(pos.X - pl[2]) < 1 and math.abs(pos.Y - pl[3]) < 1 then return true end
	end
	return false
end
local function pickup_block(cmd)
	local x, y = tonumber(cmd.x), tonumber(cmd.y)
	local p = Isaac.GetPlayer(0)
	if x == nil or y == nil then x, y = p.Position.X, p.Position.Y end
	local want = math.tointeger(tonumber(cmd.subtype))
	local best, best_d = nil, nil
	for _, e in ipairs(Isaac.GetRoomEntities()) do
		if e.Type == EntityType.ENTITY_PICKUP and e.Variant == 100 and (want == nil or e.SubType == want) then
			local d = (e.Position.X - x) ^ 2 + (e.Position.Y - y) ^ 2
			if best_d == nil or d < best_d then best, best_d = e, d end
		end
	end
	if best == nil then return { type = "ok", cmd = "pickup_block", found = 0 } end
	if PICKUP_BLOCK == nil then
		PICKUP_BLOCK = { seeds = {}, places = {}, contacts = 0 }
		mod:AddCallback(ModCallbacks.MC_PRE_PICKUP_COLLISION, function(_, pickup, other, low)
			if PICKUP_BLOCK == nil or other == nil or other.Type ~= EntityType.ENTITY_PLAYER then return nil end
			if pickup.Variant ~= 100 or not pickup_blocked(pickup) then return nil end
			PICKUP_BLOCK.contacts = PICKUP_BLOCK.contacts + 1
			return false
		end)
	end
	PICKUP_BLOCK.seeds[best.InitSeed] = true
	PICKUP_BLOCK.places[#PICKUP_BLOCK.places + 1] = { lean_room_index(Game():GetLevel()), best.Position.X, best.Position.Y }
	return { type = "ok", cmd = "pickup_block", found = 1, seed = best.InitSeed, subtype = best.SubType,
		x = best.Position.X, y = best.Position.Y, contacts = PICKUP_BLOCK.contacts }
end


local step_cmd = { move = 0, shoot = 0, bomb = 0, item = 0, pill = 0, drop = 0 }
local function begin_step_line(rep, move, shoot, bomb, item, pill, drop)
	step_cmd.move, step_cmd.shoot, step_cmd.bomb, step_cmd.item, step_cmd.pill = move, shoot, bomb, item, pill or 0
	step_cmd.drop = drop or 0
	apply_action(step_cmd)
	state.goal = nil
	state.nav = { hit = false, changed = false, min = -1 }
	state.stop_clear = false
	state.was_clear = Game():GetRoom():IsClear()
	if duel.key ~= nil then duel.move, duel.shoot = 0, 0 end
	state.frames_left = math.max(1, rep)
	state.stats.steps = state.stats.steps + 1
	if ABP_PU.enabled and state.frames_left > 1 and state.lean and state.native_input and state.client ~= nil
		and not state.headless and duel.key == nil and state.play == nil then
		pu_arm(state.frames_left - 1)
		ABP_PU.armed = ABP_PU.armed + 1
	end
end

-- One command line; true when the frame loop goes on (a step, play, reset or close), false to wait for the next.
local function handle_command(line)
		if line:byte(1) == 83 then   -- "S": a step line
			local rep, move, shoot, bomb, item, pill, drop = line:match("^S (%d+) (%d+) (%d+) (%d+) (%d+) (%d+) (%d+)$")
			if rep == nil then
				rep, move, shoot, bomb, item, pill = line:match("^S (%d+) (%d+) (%d+) (%d+) (%d+) (%d+)$")
				drop = "0"
			end
			if rep == nil then
				rep, move, shoot, bomb, item = line:match("^S (%d+) (%d+) (%d+) (%d+) (%d+)$")
				pill = "0"
			end
			if rep == nil then
				send({ type = "error", msg = "bad step line" })
				return false
			end
			begin_step_line(math.tointeger(tonumber(rep)), math.tointeger(tonumber(move)),
				math.tointeger(tonumber(shoot)), math.tointeger(tonumber(bomb)), math.tointeger(tonumber(item)),
				math.tointeger(tonumber(pill)), math.tointeger(tonumber(drop or "0")))
			return true
		end
		local ok, cmd = pcall(json.decode, line)
		if not ok or type(cmd) ~= "table" then
			send({ type = "error", msg = "bad json" })
		elseif cmd.cmd == "step" then
			apply_action(cmd)

			local g = cmd.goal
			state.goal = (type(g) == "table" and #g == 3) and { tonumber(g[1]), tonumber(g[2]), tonumber(g[3]) } or nil
			state.nav = { hit = false, changed = false, min = -1 }
			state.stop_clear = cmd.stop_clear == true
			state.was_clear = Game():GetRoom():IsClear()
			if duel.key ~= nil then
				duel.move = math.max(0, math.min(8, math.floor(tonumber(cmd.duel_move) or 0)))
				duel.shoot = math.max(0, math.min(4, math.floor(tonumber(cmd.duel_shoot) or 0)))
			end
			state.frames_left = math.max(1, math.floor(tonumber(cmd["repeat"]) or cfg.default_repeat))
			state.stats.steps = state.stats.steps + 1
			return true
		elseif cmd.cmd == "play" then
			if type(cmd.actions) ~= "table" or #cmd.actions == 0 then
				send({ type = "error", msg = "play: no actions" })
			elseif cmd.repeats ~= nil and (type(cmd.repeats) ~= "table" or #cmd.repeats ~= #cmd.actions) then
				send({ type = "error", msg = "play: repeats must match actions" })
			elseif duel.key ~= nil then
				send({ type = "error", msg = "play: not with the duel NPC" })
			else
				state.goal, state.nav = nil, { hit = false, changed = false, min = -1 }
				state.play = { codes = cmd.actions, repeats = cmd.repeats, i = 0, stop_clear = cmd.stop_clear == true,
					stop_room = cmd.stop_room == true,
					rep = math.max(1, math.floor(tonumber(cmd["repeat"]) or cfg.default_repeat)) }
				play_next()
				return true
			end
		elseif cmd.cmd == "reset" then
			do_reset(cmd)
			return true
		elseif cmd.cmd == "lean" then
			state.lean = cmd.enabled ~= false
			set_native_input(state.lean)
			state.terrain_dirty = true
			send({ type = "ok", cmd = "lean", enabled = state.lean })
		elseif cmd.cmd == "priv" then
			state.priv = cmd.enabled ~= false
			priv_reset()
			send({ type = "ok", cmd = "priv", enabled = state.priv, sent = PRIV.sent, skipped = PRIV.skipped })
		elseif cmd.cmd == "visible_v3" then
			local mode = cmd.mode ~= nil and math.tointeger(tonumber(cmd.mode)) or nil
			if cmd.mode ~= nil and (mode == nil or mode < 0 or mode > 3) then
				send({ type = "error", cmd = "visible_v3", msg = "visible_v3: mode must be 0-3, got " .. tostring(cmd.mode),
					mode = state.visible_v3 })
			else
				if mode ~= nil then state.visible_v3 = mode
				elseif cmd.enabled ~= nil then state.visible_v3 = cmd.enabled == true and 1 or 0 end
				local v = ABP_NATIVE_V3
				send({ type = "ok", cmd = "visible_v3", enabled = state.visible_v3 ~= 0, mode = state.visible_v3,
					native_available = v.available, native = v.native, fallbacks = v.fallbacks, last_fallback = v.last_fallback,
					reasons = v.reasons })
			end
		elseif cmd.cmd == "lean_items" then
			if cmd.enabled ~= nil then
				state.lean_items = cmd.enabled == true
				lean.map_key, lean.map_sig, INV.sent = nil, nil, nil
			end
			send({ type = "ok", cmd = "lean_items", enabled = state.lean_items, scans = INV.scans, checks = INV.checks,
				misses = INV.misses, first_miss = INV.first_miss, ids = inv_ids() })
		elseif cmd.cmd == "lean_profile" then   -- native obs: cost of each part of pack_lean (diagnostic)
			local ok, ms = pcall(lean_profile, math.max(1, math.floor(tonumber(cmd.n) or 100)))
			send(ok and { type = "ok", cmd = "lean_profile", ms = ms } or { type = "error", msg = tostring(ms) })
		elseif cmd.cmd == "native_obs" then   -- native obs: 0 Lua, 1 native when available, 2 check (pack_lean)
			if cmd.mode ~= nil then
				state.native_obs = math.tointeger(tonumber(cmd.mode)) or 1
				state.terrain_dirty = true   -- the paths keep their own terrain state: a full pass resyncs it
			end
			local s = ABP_NATIVE_OBS
			send({ type = "ok", cmd = "native_obs", mode = state.native_obs, available = s.available, checks = s.checks,
				mismatches = s.mismatches, fallbacks = s.fallbacks, last_fallback = s.last_fallback, native = s.native,
				first = s.first, turbo = getenv("ABP_OBS_STATUS") })
		elseif cmd.cmd == "fork_many" then
			if fork_many(cmd) then return true end
		elseif cmd.cmd == "pickup_block" then
			local ok, answer = pcall(pickup_block, cmd)
			send(ok and answer or { type = "error", msg = "pickup_block: " .. tostring(answer) })
		elseif cmd.cmd == "native_step" then   -- native step: 0 off, 1 on when available (see native_step_obs)
			if cmd.mode ~= nil then state.native_step = math.tointeger(tonumber(cmd.mode)) or 1 end
			if cmd.terrain_cache ~= nil then state.terrain_cache = math.tointeger(tonumber(cmd.terrain_cache)) or 1 end
			if cmd.native_visible ~= nil then ABP_NATIVE_VIS.mode = math.tointeger(tonumber(cmd.native_visible)) or 0 end
			local s, tc, v = ABP_NATIVE_STEP, ABP_TERRAIN_CACHE, ABP_NATIVE_VIS
			send({ type = "ok", cmd = "native_step", mode = state.native_step, available = s.available, steps = s.steps,
				lines = s.lines, other = s.other, fallbacks = s.fallbacks, blocks = s.blocks, last_fallback = s.last_fallback,
				turbo = getenv("ABP_OBS_STATUS"), prof = getenv("ABP_STEP_PROF"), terrain_cache = state.terrain_cache,
				-- (G) the native visible block: mode, availability, counts, the first difference in check mode
				native_visible = ABP_NATIVE_VIS.mode, vis_available = v.available, vis_native = v.native, vis_step = v.step,
				vis_fallbacks = v.fallbacks, vis_last_fallback = v.last_fallback, vis_checks = v.checks,
				vis_mismatches = v.mismatches, vis_first = v.first, vis_turbo = getenv("ABP_VIS_STATUS"),
				tc_available = tc.available, tc_hits = tc.hits, tc_builds = tc.builds, tc_checks = tc.checks,
				tc_mismatches = tc.mismatches })
		elseif cmd.cmd == "fork" then
			getenv("ABP_FORK_PURPOSE:" .. (cmd.purpose and tostring(cmd.purpose) or "other"))
			local answer = getenv("ABP_FORK")
			if answer == "0" then
				fork_clone(cmd)
			elseif answer == nil or answer == "-1" then
				send({ type = "error", msg = "fork: " .. (answer == nil and "abp_turbo has no ABP_FORK" or "fork failed") })
			else
				send({ type = "ok", cmd = "fork", pid = tonumber(answer), tag = cmd.tag })
			end
		elseif cmd.cmd == "exec" then
			state.terrain_dirty = true
			Isaac.ExecuteCommand(tostring(cmd.command or ""))
			send({ type = "ok", cmd = "exec" })
		elseif cmd.cmd == "lua" then
			state.terrain_dirty = true
			local lua_ok, result = run_lua(cmd.code)
			if lua_ok then
				send({ type = "ok", cmd = "lua", result = result ~= nil and tostring(result) or nil })
			else
				send({ type = "error", msg = "lua: " .. tostring(result) })
			end
		elseif cmd.cmd == "format" then
			-- 1: JSON observations (default for every new client); 2: binary v2 (pack_obs);
			-- validate: send the JSON observation too, before each binary one.
			state.obs_format = (tonumber(cmd.version) == 2) and 2 or 1
			state.obs_validate = cmd.validate == true
			state.terrain_dirty = true
			send({ type = "ok", cmd = "format", version = state.obs_format, validate = state.obs_validate })
		elseif cmd.cmd == "info" then
			send({ type = "info", info = build_info() })
		elseif cmd.cmd == "profile" then
			-- Cost of each observation component in the current game state (os.clock CPU seconds).
			local n = math.max(1, math.floor(tonumber(cmd.n) or 20))
			local game, room, player = Game(), Game():GetRoom(), Isaac.GetPlayer(0)
			local t, ms = nil, {}
			local function timed(name, f)
				t = os.clock()
				for _ = 1, n do f() end
				ms[name] = 1000 * (os.clock() - t) / n
			end
			timed("players", function() player_record(player) end)
			timed("entities", function()
				for _, e in ipairs(Isaac.GetRoomEntities()) do entity_record(e) end
			end)
			timed("room", function() room_record(game) end)
			timed("grid_doors", function() grid_records(room) end)
			timed("terrain", function() terrain_record(room, player) end)
			local obs = build_obs()
			timed("json_all", function() json.encode(obs) end)
			timed("json_terrain", function() json.encode(obs.terrain) end)
			timed("json_entities", function() json.encode(obs.entities) end)
			timed("build_all", build_obs)
			send({ type = "ok", cmd = "profile", ms = ms, entities = #obs.entities,
				bytes = #json.encode(obs) })
		elseif cmd.cmd == "obs" then
			send_obs("query")
		elseif cmd.cmd == "control" then
			state.control = (cmd.enabled ~= false)
			if not state.control then state.held = {}; state.triggered = {} end
			set_native_input(state.lean)
			send({ type = "ok", cmd = "control", enabled = state.control })
		elseif cmd.cmd == "close" then
			disconnect("close requested")
			return true
		else
			send({ type = "error", msg = "unknown cmd" })
		end
		return false
end

local function wait_command()
	while state.client do
		local line, err = state.client:receive("*l")
		if not line then disconnect(err); return end
		if handle_command(line) then return end
	end
end

-- In a fork_many clone, where its play's observation would be built: the report, then the clone ends. In the parent
-- that played the last batch itself (self_last): the answer with every report, then the next command.
local function headless_report()
	local p = Isaac.GetPlayer(0)
	local dead = p:IsDead() or state.lethal[p.Index] == true
	local h = state.headless
	local line = string.format("%d %.17g %d %d %s", h.batch, p:GetTotalDamageTaken(), dead and 1 or 0, h.played, h.stop)

	if h.parent then
		state.headless = nil
		local res = getenv("ABP_FM_COLLECT:" .. h.forked .. (h.stat and ":w" or "")) or ""
		if h.stat then line = line .. " " .. (getenv("ABP_FORK_TIMES") or "") end
		send({ type = "ok", cmd = "fork_many", forked = h.forked, results = res .. line .. ";" })
		wait_command()
		return
	end
	if h.stat then line = line .. " " .. (getenv("ABP_FORK_TIMES") or "") end
	getenv("ABP_FM_RESULT:" .. line)
	getenv("ABP_EXIT")
end


local native_step = nil
if native_lean ~= nil and type(abp_native_step) == "function" then native_step = abp_native_step end
state.native_step = math.tointeger(tonumber(getenv("ISAAC_RL_NATIVE_STEP") or "1")) or 1
ABP_NATIVE_STEP = { available = native_step ~= nil, steps = 0, lines = 0, other = 0, fallbacks = 0, blocks = 0,
	last_fallback = nil }

local function send_lean_payload(build)
	local ok, payload = pcall(build)
	if not ok then
		log("lean pack failed: " .. tostring(payload))
		return send({ type = "error", msg = "pack: " .. tostring(payload) })
	end
	return send_raw("L " .. #payload .. " step " .. state.seq .. "\n" .. payload)
end

-- In place of send_obs("step") and wait_command(): false when the native step does not apply.
local function native_step_obs()
	local c = state.client
	if native_step == nil or state.native_step ~= 1 or not state.lean or state.native_obs ~= 1 or c == nil
		or next(state.lethal) ~= nil or c:dirty() then
		return false
	end
	local resend, here, clear = native_terrain(state.logic_frames, state.terrain_dirty)
	if resend == nil then return false end
	state.terrain_dirty = false
	state.seq = state.seq + 1
	state.credits = {}
	if state.priv then send_priv(here, clear) end
	local s = ABP_NATIVE_STEP
	local consecutive = s.consecutive
	s.consecutive = false

	local nvis = native_visible ~= nil and ABP_NATIVE_VIS.mode == 1 and state.visible_v3 == 0
	local ok, terrain, map, inv, visible = pcall(lean_blocks, "step", resend, here, clear, nvis)
	if ok and nvis and (terrain ~= "" or map ~= "" or inv ~= "") then visible = visible_block() end
	if not ok or terrain ~= "" or map ~= "" or inv ~= "" or visible ~= "" then
		s.blocks = s.blocks + 1
		local sent = send_lean_payload(function()
			if not ok then error(terrain) end
			local rw, rwf = rewind_block("step")
			return lean_fixed(1, here, (state.visible_v3 ~= 0 and ABP_NATIVE_V3.flags or 32) + (resend and 2 or 0) + (map ~= "" and 8 or 0) + (inv ~= "" and 16 or 0) + rwf) ..
				terrain .. map .. inv .. visible .. rw
		end)
		if sent then wait_command() end
		return true
	end
	local code, a, b, cc, d, e, f, g = native_step(c:getfd(), state.logic_frames, state.seq, consecutive, nvis)
	if nvis and code ~= 0 then ABP_NATIVE_VIS.native, ABP_NATIVE_VIS.step = ABP_NATIVE_VIS.native + 1, ABP_NATIVE_VIS.step + 1 end
	if code == 1 then   -- a step line: (repeat, move, shoot, bomb, item[, pill[, drop]]: a library without them gives nil = 0)
		s.steps, s.lines, s.consecutive = s.steps + 1, s.lines + 1, true
		ABP_NATIVE_OBS.native = ABP_NATIVE_OBS.native + 1
		begin_step_line(a, b, cc, d, e, f, g)
	elseif code == 2 or code == 3 then   -- sent; another kind of command waits in the socket, or a bad step line
		s.steps, s.other = s.steps + 1, s.other + 1
		ABP_NATIVE_OBS.native = ABP_NATIVE_OBS.native + 1
		if code == 3 then send({ type = "error", msg = "bad step line" }) end
		wait_command()
	elseif code == 0 then   -- nothing sent: the native fixed part (or, G, the native visible block) handed over
		s.fallbacks, s.last_fallback = s.fallbacks + 1, a
		if nvis then   -- (the Lua visible block: the step's observation always carries one)
			local vb = visible_input_block()
			if send_lean_payload(function() local rw, rwf = rewind_block("step") return lean_fixed(1, here, 32 + rwf) .. vb .. rw end) then wait_command() end
		elseif send_lean_payload(function() local rw, rwf = rewind_block("step") return lean_fixed(1, here, rwf) .. rw end) then wait_command() end
	else   -- the connection failed
		disconnect(a)
	end
	return true
end

mod:AddCallback(ModCallbacks.MC_POST_NEW_ROOM, function()
	if pu_arm ~= nil then pu_arm(0) end   -- a room change ends the step at its next MC_POST_UPDATE (post-update skip)
	state.room_ready = true
	state.terrain_dirty = true

	if state.frames_left > 0 or state.play ~= nil then
		state.nav.changed = true
		state.goal = nil
	end
end)

mod:AddCallback(ModCallbacks.MC_POST_GAME_STARTED, function(_, from_save)
	state.room_ready = true
end)

local function health_units(p)
	-- Half-heart units that absorb damage before death (Isaac curriculum: red and soul hearts).
	return p:GetHearts() + p:GetSoulHearts() + p:GetEternalHearts() + 2 * p:GetBoneHearts()
end


local function duel_player_damage(p, amount, source)
	local dealt = math.min(amount, health_units(p))
	local me = duel.side[1]
	me.hurt, me.hurt_amount = me.hurt + 1, me.hurt_amount + dealt
	local shot = source and source.Entity
	if shot ~= nil and shot.Type == EntityType.ENTITY_PROJECTILE then
		local key = entity_key(shot)
		if duel.live[2][key] ~= nil then
			duel.hit[2][key] = true
			local n = duel.side[2]
			n.hits, n.damage, n.miss_streak = n.hits + 1, n.damage + dealt, 0
		end
	end
end

mod:AddCallback(ModCallbacks.MC_ENTITY_TAKE_DMG, function(_, entity, amount, flags, source, countdown)
	local p = entity and entity:ToPlayer()
	if not p then
		if entity then
			if duel.key ~= nil and entity_key(entity) == duel.key then
				local result = duel_take_damage(entity, amount, source)
				if result ~= nil then return result end
			end
			if entity:ToNPC() and is_monster(entity) then
				local key = entity_key(entity)
				state.health.monster_hits[key] = (state.health.monster_hits[key] or 0) + math.max(0, amount)
			end
			count_tear_hit(entity, amount, source)
		end
		return nil
	end

	if state.invincible and (state.client or state.headless) then
		state.combat.blocked_hits = state.combat.blocked_hits + 1
		return false
	end
	state.events.damage = state.events.damage + 1
	if duel.key ~= nil and not state.lethal[p.Index] then duel_player_damage(p, amount, source) end
	if cfg.block_lethal and (state.client or state.headless) and p:GetExtraLives() == 0 and amount >= health_units(p) then
		if not state.lethal[p.Index] then
			state.lethal[p.Index] = true
			-- Lethal observations always use lean_fixed_lua, never native_lean.
			if cfg.g6_hurt and p.Index == Isaac.GetPlayer(0).Index then state.virtual_hurt = amount end
			state.combat.player_damage_events = state.combat.player_damage_events + 1
			state.combat.player_damage = state.combat.player_damage + amount
		end
		return false
	end
	return nil
end)
mod:AddCallback(ModCallbacks.MC_POST_FIRE_TEAR, function(_, tear)
	state.events.tears = state.events.tears + 1
	if state.lean then return end   -- nothing resolves the tables below in lean mode
	local key = entity_key(tear)
	state.tears_live[key] = tear
	state.tear_fire[key] = state.logic_frames + 1
	if duel.key ~= nil then
		duel.live[1][key] = tear
		duel.side[1].shots = duel.side[1].shots + 1
	end
end)


mod:AddCallback(ModCallbacks.MC_NPC_UPDATE, function(_, npc)
	if duel.key == nil or entity_key(npc) ~= duel.key then return end
	local pos = npc.Position
	if not duel.active then
		-- The engine updates a new NPC once when it spawns and then not until its spawn phase is over (about 20
		-- frames): it plays from the second of two updates in consecutive frames.
		local frame = state.logic_frames
		local previous = duel.updated
		duel.updated = frame
		if previous == nil or frame - previous ~= 1 then
			npc.Velocity = Vector(0, 0)   -- not the engine's own walk
			return
		end
		duel.active = true
		duel.cooldown = -1      -- the player's fire delay is below 0 by now: both can shoot at once
		duel.last = Vector(pos.X, pos.Y)
	end
	if duel.dead then
		npc.Velocity = Vector(0, 0)
		return
	end
	-- Walls: the part of last frame's displacement that did not happen stops that part of the velocity, as the
	-- player's grid collision does.
	if duel.intended ~= nil then
		local dx, dy = pos.X - duel.last.X, pos.Y - duel.last.Y
		local ix, iy = duel.intended[1], duel.intended[2]
		if math.abs(ix) > 1e-6 then duel.vx = duel.vx * math.max(0, math.min(1, dx / ix)) end
		if math.abs(iy) > 1e-6 then duel.vy = duel.vy * math.max(0, math.min(1, dy / iy)) end
	end
	local vx, vy = duel.vx + duel.kick_x, duel.vy + duel.kick_y
	duel.kick_x, duel.kick_y = 0, 0
	local start_x, start_y = vx, vy   -- the velocity a shot of this frame inherits (the player's at the frame start)
	local u = DUEL_MOVES[duel.move] or DUEL_MOVES[0]
	local ux, uy = u[1], u[2]
	local sx, sy = 0, 0
	for _ = 1, DUEL.substeps do
		sx, sy = sx + vx, sy + vy
		if ux == 0 and uy == 0 then
			vx, vy = vx * DUEL.friction, vy * DUEL.friction
		else
			local along = vx * ux + vy * uy
			local qx, qy = vx - along * ux, vy - along * uy
			along = along * (along >= 0 and DUEL.friction or DUEL.friction_against)
			vx = along * ux + qx * DUEL.friction_side + DUEL.accel * ux
			vy = along * uy + qy * DUEL.friction_side + DUEL.accel * uy
		end
	end
	duel.vx, duel.vy = vx, vy
	duel.intended = { sx, sy }
	duel.last = Vector(pos.X, pos.Y)
	npc.Velocity = Vector(sx / DUEL.engine_factor, sy / DUEL.engine_factor)
	-- Shooting, as the player's fire delay: down by one every frame, a shot when it is below 0 while shooting.
	duel.cooldown = duel.cooldown - 1
	local d = DUEL_SHOTS[duel.shoot]
	if d ~= nil and duel.cooldown < 0 then
		local side = duel.eye * (DUEL.shot_side_min + (DUEL.shot_side_max - DUEL.shot_side_min) * duel.rng:RandomFloat())
		duel.eye = -duel.eye
		local wx, wy = d[1] * DUEL.shot_speed + DUEL.inherit * start_x, d[2] * DUEL.shot_speed + DUEL.inherit * start_y
		-- A tear starts from where the player ends the frame and moves once in the frame it is fired in; a projectile
		-- spawned here moves from the next frame on, so it starts one move and one fall step ahead.
		local x = pos.X + sx + d[1] * DUEL.shot_spawn - d[2] * side + wx
		local y = pos.Y + sy + d[2] * DUEL.shot_spawn + d[1] * side + wy
		local shot = Isaac.Spawn(EntityType.ENTITY_PROJECTILE, 0, 0, Vector(x, y), Vector(wx, wy), npc):ToProjectile()
		local fall = DUEL.shot_falling + 0.1 * (1 - DUEL.shot_falling)   -- a tear's falling speed after its first frame
		shot.Height, shot.FallingSpeed, shot.FallingAccel = DUEL.shot_height + fall, fall, 0
		shot.Size = DUEL.shot_size
		duel.live[2][entity_key(shot)] = shot
		duel.side[2].shots = duel.side[2].shots + 1
		duel.cooldown = DUEL.fire_delay
	end
end, DUEL_TYPE)


mod:AddCallback(ModCallbacks.MC_PRE_TEAR_COLLISION, function(_, tear, other, low)
	if duel.key ~= nil and other ~= nil and not duel.dead and entity_key(other) == duel.key then
		local key = entity_key(tear)
		if not duel.pushed[key] then   -- once per tear
			duel.pushed[key] = true
			duel.kick_x = duel.kick_x + DUEL.knockback * tear.Velocity.X
			duel.kick_y = duel.kick_y + DUEL.knockback * tear.Velocity.Y
		end
	end
	return nil
end)
mod:AddCallback(ModCallbacks.MC_POST_NPC_DEATH, function(_, npc)
	state.events.npc_deaths = state.events.npc_deaths + 1
	if state.lean then return end
	local key = entity_key(npc)
	state.health.deaths[key] = true
	-- IsDead() can turn true a frame before this callback, when update_lineage has already counted
	-- the kill: any member (alive or just gone) marks its death place for its successors.
	if state.lineage[key] ~= nil then
		state.lineage_dying[key] = Vector(npc.Position.X, npc.Position.Y)
		AbpLineageStats.marked = (AbpLineageStats.marked or 0) + 1
	end
end)
mod:AddCallback(ModCallbacks.MC_POST_NPC_INIT, function(_, npc)
	if state.lean then return end
	state.lineage_born[#state.lineage_born + 1] = npc
end)
mod:AddCallback(ModCallbacks.MC_PRE_SPAWN_CLEAN_AWARD, function(_, rng, pos)
	state.events.clears = state.events.clears + 1
	return nil
end)

mod:AddCallback(ModCallbacks.MC_POST_UPDATE, function()
	if pu_take ~= nil then   -- the frames abp_turbo answered for this callback (post-update skip)
		local k = pu_take()
		if k > 0 then state.logic_frames, state.frames_left = state.logic_frames + k, state.frames_left - k end
	end
	state.logic_frames = state.logic_frames + 1
	if not state.lean then update_combat() end
	if not state.bind_attempted then try_bind() end
	if not state.server then return end
	if state.clone and not state.client and not state.headless then getenv("ABP_EXIT") end
	if not state.client and not state.headless then
		try_accept()
		if not state.client then return end
	end
	if next(state.triggered) ~= nil then
		state.triggered = {}
		if state.native_input then push_input() end
	end
	if state.pending_reset then
		if not state.room_ready then return end
		state.settle = state.settle - 1
		if state.settle > 0 then return end
		state.pending_reset = false
		if send_obs("reset") then wait_command() end
		return
	end
	if state.frames_left > 0 then

		local goal = state.goal
		local player = goal ~= nil and Isaac.GetPlayer(0) or nil
		if goal ~= nil and player ~= nil then
			local d = player.Position:Distance(Vector(goal[1], goal[2]))
			if state.nav.min < 0 or d < state.nav.min then state.nav.min = d end
			if d <= goal[3] then state.nav.hit = true end
		end
		if state.nav.hit or state.nav.changed then state.frames_left = 1 end
		if state.stop_clear and not state.was_clear and Game():GetRoom():IsClear() then state.frames_left = 1 end
		state.frames_left = state.frames_left - 1
	end
	if state.frames_left == 0 then
		if state.play ~= nil and play_continue() then return end
		if state.headless then
			headless_report()
			return
		end
		if native_step_obs() then return end
		if send_obs("step") then wait_command() end
	end
end)

log("loaded " .. VERSION .. " port " .. cfg.port .. " (binds on the first logic frame)")
