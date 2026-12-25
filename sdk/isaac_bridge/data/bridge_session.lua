-- AB+ session setup and shared helpers.
local VERSION = "abp-0.2.19"
local mod = RegisterMod("AbpRLBridge", 1)

-- The game ships LuaSocket for both architectures; make sure the 64-bit core is found.
if package and package.cpath then
	package.cpath = "resources/scripts/linux64/?.so;" .. package.cpath
	package.path = "resources/scripts/?.lua;" .. package.path
end
local json = require("json")
local socket_ok, socket = pcall(require, "socket")

local function getenv(name)
	if os and os.getenv then
		local ok, v = pcall(os.getenv, name)
		if ok then return v end
	end
	return nil
end

local FM_AVAILABLE = getenv("ABP_FM_PROBE") == "1"   -- abp_turbo has fork_many's pipe (see fork_many)

local cfg = {
	host = "127.0.0.1",
	port = tonumber(getenv("ISAAC_RL_PORT")) or 27015,
	privileged = (getenv("ISAAC_RL_PRIVILEGED") == "1"),
	engine_velocity = (getenv("ISAAC_RL_ENGINE_VEL") == "1"),
	block_lethal = (getenv("ISAAC_RL_BLOCK_LETHAL") ~= "0"),
	g6_hurt = getenv("ISAAC_RL_G6_HURT") == "1",
	default_repeat = 4,
	effect_whitelist = { [1] = true, [22] = true, [23] = true, [26] = true, [30] = true, [45] = true, [46] = true,
		[51] = true, [53] = true, [55] = true },
}

-- anm2 animation names (analysis/resources/animations-a/anm2/020.000_monstro.anm2; bombs as
-- reported by the Repentance bridge and the Rust simulator).
-- Numeric entity types: the bomb enum is ENTITY_BOMBDROP in AB+ and ENTITY_BOMB in Repentance.
local TYPE_BOMB, TYPE_MONSTRO = 4, 20
local ANIMATIONS = {
	[TYPE_MONSTRO] = { "Walk", "JumpUp", "JumpDown", "Taunt", "Appear", "Death" },
	[TYPE_BOMB] = { "Pulse", "Idle", "Explode" },
}

local A = ButtonAction
local CONTROLLED = {
	[A.ACTION_LEFT] = true, [A.ACTION_RIGHT] = true, [A.ACTION_UP] = true, [A.ACTION_DOWN] = true,
	[A.ACTION_SHOOTLEFT] = true, [A.ACTION_SHOOTRIGHT] = true, [A.ACTION_SHOOTUP] = true, [A.ACTION_SHOOTDOWN] = true,
	[A.ACTION_BOMB] = true, [A.ACTION_ITEM] = true, [A.ACTION_PILLCARD] = true, [A.ACTION_DROP] = true,
}

local TRIGGER_ONCE = { [A.ACTION_DROP] = true }
local TRIGGER_ONCE_ALL = { A.ACTION_ITEM, A.ACTION_PILLCARD, A.ACTION_BOMB }
local MOVE = {
	[0] = {}, [1] = { A.ACTION_UP }, [2] = { A.ACTION_UP, A.ACTION_RIGHT }, [3] = { A.ACTION_RIGHT },
	[4] = { A.ACTION_RIGHT, A.ACTION_DOWN }, [5] = { A.ACTION_DOWN }, [6] = { A.ACTION_DOWN, A.ACTION_LEFT },
	[7] = { A.ACTION_LEFT }, [8] = { A.ACTION_LEFT, A.ACTION_UP },
}
local SHOOT = {
	[0] = {}, [1] = { A.ACTION_SHOOTUP }, [2] = { A.ACTION_SHOOTRIGHT }, [3] = { A.ACTION_SHOOTDOWN }, [4] = { A.ACTION_SHOOTLEFT },
}


local function v3_launch_mode()
	local raw = getenv("ISAAC_RL_VISIBLE_V3") or "0"
	local m = math.tointeger(tonumber(raw))
	if raw ~= "" and (m == nil or m < 0 or m > 3) then
		print("abp_bridge: ISAAC_RL_VISIBLE_V3=" .. raw .. " is not 0-3; visible-v3 off")
		return 0
	end
	return m or 0
end

local state = {
	server = nil, client = nil, seq = 0, bind_attempted = false,
	control = true,
	held = {}, triggered = {}, trigger_used = {},
	frames_left = 0,
	pending_reset = false, room_ready = false, settle = 0,
	stats = { steps = 0, resets = 0 },
	logic_frames = 0,
	events = { damage = 0, tears = 0, npc_deaths = 0, clears = 0 },
	combat = { player_damage_events = 0, player_damage = 0, enemy_damage_events = 0,
		enemy_damage = 0, enemy_damage_fraction = 0, blocking_hp = 0, blocking_points = 0, blocking_count = 0,
		lineage_damage = 0, lineage_kills = 0, lineage_count = 0, lineage_hp = 0, tear_hits = 0, blocked_hits = 0,
		tear_misses = 0, miss_units = 0, miss_streak = 0, monster_damage = 0 },

	health = { players = {}, npcs = {}, deaths = {}, monsters = {}, monster_hits = {} },
	virtual_hurt = 0,
	lethal = {},
	lineage = {}, lineage_hp = {}, lineage_gone = {}, lineage_dying = {}, lineage_born = {},

	tear_hit = {}, invincible = false,

	tears_live = {},

	miss_cap = 0,

	tear_fire = {}, pending_hits = {}, last_hit = {}, credits = {},

	play = nil,

	goal = nil, nav = { hit = false, changed = false, min = -1 },
	stop_clear = false, was_clear = false,
	lean = false,
	priv = false,
	native_input = false,
	lean_items = getenv("ISAAC_RL_LEAN_ITEMS") == "1",

	visible_v3 = v3_launch_mode(),
}


local DOOR_HIDDEN = 7
local function visible_door(d)
	return d:GetVariant() ~= DOOR_HIDDEN
end


local DUEL_TYPE = 11   -- Pacer (11.1); MC_NPC_UPDATE is registered for this type
local DUEL = {
	-- movement per physics sub-step, two per logic frame: pos += v, then v = (the part along the input direction
	-- x friction, or x friction_against when it points against it; the part across x friction_side) + accel x input;
	-- no input: v x friction. Fitted on the player (MoveSpeed 1): largest error 0.003 px/frame.
	friction = 0.8803, friction_against = 0.845, friction_side = 0.78, accel = 0.528, substeps = 2,
	engine_factor = 0.75,   -- the NPC moves 0.75 x the velocity set in MC_NPC_UPDATE in the same frame
	fire_delay = 10,        -- the player's MaxFireDelay: a shot every 11 frames while shooting
	shot_speed = 10.0, inherit = 1.2, shot_spawn = 10.0, shot_side_min = 3.0, shot_side_max = 5.0,
	shot_height = -23.75, shot_falling = 0.13, shot_size = 8.165,
	iframes = 30,           -- damage again 30 frames after a hit (the player: cooldown 60, -2 per frame)
	hp = 21.0, size = 10.0, knockback = 0.3,
}
local DUEL_MOVES = { [0] = { 0, 0 }, { 0, -1 }, { 0.70710678, -0.70710678 }, { 1, 0 }, { 0.70710678, 0.70710678 },
	{ 0, 1 }, { -0.70710678, 0.70710678 }, { -1, 0 }, { -0.70710678, -0.70710678 } }
local DUEL_SHOTS = { [1] = { 0, -1 }, [2] = { 1, 0 }, [3] = { 0, 1 }, [4] = { -1, 0 } }

local function duel_side()
	return { shots = 0, hits = 0, misses = 0, miss_units = 0, miss_streak = 0, damage = 0, hurt = 0, hurt_amount = 0 }
end

-- key: the NPC's entity_key (nil: no duel); vx, vy: its velocity in the player's engine units; intended: the
-- displacement set last frame; hit_frame: logic_frames at its last damage; eye: side of the next shot; kick: tear
-- pushes waiting for the next frame (pushed: the tears that pushed); side[1] the player, side[2] the NPC; live[s]:
-- shots in flight (key -> entity); hit[s]: shots that damaged the other side.
local duel = {}
local function duel_clear()
	duel = { key = nil, active = false, dead = false, move = 0, shoot = 0, cooldown = 0, vx = 0, vy = 0,
		last = nil, intended = nil, hit_frame = nil, updated = nil, eye = 1, rng = nil, kick_x = 0, kick_y = 0, pushed = {},
		side = { duel_side(), duel_side() }, live = { {}, {} }, hit = { {}, {} } }
end
duel_clear()

local function zero_events()
	duel_clear()
	state.events = { damage = 0, tears = 0, npc_deaths = 0, clears = 0 }
	state.combat = { player_damage_events = 0, player_damage = 0, enemy_damage_events = 0,
		enemy_damage = 0, enemy_damage_fraction = 0, blocking_hp = 0, blocking_points = 0, blocking_count = 0,
		lineage_damage = 0, lineage_kills = 0, lineage_count = 0, lineage_hp = 0, tear_hits = 0, blocked_hits = 0,
		tear_misses = 0, miss_units = 0, miss_streak = 0, monster_damage = 0 }
	state.health = { players = {}, npcs = {}, deaths = {}, monsters = {}, monster_hits = {} }
	state.lethal, state.virtual_hurt = {}, 0
	state.lineage, state.lineage_hp, state.lineage_gone = {}, {}, {}
	state.lineage_dying, state.lineage_born = {}, {}
	state.tear_hit, state.invincible, state.tears_live = {}, false, {}
	state.miss_cap = 0
	state.stat_mods = nil
	state.tear_fire, state.pending_hits, state.last_hit, state.credits = {}, {}, {}, {}
end

local function entity_key(e) return tostring(e.Index) .. ':' .. tostring(e.InitSeed) end


local function is_monster(e)
	local t = e.Type
	return t >= 10 and t < 1000 and t ~= 17 and t ~= 33 and t ~= 245 and t ~= 292
end

local function record_enemy_loss(previous, hp)
	local loss = math.max(0, previous.hp - math.max(0, hp))
	if loss > 0 then
		state.combat.enemy_damage_events = state.combat.enemy_damage_events + 1
		state.combat.enemy_damage = state.combat.enemy_damage + loss
		state.combat.enemy_damage_fraction = state.combat.enemy_damage_fraction + loss / previous.max_hp
	end
end


local function blocks_doors(e)
	local v = e.CanShutDoors
	if type(v) == "function" then return v(e) == true end
	return v == true
end

local function join_lineage(e)
	local key = entity_key(e)
	if state.lineage[key] == nil then
		local hp = math.max(0, e.HitPoints)
		state.lineage[key] = hp
		state.lineage_hp[key] = hp
	end
end

-- Death successors. In AB+ the NPCs a death leaves (a Nest's Big Spider or Trite, a Mulligan's
-- flies) are initialised in the frame of the death callback with SpawnerEntity nil, so they are
-- found by frame and place: doors-blocking NPCs initialised in that frame within LINEAGE_RADIUS
-- of where the lineage NPC died. mode 0: none join; 1: all of them join; 2: they join only when
-- the death left exactly one (a transformation), not several (flies released at death).
local LINEAGE_RADIUS = 60

-- The setup chunk (abplus.py ROOM_LUA / ARENA_LUA) calls this once the room is ready: the
-- doors-blocking NPCs alive now are the roster. Returns their number.
function AbpRosterMark(mode)
	state.lineage_mode = tonumber(mode) or 0
	state.lineage, state.lineage_hp, state.lineage_gone = {}, {}, {}
	state.lineage_dying, state.lineage_born = {}, {}
	state.combat.lineage_damage, state.combat.lineage_kills = 0, 0
	state.combat.tear_hits, state.tear_hit = 0, {}
	state.combat.tear_misses, state.combat.miss_units, state.combat.miss_streak = 0, 0, 0
	state.tears_live = {}
	state.tear_fire, state.pending_hits, state.last_hit, state.credits = {}, {}, {}, {}
	local n = 0
	for _, e in ipairs(Isaac.GetRoomEntities()) do
		-- Exists(): the arena setup removes the room's own NPCs in the same frame.
		if e:ToNPC() and e:Exists() and e:CanShutDoors() and not e:IsDead() then
			join_lineage(e)
			n = n + 1
		end
	end
	return n
end

local function in_lineage(e)
	local key = entity_key(e)
	return state.lineage[key] ~= nil and not state.lineage_gone[key]
end


function AbpSetInvincible(on)
	state.invincible = (on == true)
	return state.invincible
end


function AbpSetMissCap(k)
	state.miss_cap = math.max(0, math.floor(tonumber(k) or 0))
	return state.miss_cap
end


local stats_modified = false
function AbpSetStats(speed, damage, shot_speed, tears, range)
	local m = { speed = tonumber(speed) or 0, damage = tonumber(damage) or 0, shot_speed = tonumber(shot_speed) or 0,
		tears = tonumber(tears) or 0, range = tonumber(range) or 0 }
	local any = m.speed ~= 0 or m.damage ~= 0 or m.shot_speed ~= 0 or m.tears ~= 0 or m.range ~= 0
	state.stat_mods = any and m or nil
	local player = Isaac.GetPlayer(0)
	if any or stats_modified then
		player:AddCacheFlags(CacheFlag.CACHE_ALL)
		player:EvaluateItems()
	end
	stats_modified = any
	return string.format("%.4f,%.4f,%.4f,%.4f,%.4f", player.MoveSpeed, player.Damage, player.ShotSpeed,
		player.MaxFireDelay, player.TearHeight)
end

mod:AddCallback(ModCallbacks.MC_EVALUATE_CACHE, function(_, player, flag)
	local m = state.stat_mods
	if not m then return end
	if flag == CacheFlag.CACHE_SPEED then
		player.MoveSpeed = math.max(0.1, player.MoveSpeed + m.speed)
	elseif flag == CacheFlag.CACHE_DAMAGE then
		player.Damage = math.max(0.5, player.Damage + m.damage)
	elseif flag == CacheFlag.CACHE_SHOTSPEED then
		player.ShotSpeed = math.max(0.6, player.ShotSpeed + m.shot_speed)   -- the engine's own floor is 0.6
	elseif flag == CacheFlag.CACHE_FIREDELAY then
		local tears = math.max(0.5, 30 / (player.MaxFireDelay + 1) + m.tears)
		player.MaxFireDelay = math.max(1, math.floor(30 / tears - 1 + 0.5))
	elseif flag == CacheFlag.CACHE_RANGE then
		player.TearHeight = player.TearHeight * (6.5 + m.range) / 6.5
	end
end)


function AbpDuelAttach(e, hp)
	local npc = e and e:ToNPC()
	if npc == nil or e.Type ~= DUEL_TYPE then return "not a duel NPC" end
	duel_clear()
	duel.key = entity_key(e)
	hp = tonumber(hp) or DUEL.hp
	npc.MaxHitPoints, npc.HitPoints = hp, hp
	npc.CollisionDamage = 0
	e.Size = DUEL.size
	e.Mass = Isaac.GetPlayer(0).Mass   -- bodies push each other alike (Pacer 3, player 5)
	npc:AddEntityFlags(EntityFlag.FLAG_NO_STATUS_EFFECTS | EntityFlag.FLAG_NO_KNOCKBACK)
	local rng = RNG()
	rng:SetSeed(e.InitSeed, 35)   -- the shots' side offsets: a function of the (reseeded) spawn
	duel.rng = rng
	return "attached " .. duel.key
end

-- Damage to the duel NPC (MC_ENTITY_TAKE_DMG): the player's damage cooldown and lethal rule; the player's tear that
-- does the damage is a hit. Returns false to cancel the damage, nil to let it through.
local function duel_take_damage(e, amount, source)
	if duel.dead or not duel.active then return false end
	if duel.hit_frame ~= nil and state.logic_frames - duel.hit_frame < DUEL.iframes then return false end
	duel.hit_frame = state.logic_frames
	local hp = math.max(0, e.HitPoints)
	local dealt = math.min(amount, hp)
	local me = duel.side[2]
	me.hurt, me.hurt_amount = me.hurt + 1, me.hurt_amount + dealt
	local shot = source and source.Entity
	if shot ~= nil and shot.Type == EntityType.ENTITY_TEAR then
		local key = entity_key(shot)
		if duel.live[1][key] ~= nil then
			duel.hit[1][key] = true
			local p = duel.side[1]
			p.hits, p.damage, p.miss_streak = p.hits + 1, p.damage + dealt, 0
		end
	end
	if amount >= hp then
		duel.dead = true   -- as the player's lethal hit: cancelled and counted; the NPC stays where it is
		return false
	end
	return nil
end


local function duel_unstick()
	if duel.key == nil or not duel.active then return end
	local e = nil
	for _, x in ipairs(Isaac.GetRoomEntities()) do
		if entity_key(x) == duel.key then e = x; break end
	end
	if e == nil then return end
	local room = Game():GetRoom()
	local width, size = room:GetGridWidth(), room:GetGridSize()
	local r = DUEL.size
	local x, y = e.Position.X, e.Position.Y
	local changed = false
	for _ = 1, 4 do
		local moved = false
		local centre = room:GetGridIndex(Vector(x, y))
		local col, row = centre % width, centre // width
		for dr = -1, 1 do
			for dc = -1, 1 do
				local c, rr = col + dc, row + dr
				local index = rr * width + c
				if c >= 0 and c < width and rr >= 0 and index < size
					and room:GetGridCollision(index) ~= GridCollisionClass.COLLISION_NONE then
					local cell = room:GetGridPosition(index)
					local qx = math.max(cell.X - 20, math.min(x, cell.X + 20))
					local qy = math.max(cell.Y - 20, math.min(y, cell.Y + 20))
					local dx, dy = x - qx, y - qy
					local d = math.sqrt(dx * dx + dy * dy)
					if d < r - 1e-6 then
						if d > 1e-6 then
							x, y = qx + dx / d * r, qy + dy / d * r
						else   -- the centre inside the cell: out along the nearer side
							local ox, oy = 20 + r - math.abs(x - cell.X), 20 + r - math.abs(y - cell.Y)
							if ox < oy then x = x + (x >= cell.X and ox or -ox) else y = y + (y >= cell.Y and oy or -oy) end
						end
						moved, changed = true, true
					end
				end
			end
		end
		if not moved then break end
	end
	if changed then e.Position = Vector(x, y) end
end


local function duel_resolve()
	if duel.key == nil then return end
	for s = 1, 2 do
		local side, live, hit = duel.side[s], duel.live[s], duel.hit[s]
		for key, shot in pairs(live) do
			local ok, alive = pcall(function() return shot:Exists() and not shot:IsDead() end)
			if not ok or not alive then
				live[key] = nil
				if not hit[key] then
					side.misses = side.misses + 1
					side.miss_streak = side.miss_streak + 1
					side.miss_units = side.miss_units + (state.miss_cap > 0 and math.min(side.miss_streak, state.miss_cap)
						or side.miss_streak)
				end
				hit[key] = nil
			end
		end
	end
end


local function count_tear_hit(entity, amount, source)
	if amount <= 0 or source == nil then return end
	local tear = source.Entity
	if tear == nil or tear.Type ~= EntityType.ENTITY_TEAR then return end
	if not entity:ToNPC() or entity:IsDead() or not entity:IsVulnerableEnemy() or not in_lineage(entity) then return end
	local key = entity_key(tear)
	if state.tear_hit[key] then return end
	state.tear_hit[key] = true
	state.combat.tear_hits = state.combat.tear_hits + 1
	state.combat.miss_streak = 0
	local fire, npc = state.tear_fire[key], entity_key(entity)
	local list = state.pending_hits[npc]
	if list == nil then list = {}; state.pending_hits[npc] = list end
	list[#list + 1] = { fire = fire, left = amount, frame = state.logic_frames }
	state.last_hit[npc] = { fire = fire, frame = state.logic_frames }
end


local function credit(fire, field, amount)
	if amount == 0 then return end
	local f = fire or state.logic_frames
	local c = state.credits[f]
	if c == nil then c = { d = 0, k = 0, m = 0 }; state.credits[f] = c end
	c[field] = c[field] + amount
end

local PENDING_FRAMES = 4   -- a hit whose HP loss has not shown up after this many frames is dropped
local KILL_FRAMES = 6      -- a lineage death this soon after a tear hit it is that tear's kill

local function kill_credit(key)
	local h = state.last_hit[key]
	credit(h and state.logic_frames - h.frame <= KILL_FRAMES and h.fire or nil, "k", 1)
end

local function credit_list()
	local frames = {}
	for f in pairs(state.credits) do frames[#frames + 1] = f end
	table.sort(frames)
	local out = {}
	for _, f in ipairs(frames) do
		local c = state.credits[f]
		out[#out + 1] = { f, c.d, c.k, c.m }
	end
	return out
end


local function resolve_tears()
	for key, tear in pairs(state.tears_live) do
		local ok, alive = pcall(function() return tear:Exists() and not tear:IsDead() end)
		if not ok or not alive then
			state.tears_live[key] = nil
			if not state.tear_hit[key] then
				local c = state.combat
				c.tear_misses = c.tear_misses + 1
				c.miss_streak = c.miss_streak + 1
				local units = state.miss_cap > 0 and math.min(c.miss_streak, state.miss_cap) or c.miss_streak
				c.miss_units = c.miss_units + units
				credit(state.tear_fire[key], "m", units)
			end
			state.tear_fire[key] = nil
		end
	end
end

-- HP a lineage NPC lost since last seen, up to its remaining budget.
local function charge_lineage(key, hp)
	local previous = state.lineage_hp[key]
	if previous and hp < previous then
		local loss = math.min(previous - hp, state.lineage[key])
		state.lineage[key] = state.lineage[key] - loss
		state.combat.lineage_damage = state.combat.lineage_damage + loss

		local list, left = state.pending_hits[key], loss
		while list and #list > 0 and left > 0 do
			local p = list[1]
			local take = math.min(p.left, left)
			credit(p.fire, "d", take)
			p.left, left = p.left - take, left - take
			if p.left <= 1e-9 then table.remove(list, 1) end
		end
		if left > 0 then credit(nil, "d", left) end
	end
	state.lineage_hp[key] = hp
end

-- Diagnostics of the successor rule (read through the lua command).
AbpLineageStats = { deaths = 0, born = 0, near = 0, joined = 0, errors = 0, last_error = "" }

-- Successors of this frame's lineage deaths join the lineage (see LINEAGE_RADIUS).
local function resolve_lineage()
	local mode = state.lineage_mode or 0
	if mode > 0 and next(state.lineage_dying) ~= nil then
		local stats = AbpLineageStats
		for _ in pairs(state.lineage_dying) do stats.deaths = stats.deaths + 1 end
		stats.born = stats.born + #state.lineage_born
		local left = {}   -- dying key -> NPCs initialised this frame near where it died
		for _, npc in ipairs(state.lineage_born) do
			local ok, err = pcall(function()
				if npc:Exists() and not npc:IsDead() and blocks_doors(npc) then
					for key, pos in pairs(state.lineage_dying) do
						if npc.Position:Distance(pos) <= LINEAGE_RADIUS then
							left[key] = left[key] or {}
							left[key][#left[key] + 1] = npc
							stats.near = stats.near + 1
							break
						end
					end
				end
			end)
			if not ok then stats.errors = stats.errors + 1; stats.last_error = tostring(err) end
		end
		for _, npcs in pairs(left) do
			if mode == 1 or #npcs == 1 then
				for _, npc in ipairs(npcs) do join_lineage(npc); stats.joined = stats.joined + 1 end
			end
		end
	end
	state.lineage_dying, state.lineage_born = {}, {}
end


local function rejoin_lineage(e)
	local key = entity_key(e)
	if state.lineage_gone[key] and not state.health.deaths[key] then
		local hp = math.max(0, e.HitPoints)
		state.lineage[key], state.lineage_hp[key], state.lineage_gone[key] = hp, hp, nil
		AbpLineageStats.rejoined = (AbpLineageStats.rejoined or 0) + 1
	end
end

local function update_lineage()
	local mode = state.lineage_mode or 0
	if mode > 0 then
		for _, e in ipairs(Isaac.GetRoomEntities()) do
			if e:ToNPC() and e:Exists() and not e:IsDead() and blocks_doors(e) then

				if mode == 3 then join_lineage(e) end
				rejoin_lineage(e)
			end
		end
	end
	local seen, count, hp_total = {}, 0, 0
	for _, e in ipairs(Isaac.GetRoomEntities()) do
		if e:ToNPC() and in_lineage(e) then
			local key = entity_key(e)
			seen[key] = true
			local dead = e:IsDead() or state.health.deaths[key]
			local hp = dead and 0 or math.max(0, e.HitPoints)
			charge_lineage(key, hp)
			if dead then
				state.lineage_gone[key] = true
				state.combat.lineage_kills = state.combat.lineage_kills + 1
				kill_credit(key)
			else
				count = count + 1
				hp_total = hp_total + hp
			end
		end
	end
	for key in pairs(state.lineage) do
		if not seen[key] and not state.lineage_gone[key] then
			-- Left the room: a death this frame is a kill, anything else only ends the tracking.
			if state.health.deaths[key] then
				charge_lineage(key, 0)
				state.combat.lineage_kills = state.combat.lineage_kills + 1
				kill_credit(key)
			end
			state.lineage_gone[key] = true
		end
	end
	state.combat.lineage_count = count
	state.combat.lineage_hp = hp_total

	for key, list in pairs(state.pending_hits) do
		while #list > 0 and state.logic_frames - list[1].frame > PENDING_FRAMES do table.remove(list, 1) end
		if #list == 0 then state.pending_hits[key] = nil end
	end
end

-- Settled health every logic frame (same definition as 0.2.0).
local function update_combat()
	local game = Game()
	resolve_lineage()
	resolve_tears()
	duel_unstick()
	duel_resolve()
	for i = 0, game:GetNumPlayers() - 1 do
		local p = Isaac.GetPlayer(i)
		local total = p:GetTotalDamageTaken()
		local previous = state.health.players[i]
		if previous and total > previous then
			state.combat.player_damage_events = state.combat.player_damage_events + 1
			state.combat.player_damage = state.combat.player_damage + total - previous
		end
		state.health.players[i] = total
	end
	local current, monsters = {}, {}
	local blocking_hp, blocking_points, blocking_count = 0, 0, 0
	for _, e in ipairs(Isaac.GetRoomEntities()) do
		if e:ToNPC() and e:CanShutDoors() and not e:IsDead() then
			blocking_hp = blocking_hp + math.max(0, e.HitPoints)
			blocking_points = blocking_points + math.ceil(5 * math.max(0, e.MaxHitPoints) ^ 0.2)
			blocking_count = blocking_count + 1
		end
		if e:ToNPC() and e:IsEnemy() and e.MaxHitPoints > 0 then
			local key = entity_key(e)
			local previous = state.health.npcs[key]
			local hp = e:IsDead() and 0 or math.max(0, e.HitPoints)
			if previous then record_enemy_loss(previous, hp) end
			current[key] = { hp = hp, max_hp = previous and previous.max_hp or e.MaxHitPoints }
		end

		if e:ToNPC() and is_monster(e) then
			local key = entity_key(e)
			local hp = math.max(0, e.HitPoints)
			local previous = state.health.monsters[key]
			if previous and hp < previous then state.combat.monster_damage = state.combat.monster_damage + (previous - hp) end
			monsters[key] = hp
		end
	end
	for key, previous in pairs(state.health.npcs) do
		if not current[key] and state.health.deaths[key] then record_enemy_loss(previous, 0) end
	end

	for key, previous in pairs(state.health.monsters) do
		if not monsters[key] and state.health.deaths[key] then
			state.combat.monster_damage = state.combat.monster_damage + math.min(previous, state.health.monster_hits[key] or 0)
		end
	end
	state.health.monsters, state.health.monster_hits = monsters, {}
	update_lineage()
	state.health.npcs = current
	state.health.deaths = {}
	state.combat.blocking_hp = blocking_hp
	state.combat.blocking_points = blocking_points
	state.combat.blocking_count = blocking_count
end

local function log(msg)
	Isaac.DebugString("[AbpRLBridge] " .. tostring(msg))
end

------------------------------------------------------------------ network

local function send(tbl)
	if not state.client then return false end
	local ok, payload = pcall(json.encode, tbl)
	if not ok then log("encode failed: " .. tostring(payload)); return false end
	local sent, err = state.client:send(payload .. "\n")
	if not sent then
		log("send failed: " .. tostring(err))
		state.client:close(); state.client = nil
		return false
	end
	return true
end

local function disconnect(reason)
	if state.clone then getenv("ABP_EXIT") end
	log("client disconnected: " .. tostring(reason))
	if state.client then state.client:close() end
	state.client = nil
	state.held = {}; state.triggered = {}; state.frames_left = 0; state.pending_reset = false
	state.play = nil
	if state.native_input then
		getenv("ABP_INPUT_OFF")
		state.native_input = false
	end
end


local function write_port_file(port)
	local path = getenv("ISAAC_RL_PORT_FILE")
	if not path or path == "" or not io or not io.open then return end
	local ok, f = pcall(io.open, path .. ".tmp", "w")
	if not ok or not f then log("port file " .. path .. " not written"); return end
	f:write(tostring(port) .. "\n")
	f:close()
	local renamed, res = false, nil
	if os and os.rename then renamed, res = pcall(os.rename, path .. ".tmp", path) end
	if not (renamed and res) then log("port file " .. path .. " not renamed") end
end

local function try_bind()
	state.bind_attempted = true
	if not socket_ok then
		log("luasocket unavailable (" .. tostring(socket) .. "); start the game with --luadebug. Bridge disabled.")
		return
	end
	local server, err = socket.bind(cfg.host, cfg.port, 1)
	if not server and (getenv("ISAAC_RL_PORT_FILE") or "") ~= "" then
		log("bind failed on " .. cfg.host .. ":" .. cfg.port .. " (" .. tostring(err) .. "); binding a free port")
		server, err = socket.bind(cfg.host, 0, 1)
		if server then
			local _, p = server:getsockname()
			cfg.port = tonumber(p) or cfg.port
		end
	end
	if not server then
		log("bind failed on " .. cfg.host .. ":" .. cfg.port .. " (" .. tostring(err) .. "). Bridge disabled.")
		return
	end
	server:settimeout(0)
	state.server = server
	write_port_file(cfg.port)
	log("listening on " .. cfg.host .. ":" .. cfg.port .. " (" .. VERSION .. ")")
end

local function try_accept()
	if not state.server or state.clone then return end
	local c = state.server:accept()
	if c then
		c:settimeout(nil)
		c:setoption("tcp-nodelay", true)
		state.client = c
		state.obs_format, state.obs_validate, state.terrain_dirty = 1, false, true
		log("client connected on port " .. cfg.port)
		send({ type = "hello", version = VERSION, engine = "abplus-1.06", port = cfg.port,
			privileged = cfg.privileged, game_frame = Game():GetFrameCount(), logic_frames = state.logic_frames,
			step_line = true, fork_many = FM_AVAILABLE, items = true, lean_items = state.lean_items, drop = true })
	end
end

------------------------------------------------------------------ actions


local function push_input()
	if not state.native_input then return end
	local h, t = 0, 0
	for a in pairs(state.held) do h = h | (1 << a) end
	for a in pairs(state.triggered) do t = t | (1 << a) end
	getenv("ABP_INPUT:" .. h .. ":" .. t)
end

local function trigger_once_mask()
	local m = 0
	for a in pairs(TRIGGER_ONCE) do m = m | (1 << a) end
	return m
end

-- ISAAC_RL_TRIGGER_ONCE=1 / ABP_SET_TRIGGER_ONCE(all): ITEM, PILLCARD, BOMB answered once per press too (see
-- TRIGGER_ONCE); the native input gets the same set (ABP_INPUT_ONCE:<mask>)
function ABP_SET_TRIGGER_ONCE(all)
	for _, a in ipairs(TRIGGER_ONCE_ALL) do TRIGGER_ONCE[a] = all and true or nil end
	if state.native_input then getenv("ABP_INPUT_ONCE:" .. trigger_once_mask()) end
	return trigger_once_mask()
end
if getenv("ISAAC_RL_TRIGGER_ONCE") == "1" then ABP_SET_TRIGGER_ONCE(true) end

local function set_native_input(on)
	if on and state.client and state.control then
		local mask = 0
		for a in pairs(CONTROLLED) do mask = mask | (1 << a) end
		state.native_input = getenv("ABP_INPUT_ON:" .. mask) == "1"
		if state.native_input then getenv("ABP_INPUT_ONCE:" .. trigger_once_mask()) end
		push_input()
	else
		if state.native_input then getenv("ABP_INPUT_OFF") end
		state.native_input = false
	end
end

local function apply_action(cmd)
	local held = {}
	for _, a in ipairs(MOVE[tonumber(cmd.move) or 0] or {}) do held[a] = true end
	for _, a in ipairs(SHOOT[tonumber(cmd.shoot) or 0] or {}) do held[a] = true end
	if tonumber(cmd.bomb) == 1 then held[A.ACTION_BOMB] = true end
	if tonumber(cmd.item) == 1 then held[A.ACTION_ITEM] = true end
	if tonumber(cmd.pill) == 1 then held[A.ACTION_PILLCARD] = true end
	if tonumber(cmd.drop) == 1 then held[A.ACTION_DROP] = true end
	local trig = {}
	for a in pairs(held) do
		if not state.held[a] then trig[a] = true end
	end
	state.held = held
	state.triggered = trig
	state.trigger_used = {}
	push_input()
end

mod:AddCallback(ModCallbacks.MC_INPUT_ACTION, function(_, entity, hook, action)
	if not (state.client or state.headless) or not state.control then return nil end
	if entity == nil then return nil end
	if not CONTROLLED[action] then return nil end
	local player = entity:ToPlayer()
	if not player then return nil end
	if hook == InputHook.IS_ACTION_PRESSED then
		return state.held[action] == true
	elseif hook == InputHook.IS_ACTION_TRIGGERED then
		if state.triggered[action] ~= true then return false end
		if TRIGGER_ONCE[action] then   -- (the first query of the press only: see TRIGGER_ONCE)
			if state.trigger_used[action] then return false end
			state.trigger_used[action] = true
		end
		return true
	elseif hook == InputHook.GET_ACTION_VALUE then
		return state.held[action] and 1.0 or 0.0
	end
	return nil
end)

------------------------------------------------------------------ observation

local function sprite_anim(spr, etype)
	local names = ANIMATIONS[etype]
	if not names then return nil end
	for _, name in ipairs(names) do
		local ok, current = pcall(function() return spr:IsPlaying(name) or spr:IsFinished(name) end)
		if ok and current then return name end
	end
	return nil
end

local function vec(v) return { v.X, v.Y } end

local function tear_range(p)
	local ok, height = pcall(function() return p.TearHeight end)
	if ok and type(height) == "number" and height < 0 then return 260 * height / -23.75 end
	return 260
end
