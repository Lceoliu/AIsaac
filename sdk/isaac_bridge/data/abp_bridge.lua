-- Same lexical closure as the engine callbacks; parts share local helpers, not globals.
local file = assert(os.getenv("ABP_LUA"))
local directory = assert(file:match("^(.*/)"))
local chunks = {}
for _, unit in ipairs({"session", "world", "lean", "visible", "transport", "control"}) do
    local f = assert(io.open(directory .. "bridge_" .. unit .. ".lua", "rb"))
    chunks[#chunks+1] = f:read("*a")
    f:close()
end
return assert(load(table.concat(chunks, "\n"), "@" .. file, "t"))()
