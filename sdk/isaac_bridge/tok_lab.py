TRANSPLANT_LUA = """
local p = Isaac.GetPlayer(0)
local cfg = Isaac.GetItemConfig()
local done = 0
for _, id in ipairs({{{ids}}}) do
  local charge = 0
  pcall(function()
    local c = cfg:GetCollectible(id)
    if c ~= nil and c.Type == ItemType.ITEM_ACTIVE then charge = c.MaxCharges end
  end)
  p:AddCollectible(id, charge, true)
  done = done + 1
end
return string.format('%d|%.6f|%.6f|%.6f|%.6f|%.6f|%d|%d', done, p.Damage, p.MaxFireDelay, p.ShotSpeed, p.TearHeight,
  p.MoveSpeed, p:GetCollectibleCount(), p:GetHearts())
"""


def transplant_lua(items):
    """The Lua chunk that gives the player of the current state these collectibles."""
    return TRANSPLANT_LUA.format(ids=', '.join(str(int(i)) for i in items))
