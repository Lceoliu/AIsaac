"""IsaacRL AB+ SDK. Import isaac_bridge.isaac_gym to register the Gym."""
import os

__version__ = "0.3.0.dev1"
# The decoder selects its wire mode once, at import, before an engine is launched.
os.environ.setdefault("ISAAC_RL_VISIBLE_V3", "2")
