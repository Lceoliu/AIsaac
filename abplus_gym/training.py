"""Training session over the bridge: IsaacBridgeEnv whose server sends both hello and an initial
observation on accept. The AB+ environment (abplus.AbplusTrainingEnv) builds its resets on it.
"""
from .env import BridgeError, IsaacBridgeEnv


class IsaacTrainingEnv(IsaacBridgeEnv):
    def connect(self):
        hello = super().connect()
        self._expect_obs()
        return hello


__all__ = ['BridgeError', 'IsaacTrainingEnv']
