"""IsaacBench-ABP: explicitly version the reset recipe, not player progress."""
from pathlib import Path
import os

PROFILE = 'abp-1.06.T1-debug-403-v1'
NO_408 = PROFILE + '-without408'


def check_slot(path):
    # AB+ 09R first section: 404 achievement flags including reserved index zero.
    data=Path(path).read_bytes()
    if (data[:16]!=b'ISAACNGSAVE09R  ' or data[20:32]!=bytes.fromhex('010000009401000094010000')
            or data[32:436]!=b'\0'+b'\1'*403):
        raise ValueError('requires AB+ 09R with achievements 1..403 unlocked')


def init_profile(instance, path):
    """Debug --set-stage skips slot loading. Apply the reference flags, once per offline root.

    Never run the console command on someone's logged-in game. This path is
    reserved for a fresh debug instance inside the networkless Linux runner.
    """
    check_slot(path)
    if (not Path('/.dockerenv').is_file() or len(Path('/proc/net/route').read_text().splitlines())!=1
            or (Path.home()/'.steam').exists() or os.getenv('SteamAppId')):
        raise RuntimeError('requires a dedicated offline AB+ container without Steam')
    bridge = instance.env.bridge
    bridge.reset_mode = 'floor'
    instance.reset(57)
    answer=bridge.lua("return Isaac.ExecuteCommand('achievement *')")
    if answer.strip()!='All achievements unlocked!':
        raise RuntimeError(answer)
    instance.profile = NO_408 if os.getenv('ISAAC_ABP_NO_408')=='1' else PROFILE
