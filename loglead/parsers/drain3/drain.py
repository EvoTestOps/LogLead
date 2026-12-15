import functools
import os.path

from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.template_miner_config import TemplateMinerConfig

__all__ = ['DrainTemplateMiner', 'DrainTemplateMinerNoMasking']

# The state files are read from the current directory with jsonpickle, which can run code
# stored in them. So the persistence miners are built on first use, never by an import: else
# a state file planted next to the logs would run even when persistence is not asked for.
_PERSISTENCE_MINERS = {
    'DrainPersistenceTemplateMiner': ('drain3_state.json', 'drain3.ini'),
    'DrainPersistenceTemplateMinerNoMasking': ('drain3_state_no_masking.json', 'drain3_no_masking.ini'),
}

current_script_path = os.path.abspath(__file__)
current_script_directory = os.path.dirname(current_script_path)
ini_location = os.path.join(current_script_directory, 'drain3.ini')
tmc = TemplateMinerConfig()
tmc.load(ini_location)
DrainTemplateMiner = TemplateMiner(config=tmc)


ini_location = os.path.join(current_script_directory, 'drain3_no_masking.ini')
tmc = TemplateMinerConfig()
tmc.load(ini_location)
DrainTemplateMinerNoMasking = TemplateMiner(config=tmc)


@functools.lru_cache(maxsize=None)
def _persistence_miner(name):
    state_file, ini_file = _PERSISTENCE_MINERS[name]
    config = TemplateMinerConfig()
    config.load(os.path.join(current_script_directory, ini_file))
    return TemplateMiner(FilePersistence(state_file), config=config)


def __getattr__(name):
    if name in _PERSISTENCE_MINERS:
        return _persistence_miner(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
