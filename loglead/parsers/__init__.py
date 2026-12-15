__all__ = ['AELParser', 'BrainParser', 'IPLoMParser', 'IPLoMLLMParser', 'LenmaTemplateManager', 'PL_IPLoMParser',
           'SpellParser', 'DrainTemplateMiner', 'DrainTemplateMinerNoMasking']
import logging
from .AEL.AEL import AELParser

logger = logging.getLogger(__name__)

try:
    from .bert.bertembedding import BertEmbeddings
    __all__.append('BertEmbeddings')
except Exception as e:
    logger.debug(f"Could not import BertEmbeddings because of: {e}")
from .Brain.Brain import BrainParser
from .drain3.drain import DrainTemplateMiner, DrainTemplateMinerNoMasking
from .iplom.IPLoM import IPLoMParser
from .lenma.lenma import LenmaTemplateManager
from .pl_iplom.pl_iplom import PL_IPLoMParser
from .pyspell.spell import SpellParser
from .iplom_llm.iplom_llm import IPLoMLLMParser


def __getattr__(name):
    # Not imported above: building these reads a state file, see drain3/drain.py.
    if name in ('DrainPersistenceTemplateMiner', 'DrainPersistenceTemplateMinerNoMasking'):
        from .drain3 import drain
        return getattr(drain, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
