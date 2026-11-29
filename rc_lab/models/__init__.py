from .esn import ESN
from .ag2s_nwn import Ag2SNWN
from .ag2s_nwn_v2 import Ag2SNWNv2

REGISTRY = {
    "esn": ESN,
    "ag2s_nwn": Ag2SNWN,
    "ag2s_nwn_v2": Ag2SNWNv2,
}
