"""Universal Sensory Intelligence Engine (USIE).

Zero-disk-frame, single-decode dual-pipe audiovisual perception with
asynchronous cross-modal event fusion, SQLite persistent multimodal memory,
zero-dependency stdio MCP server, and free-first AI provider adapters.
"""
from .core.config import PROFILES, Profile, get_profile
from .core.engine import USIEEngine
from .core.probe import MediaInfo, probe_media
from .core.streamer import ClipPayload, slice_clip

__version__ = "0.10.1"
__all__ = [
    "USIEEngine",
    "MediaInfo",
    "probe_media",
    "Profile",
    "PROFILES",
    "get_profile",
    "ClipPayload",
    "slice_clip",
    "__version__",
]
