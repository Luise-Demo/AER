"""JSON compatibility facade: localize historical absolute paths on read only."""
import json as _json
from typing import Any
from .local_artifacts import relocate

def loads(*args: Any, **kwargs: Any) -> Any:
    return relocate(_json.loads(*args, **kwargs))

def load(*args: Any, **kwargs: Any) -> Any:
    return relocate(_json.load(*args, **kwargs))

def __getattr__(name: str) -> Any:
    return getattr(_json, name)
