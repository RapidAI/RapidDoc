"""Locks shared by the SDK and cached inference models across document workers."""
from functools import wraps
from threading import RLock


def synchronized(lock):
    def decorate(fn):
        @wraps(fn)
        def guarded(*args, **kwargs):
            with lock:
                return fn(*args, **kwargs)

        return guarded
    return decorate


# A model can initialize other models. Keep acquisition reentrant and never
# hold the cache lock while waiting for an inference stage.
model_cache = RLock()
pdf_preparation = RLock()
