"""Request-local inclusive stage timings; no text, paths, or credentials recorded."""
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

_current = ContextVar('shelf_stage_timings', default=None)


def timed(stage):
    def decorate(function):
        @wraps(function)
        def call(*args, **kwargs):
            timings = _current.get()
            if timings is None:
                return function(*args, **kwargs)
            started = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                timings[stage] = timings.get(stage, 0.0) + (perf_counter() - started) * 1000
        return call
    return decorate


def profile_request(function):
    @wraps(function)
    def call(*args, **kwargs):
        timings = {}
        token = _current.set(timings)
        started = perf_counter()
        try:
            result = function(*args, **kwargs)
            if isinstance(result, dict):
                timings['complete_response'] = (perf_counter() - started) * 1000
                result['timings_ms'] = {name: round(value, 3) for name, value in timings.items()}
            return result
        finally:
            _current.reset(token)
    return call
