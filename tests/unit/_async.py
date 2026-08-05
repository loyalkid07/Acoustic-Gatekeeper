"""Run coroutine tests without requiring a pytest event-loop plugin."""

from __future__ import annotations

import asyncio
from functools import wraps


def async_test(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        return asyncio.run(function(*args, **kwargs))

    return wrapper
