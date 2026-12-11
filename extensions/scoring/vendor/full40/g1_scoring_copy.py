"""Detached scoring evidence copies with a fast path for JSON containers.

Retain deepcopy's aliases/cycles and delegate non-JSON objects to the standard
library. Numeric arrays and caller-defined evidence keep their usual semantics.
"""
from copy import deepcopy as _deepcopy

_ATOMIC = {str, int, float, bool, type(None), bytes, complex}


def copy_evidence(value, memo=None):
    kind = type(value)
    if kind in _ATOMIC:
        return value
    if memo is None:
        memo = {}
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if kind is dict:
        result = {}
        memo[identity] = result
        for key, item in value.items():
            result[key if type(key) is str else copy_evidence(key, memo)] = copy_evidence(item, memo)
        return result
    if kind is list:
        result = []
        memo[identity] = result
        result.extend(copy_evidence(item, memo) for item in value)
        return result
    return _deepcopy(value, memo)
