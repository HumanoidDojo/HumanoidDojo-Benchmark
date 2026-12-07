"""Compatibility entry point for the shared source/runtime R10 shopping cart."""
from humanoidbench.r10_cart import *
from humanoidbench import r10_cart as _implementation


def __getattr__(name):
    return getattr(_implementation, name)
