"""PCES: exact decisions under budgeted signed group withdrawals.

``solve`` and ``prepare`` select the integrated certificate, search and
time-reserved compilation policy. The explicit profile and conditioning
interfaces use the same local compiler, recovery links and original-row audit.
"""
from .metadata import VERSION as __version__
from .model import validate_and_freeze, audit
from .compiler import Limits, ResourceLimit, Unsupported, Infeasible
from .solver import (compile_profile, solve_profile, solve_many_profile,
                     solve_lazy, Prepared)
from .automatic import Session, prepare, solve, solve_many, solve_search
from .conditioning import solve_conditioned, find_cutset

__all__ = [
    '__version__', 'validate_and_freeze', 'audit', 'Limits', 'ResourceLimit',
    'Unsupported', 'Infeasible', 'Session', 'prepare', 'solve', 'solve_many',
    'Prepared', 'compile_profile', 'solve_profile', 'solve_many_profile',
    'solve_search', 'solve_lazy', 'solve_conditioned', 'find_cutset',
]
