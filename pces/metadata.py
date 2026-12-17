"""Common identity for every execution route of the PCES solver."""
from functools import wraps

VERSION = 'source'


def result_metadata(mode):
    """Identify the solver interface and the route taken by this query."""
    def decorate(function):
        @wraps(function)
        def call(*args, **kwargs):
            result = function(*args, **kwargs)
            result['method'] = 'pces'
            result['solver_version'] = VERSION
            result['execution_mode'] = mode
            result['execution_route'] = result.get('strategy') or mode
            return result
        return call
    return decorate
