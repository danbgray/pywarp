"""A gate for functions known to give wrong answers."""

from functools import wraps


class NotReliableError(NotImplementedError):
    """Raised by a function whose answers are known to be wrong."""


def not_reliable(reason):
    """Make a function raise ``NotReliableError``, giving ``reason``.

    The body is kept for the rewrite in 0.3.0.
    """
    def gate(function):
        @wraps(function)
        def refuse(*args, **kwargs):
            raise NotReliableError(
                f"{function.__name__} is switched off because {reason}. It is being rewritten "
                "for pywarp 0.3.0. The metric functions and energy_tensor can be used."
            )
        return refuse
    return gate
