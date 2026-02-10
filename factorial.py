"""Utility module providing a recursive factorial function.

The function uses a simple conditional expression to return 1 for
non‑positive inputs (treating 0 and negative numbers as having a factorial
of 1) and otherwise computes ``n * factorial(n-1)`` recursively.

Example:
    >>> from factorial import factorial
    >>> factorial(5)
    120
"""


def factorial(n: int) -> int:
    """Return the factorial of ``n``.

    Args:
        n: A non‑negative integer. Values less than or equal to 1 return 1.

    Returns:
        The product of all integers from 1 to ``n``.
    """
    return 1 if n <= 1 else n * factorial(n - 1)
