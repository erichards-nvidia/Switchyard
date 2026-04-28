"""Built-in :class:`MiddlewareFactory` implementations.

Importing modules in this package triggers ``register(...)`` side-effects
that populate the global registry. Hosts that want the full set should
import ``nemo_switchyard.foundation.infra.factories`` (this package) at
boot, or call :func:`nemo_switchyard.foundation.infra.discover` to load
everything advertised under the ``nemo_switchyard.middlewares``
entry-point group.
"""

from nemo_switchyard.foundation.infra.factories.passthrough import (
    PassthroughConfig,
    PassthroughFactory,
)

__all__ = ["PassthroughConfig", "PassthroughFactory"]
