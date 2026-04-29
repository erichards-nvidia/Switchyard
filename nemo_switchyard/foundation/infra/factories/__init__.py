"""Built-in :class:`MiddlewareFactory` implementations.

Importing modules in this package triggers ``register(...)`` side-effects
that populate the global registry. Hosts that want the full set should
import ``nemo_switchyard.foundation.infra.factories`` (this package) at
boot, or call :func:`nemo_switchyard.foundation.infra.discover` to load
everything advertised under the ``nemo_switchyard.middlewares``
entry-point group.
"""

from nemo_switchyard.foundation.infra.backends.backend_tier import (
    BackendFormat,
    BackendTier,
)
from nemo_switchyard.foundation.infra.factories.passthrough import (
    PassthroughConfig,
    PassthroughFactory,
)
from nemo_switchyard.foundation.infra.factories.random_routing import (
    RandomRoutingConfig,
    RandomRoutingFactory,
)
from nemo_switchyard.foundation.infra.factories.random_routing_igw import (
    RandomRoutingIGWConfig,
    RandomRoutingIGWFactory,
)
from nemo_switchyard.foundation.infra.factories.translate import (
    TranslateConfig,
    TranslateFactory,
)
from nemo_switchyard.foundation.usage_cases.intake_sink import (
    IntakeSinkConfig,
    IntakeSinkFactory,
)

__all__ = [
    "BackendFormat",
    "BackendTier",
    "IntakeSinkConfig",
    "IntakeSinkFactory",
    "PassthroughConfig",
    "PassthroughFactory",
    "RandomRoutingConfig",
    "RandomRoutingFactory",
    "RandomRoutingIGWConfig",
    "RandomRoutingIGWFactory",
    "TranslateConfig",
    "TranslateFactory",
]
