"""NemoSwitchyardServer - server layer wrapping a NemoSwitchyard instance.

NemoSwitchyardServer owns all server concerns: endpoints, FastAPI app creation,
and uvicorn execution. NemoSwitchyard (the core) stays pure as a library object.
"""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from nemo_switchyard.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig


logger = logging.getLogger(__name__)


class NemoSwitchyardServer:
    """
    Server layer that wraps a NemoSwitchyard instance and serves it over HTTP.

    NemoSwitchyardServer owns all server concerns:
    - Composable endpoint modules (API surface)
    - FastAPI application creation
    - Uvicorn execution

    The core NemoSwitchyard stays pure (strategies + completion API only),
    so it can also be used as a library without any server dependencies.

    Example:

    ```python
    # Library mode -- no server
    switchyard = NemoSwitchyard(strategies=[...])
    response = await switchyard.acompletion(model="gpt-4", messages=[...])

    # Server mode
    switchyard = NemoSwitchyard(strategies=[...])
    server = NemoSwitchyardServer(
        switchyard=switchyard,
        endpoints=[HealthEndpoint(), OpenAIChatEndpoint()],
        config=NemoSwitchyardServerConfig(host="0.0.0.0", port=4000),
    )
    server.serve()
    ```
    """

    def __init__(
        self,
        switchyard: NemoSwitchyard,
        endpoints: list[NemoSwitchyardEndpoint],
        config: NemoSwitchyardServerConfig | None = None,
    ) -> None:
        """
        Initialize the server.

        Args:
            switchyard: The NemoSwitchyard instance (strategies + completion API).
            endpoints: List of composable endpoint modules to register.
            config: Transport configuration (host, port). Defaults to 0.0.0.0:4000.
        """
        self.switchyard = switchyard
        self.endpoints = endpoints
        self.config = config or NemoSwitchyardServerConfig()

    def create_app(self) -> FastAPI:
        """
        Create and configure the FastAPI application.

        Returns:
            Configured FastAPI application instance.
        """
        server = self

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
            """Application lifespan manager for startup/shutdown."""
            # Store references in app state for endpoint handlers
            app.state.server = server
            app.state.proxy = server.switchyard

            strategy_names = [type(s).__name__ for s in server.switchyard.strategies]
            endpoint_names = [ep.name for ep in server.endpoints]
            logger.info(
                f"NemoSwitchyard server ready with strategies: "
                f"{strategy_names}, "
                f"endpoints: {endpoint_names}"
            )

            yield

            # Shutdown: Cleanup strategies that have shutdown methods
            logger.info("Shutting down NemoSwitchyard server...")
            for strategy in server.switchyard.strategies:
                if hasattr(strategy, "shutdown") and callable(strategy.shutdown):
                    try:
                        logger.info(f"Shutting down strategy: {type(strategy).__name__}")
                        strategy.shutdown()
                    except Exception as e:
                        logger.error(f"Error shutting down {type(strategy).__name__}: {e}")

        app = FastAPI(
            title="NemoSwitchyard Server",
            description=(
                "Intelligent LLM routing proxy server. "
                "Supports composable endpoint modules for OpenAI, Anthropic, and more."
            ),
            version="0.1.0",
            lifespan=lifespan,
        )

        # Add CORS middleware for browser-based clients
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # Register all composable endpoint modules
        for endpoint in self.endpoints:
            endpoint.register(app)
            logger.info(f"Registered endpoint: {endpoint.name}")

        # Also register endpoints contributed by strategies
        for strategy in self.switchyard.strategies:
            endpoint = strategy.get_endpoint()
            if endpoint is not None:
                endpoint.register(app)
                logger.info(f"Registered strategy-contributed endpoint: {endpoint.name}")

        return app

    def serve(self, reload: bool = False) -> None:
        """
        Run the server using uvicorn.

        Args:
            reload: Enable auto-reload for development.
        """
        logger.info(f"Starting NemoSwitchyard server on {self.config.host}:{self.config.port}")

        app = self.create_app()

        # Note: reload=True with an app object requires the app to be importable
        # from a module. For full reload support, use uvicorn CLI.
        uvicorn.run(
            app,
            host=self.config.host,
            port=self.config.port,
            log_level="info",
            reload=reload,
        )
