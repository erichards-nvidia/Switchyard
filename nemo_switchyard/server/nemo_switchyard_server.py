"""FastAPI application and server launcher for NemoSwitchyard."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from nemo_switchyard.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig


logger = logging.getLogger(__name__)


def create_app(
    proxy: NemoSwitchyard,
    config: NemoSwitchyardServerConfig,
) -> FastAPI:
    """
    Create and configure the FastAPI application.
    
    Args:
        proxy: The NemoSwitchyard instance to use for handling requests.
        config: Server configuration including composable endpoint modules.
        
    Returns:
        Configured FastAPI application instance.
    """
    
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        """Application lifespan manager for startup/shutdown."""
        # Store the proxy instance and config in app state
        app.state.proxy = proxy
        app.state.config = config
        
        strategy_names = [type(s).__name__ for s in proxy.strategies]
        endpoint_names = [ep.name for ep in config.endpoints]
        logger.info(
            f"NemoSwitchyard server ready with strategies: "
            f"{strategy_names}, "
            f"endpoints: {endpoint_names}"
        )
        
        yield
        
        # Shutdown: Cleanup strategies that have shutdown methods
        logger.info("Shutting down NemoSwitchyard server...")
        for strategy in proxy.strategies:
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
    for endpoint in config.endpoints:
        endpoint.register(app)
        logger.info(f"Registered endpoint: {endpoint.name}")

    # Also register endpoints contributed by strategies
    for strategy in proxy.strategies:
        endpoint = strategy.get_endpoint()
        if endpoint is not None:
            endpoint.register(app)
            logger.info(f"Registered strategy-contributed endpoint: {endpoint.name}")
    
    return app


def run_server(
    proxy: NemoSwitchyard,
    config: NemoSwitchyardServerConfig,
    reload: bool = False,
) -> None:
    """
    Run the NemoSwitchyard server using uvicorn.
    
    Args:
        proxy: The NemoSwitchyard instance to use for handling requests.
        config: Server configuration.
        reload: Enable auto-reload for development (note: reload with app object has limitations).
    """
    logger.info(f"Starting NemoSwitchyard server on {config.host}:{config.port}")
    
    # Create the app with the provided proxy
    app = create_app(proxy, config)
    
    # Run with uvicorn
    # Note: reload=True with an app object requires the app to be importable from a module
    # For full reload support, use uvicorn CLI or pass app as string "module:app"
    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        log_level="info",
        reload=reload,
    )
