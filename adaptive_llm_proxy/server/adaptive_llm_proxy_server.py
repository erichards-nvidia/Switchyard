"""FastAPI application and server launcher for AdaptiveLLMProxy."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ..adaptive_llm_proxy import AdaptiveLLMProxy
from .adaptive_llm_proxy_server_config import AdaptiveLLMProxyServerConfig, ApiFormat
from .endpoints import openai_router, anthropic_router


logger = logging.getLogger(__name__)


def create_app(config: AdaptiveLLMProxyServerConfig) -> FastAPI:
    """
    Create and configure the FastAPI application.
    
    Args:
        config: Server configuration including proxy settings.
        
    Returns:
        Configured FastAPI application instance.
    """
    
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        """Application lifespan manager for startup/shutdown."""
        # Startup: Initialize the proxy
        logger.info("Initializing AdaptiveLLMProxy...")
        proxy = AdaptiveLLMProxy(config.proxy_config)
        app.state.proxy = proxy
        app.state.config = config
        
        logger.info(
            f"AdaptiveLLMProxy initialized with strategies: "
            f"{[s.value for s in config.proxy_config.strategies]}, "
            f"api_format: {config.api_format.value}"
        )
        
        yield
        
        # Shutdown: Cleanup if needed
        logger.info("Shutting down AdaptiveLLMProxy server...")
    
    app = FastAPI(
        title="AdaptiveLLMProxy Server",
        description=(
            "Intelligent LLM routing proxy server. "
            "Supports OpenAI/LiteLLM and Anthropic API formats."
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
    
    # Include API router based on configured format
    if config.api_format == ApiFormat.OPENAI:
        app.include_router(openai_router, tags=["OpenAI Compatible"])
        endpoint_info = "/v1/chat/completions (OpenAI/LiteLLM)"
    else:
        app.include_router(anthropic_router, tags=["Anthropic Compatible"])
        endpoint_info = "/v1/messages (Anthropic)"
    
    # Health check endpoint
    @app.get("/health")
    async def health_check() -> dict[str, str]:
        """Health check endpoint."""
        return {"status": "healthy"}
    
    # Info endpoint
    @app.get("/")
    async def info() -> dict[str, str | list[str]]:
        """Server information endpoint."""
        return {
            "name": "AdaptiveLLMProxy Server",
            "version": "0.1.0",
            "api_format": config.api_format.value,
            "strategies": [s.value for s in config.proxy_config.strategies],
            "endpoint": endpoint_info,
        }
    
    return app


def run_server(
    config: AdaptiveLLMProxyServerConfig,
    reload: bool = False,
) -> None:
    """
    Run the AdaptiveLLMProxy server using uvicorn.
    
    Args:
        config: Server configuration.
        reload: Enable auto-reload for development.
    """
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    
    logger.info(f"Starting AdaptiveLLMProxy server on {config.host}:{config.port}")
    
    # Create the app
    app = create_app(config)
    
    # Run with uvicorn
    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        log_level="info",
    )
