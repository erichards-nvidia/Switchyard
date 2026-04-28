"""NemoSwitchyardServer - server layer wrapping a switchyard instance.

NemoSwitchyardServer owns all server concerns: endpoints, FastAPI app creation,
and uvicorn execution.  Works with both V1 ``NemoSwitchyard`` and V2
``SwitchyardV2`` — the server dispatches via ``switchyard.state_key`` and
``switchyard.iter_components()`` rather than assuming a particular shape.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from typing import Any, ClassVar, Protocol, runtime_checkable

# Import OpenAI exceptions for error mapping.
# These are always available since openai is a required dependency.
import openai
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint
from nemo_switchyard.server.server_config import NemoSwitchyardServerConfig


@runtime_checkable
class ServableSwitchyard(Protocol):
    """Shape required of any switchyard hosted by ``NemoSwitchyardServer``.

    Both V1 ``NemoSwitchyard`` and V2 ``SwitchyardV2`` implement this
    protocol.  Extension points — state key, component iteration — are
    intentionally explicit so the server can stay version-agnostic.
    """

    #: Attribute name under which the server stashes this instance on
    #: ``app.state``.  Endpoint handlers read it back via
    #: ``request.app.state.<state_key>``.
    state_key: ClassVar[str]

    def iter_components(self) -> Iterable[Any]:
        """Yield chain components for shutdown hooks and endpoint contribution."""
        ...

logger = logging.getLogger(__name__)


def _build_error_response(
    status_code: int,
    message: str,
    error_type: str,
    code: str,
    upstream_body: Any = None,
) -> JSONResponse:
    """Build a JSON error response in OpenAI-compatible format.

    If the upstream API returned a structured error body, forward it directly
    so clients get the richest possible detail (e.g. retry-after headers,
    specific validation errors, etc.).
    """
    # If the upstream body already contains an "error" dict, forward it as-is
    # but ensure our status code is set correctly on the HTTP response.
    if isinstance(upstream_body, dict) and "error" in upstream_body:
        return JSONResponse(status_code=status_code, content=upstream_body)

    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "code": code,
            }
        },
    )


def _register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers that map upstream exceptions to HTTP status codes.

    This ensures that exceptions thrown anywhere in the strategy chain are
    propagated to clients with correct HTTP semantics rather than being
    flattened to a generic 500.

    Mapping:
        openai.APITimeoutError        -> 504 Gateway Timeout
        openai.APIConnectionError     -> 502 Bad Gateway
        openai.APIStatusError         -> forward upstream status code (401, 403, 404, 429, ...)
        openai.APIError               -> 500 (base class fallback)
        asyncio.TimeoutError          -> 504 Gateway Timeout
        ValueError                    -> 400 Bad Request
        Exception (anything else)     -> 500 Internal Server Error
    """

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        status_code = 500
        error_type = "server_error"
        error_message = str(exc)
        exc_class = type(exc).__name__
        upstream_body: Any = None

        # --- OpenAI SDK exceptions (most specific first) ---
        if isinstance(exc, openai.APITimeoutError):
            status_code = 504
            error_type = "timeout_error"

        elif isinstance(exc, openai.APIConnectionError):
            status_code = 502
            error_type = "connection_error"

        elif isinstance(exc, openai.APIStatusError):
            # Covers AuthenticationError (401), RateLimitError (429),
            # NotFoundError (404), PermissionDeniedError (403),
            # BadRequestError (400), UnprocessableEntityError (422),
            # InternalServerError (>=500), etc.
            status_code = exc.status_code
            error_type = type(exc).__name__
            # Forward the upstream error body when available
            if hasattr(exc, "body") and exc.body:
                upstream_body = exc.body

        elif isinstance(exc, openai.APIError):
            # Base OpenAI API error (shouldn't normally reach here)
            status_code = 500
            error_type = type(exc).__name__

        # --- Generic Python exceptions ---
        elif isinstance(exc, asyncio.TimeoutError):
            status_code = 504
            error_type = "timeout_error"
            error_message = error_message or "Request timed out"

        elif isinstance(exc, ValueError):
            status_code = 400
            error_type = "invalid_request_error"

        # --- Fallback: check for status_code attribute (litellm, etc.) ---
        elif hasattr(exc, "status_code"):
            code = getattr(exc, "status_code", None)
            if isinstance(code, int) and 400 <= code < 600:
                status_code = code
                error_type = type(exc).__name__

        logger.error(
            "Request failed: %s: %s (mapped to HTTP %d)",
            exc_class,
            exc,
            status_code,
            exc_info=True,
        )

        return _build_error_response(
            status_code=status_code,
            message=error_message,
            error_type=error_type,
            code=exc_class,
            upstream_body=upstream_body,
        )


class NemoSwitchyardServer:
    """
    Server layer that wraps a switchyard instance and serves it over HTTP.

    Works with both V1 ``NemoSwitchyard`` and V2 ``SwitchyardV2`` — any
    object matching the ``ServableSwitchyard`` protocol (``state_key`` +
    ``iter_components()``) can be hosted.

    NemoSwitchyardServer owns all server concerns:
    - Composable endpoint modules (API surface)
    - FastAPI application creation
    - Uvicorn execution

    The switchyard stays pure as a library object with no server
    dependencies of its own.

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
        switchyard: ServableSwitchyard,
        endpoints: list[NemoSwitchyardEndpoint],
        config: NemoSwitchyardServerConfig | None = None,
    ) -> None:
        """
        Initialize the server.

        Args:
            switchyard: Any ``ServableSwitchyard`` — ``NemoSwitchyard`` (V1)
                or ``SwitchyardV2``.  The server dispatches via the
                instance's ``state_key`` and ``iter_components()``.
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
            # Store references in app state for endpoint handlers.
            # The state key (e.g. "proxy" for V1, "switchyard_v2" for V2)
            # comes from the switchyard itself.
            app.state.server = server
            setattr(app.state, server.switchyard.state_key, server.switchyard)

            components = list(server.switchyard.iter_components())
            component_names = [type(c).__name__ for c in components]
            endpoint_names = [ep.name for ep in server.endpoints]
            logger.info(
                f"NemoSwitchyard server ready with components: "
                f"{component_names}, "
                f"endpoints: {endpoint_names}"
            )

            # Startup: V2 RequestProcessor / ResponseProcessor expose an
            # optional ``async def startup(self) -> None`` lifecycle hook
            # (default no-op). Run it for any component that defines one
            # so processors backed by ``ResourceCache`` can acquire shared
            # resources before serving the first request. Sync legacy
            # ``startup()`` is also tolerated via ``iscoroutine``.
            import inspect

            for component in components:
                startup = getattr(component, "startup", None)
                if not callable(startup):
                    continue
                try:
                    result = startup()
                    if inspect.iscoroutine(result):
                        await result
                except Exception as e:
                    logger.error(
                        f"Error starting {type(component).__name__}: {e}"
                    )
                    raise

            yield

            logger.info("Shutting down NemoSwitchyard server...")
            for component in components:
                shutdown = getattr(component, "shutdown", None)
                if not callable(shutdown):
                    continue
                try:
                    logger.info(f"Shutting down component: {type(component).__name__}")
                    result = shutdown()
                    if inspect.iscoroutine(result):
                        await result
                except Exception as e:
                    logger.error(
                        f"Error shutting down {type(component).__name__}: {e}"
                    )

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
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # Register global exception handlers so upstream errors (auth, rate-limit,
        # timeout, connection, etc.) are propagated with correct HTTP status codes.
        _register_exception_handlers(app)

        # Register all composable endpoint modules
        for endpoint in self.endpoints:
            endpoint.register(app)
            logger.info(f"Registered endpoint: {endpoint.name}")

        # Also register endpoints contributed by components (strategies in V1,
        # processors/backend/translator in V2) that expose ``get_endpoint()``.
        for component in self.switchyard.iter_components():
            get_endpoint = getattr(component, "get_endpoint", None)
            if not callable(get_endpoint):
                continue
            endpoint = get_endpoint()
            if endpoint is not None:
                endpoint.register(app)
                logger.info(
                    f"Registered component-contributed endpoint: {endpoint.name}"
                )

        return app

    def serve(self, reload: bool = False) -> None:
        """
        Run the server using uvicorn.

        For ``workers > 1``, uses :mod:`gunicorn` with uvicorn worker class
        to fork multiple processes from the current state — no import-string
        gymnastics needed.

        Args:
            reload: Enable auto-reload for development.
        """
        workers = self.config.workers
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        if workers > 1 and reload:
            raise ValueError("--reload is not supported with --workers > 1")

        logger.info(
            f"Starting NemoSwitchyard server on {self.config.host}:{self.config.port}"
            + (f" with {workers} workers" if workers > 1 else ""),
        )

        if workers > 1:
            self._serve_multiworker(workers)
        else:
            app = self.create_app()
            uvicorn.run(
                app,
                host=self.config.host,
                port=self.config.port,
                log_level="info",
                reload=reload,
            )

    def _serve_multiworker(self, workers: int) -> None:
        """Fork *workers* uvicorn processes from the current process state.

        Creates the app in the parent, then forks. Each child binds to the
        same port via ``SO_REUSEPORT`` — the kernel load-balances across them.
        """
        import multiprocessing
        import signal
        import socket

        app = self.create_app()
        host = self.config.host
        port = self.config.port

        def _worker() -> None:
            """Each forked child creates its own socket and runs uvicorn."""
            import asyncio

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            sock.bind((host, port))
            sock.listen(65535)
            sock.setblocking(False)

            config = uvicorn.Config(app, log_level="info")
            server = uvicorn.Server(config)

            async def _serve() -> None:
                config.load()
                server.lifespan = config.lifespan_class(config)
                await server.startup(sockets=[sock])
                if server.started:
                    await server.main_loop()
                await server.shutdown(sockets=[sock])

            asyncio.run(_serve())

        processes: list[multiprocessing.Process] = []
        for i in range(workers):
            p = multiprocessing.Process(target=_worker, daemon=True)
            p.start()
            processes.append(p)
            logger.info(f"Worker {i + 1}/{workers} started (pid {p.pid})")

        def _shutdown(signum: int, frame: Any) -> None:
            for p in processes:
                p.terminate()

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        for p in processes:
            p.join()
