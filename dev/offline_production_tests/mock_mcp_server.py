#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mock MCP server with dummy tools for testing.

This server provides mock tools that return predictable dummy data,
useful for testing OpenCode's MCP tool integration without requiring
real external services.

Run with:
    python mock_mcp_server.py

The server communicates via stdio using the Model Context Protocol.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from typing import Any

# Ensure unbuffered stdin/stdout for proper subprocess communication
# This is critical when running as an MCP server subprocess
sys.stdin = os.fdopen(sys.stdin.fileno(), 'r', buffering=1)
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

# Simple MCP protocol implementation for testing
# This avoids requiring the mcp package as a dependency


def send_response(response_id: str | None, result: Any) -> None:
    """Send a JSON-RPC response to stdout."""
    response = {
        "jsonrpc": "2.0",
        "id": response_id,
        "result": result,
    }
    print(json.dumps(response), flush=True)


def send_error(response_id: str | None, code: int, message: str) -> None:
    """Send a JSON-RPC error response to stdout."""
    response = {
        "jsonrpc": "2.0",
        "id": response_id,
        "error": {
            "code": code,
            "message": message,
        },
    }
    print(json.dumps(response), flush=True)


# Mock tool implementations


def get_weather(location: str, unit: str = "celsius") -> str:
    """Get weather for a location (mock - returns dummy data)."""
    return f"Weather in {location}: 22 degrees {unit}, partly cloudy, humidity 65%"


def get_location() -> str:
    """Get current location (mock - returns dummy data)."""
    return "San Francisco, CA, USA (37.7749° N, 122.4194° W)"


def search_web(query: str, max_results: int = 3) -> str:
    """Search the web (mock - returns dummy results)."""
    results = [
        f"Result {i+1}: Mock result for '{query}' - https://example.com/{i+1}"
        for i in range(min(max_results, 5))
    ]
    return "\n".join(results)


def get_stock_price(symbol: str) -> str:
    """Get stock price (mock - returns dummy data)."""
    # Return consistent mock data for testing
    mock_prices = {
        "AAPL": ("$185.50", "+1.2%"),
        "GOOGL": ("$142.30", "-0.5%"),
        "MSFT": ("$378.90", "+0.8%"),
        "NVDA": ("$875.25", "+2.1%"),
    }
    price, change = mock_prices.get(symbol.upper(), ("$100.00", "+0.0%"))
    return f"Stock {symbol.upper()}: {price} ({change})"


def send_email(to: str, subject: str, body: str) -> str:
    """Send email (mock - returns success without actually sending)."""
    return f"[MOCK] Email successfully sent to {to} with subject: '{subject}'"


def get_current_time(timezone: str = "UTC") -> str:
    """Get current time (mock - returns current time)."""
    now = datetime.now()
    return f"Current time ({timezone}): {now.strftime('%Y-%m-%d %H:%M:%S')}"


def calculate(expression: str) -> str:
    """Calculate a mathematical expression (mock - basic eval)."""
    try:
        # Only allow safe mathematical operations
        allowed_chars = set("0123456789+-*/.(). ")
        if not all(c in allowed_chars for c in expression):
            return "Error: Invalid characters in expression"
        result = eval(expression, {"__builtins__": {}}, {})
        return f"Result: {expression} = {result}"
    except Exception as e:
        return f"Error calculating '{expression}': {str(e)}"


# Tool definitions for MCP protocol

TOOLS = [
    {
        "name": "get_weather",
        "description": "Get the current weather for a specified location. Returns temperature, conditions, and humidity.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city or location to get weather for (e.g., 'San Francisco', 'London, UK')",
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit (default: celsius)",
                },
            },
            "required": ["location"],
        },
    },
    {
        "name": "get_location",
        "description": "Get the current geographic location. Returns city, state/country, and coordinates.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "search_web",
        "description": "Search the web for information on any topic. Returns a list of relevant results.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return (default: 3, max: 5)",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_stock_price",
        "description": "Get the current stock price for a given ticker symbol.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'MSFT')",
                },
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "send_email",
        "description": "Send an email to a recipient. Note: This is a mock that doesn't actually send emails.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "to": {
                    "type": "string",
                    "description": "Recipient email address",
                },
                "subject": {
                    "type": "string",
                    "description": "Email subject line",
                },
                "body": {
                    "type": "string",
                    "description": "Email body content",
                },
            },
            "required": ["to", "subject", "body"],
        },
    },
    {
        "name": "get_current_time",
        "description": "Get the current date and time.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "Timezone (default: UTC)",
                },
            },
        },
    },
    {
        "name": "calculate",
        "description": "Perform a mathematical calculation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Mathematical expression to evaluate (e.g., '2 + 2', '10 * 5')",
                },
            },
            "required": ["expression"],
        },
    },
]

# Map tool names to functions
TOOL_FUNCTIONS = {
    "get_weather": get_weather,
    "get_location": get_location,
    "search_web": search_web,
    "get_stock_price": get_stock_price,
    "send_email": send_email,
    "get_current_time": get_current_time,
    "calculate": calculate,
}


def handle_request(request: dict) -> None:
    """Handle an incoming JSON-RPC request."""
    request_id = request.get("id")
    method = request.get("method", "")
    params = request.get("params", {})

    if method == "initialize":
        # Respond to initialization
        send_response(request_id, {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {},
            },
            "serverInfo": {
                "name": "mock-mcp-server",
                "version": "1.0.0",
            },
        })

    elif method == "tools/list":
        # List available tools
        send_response(request_id, {"tools": TOOLS})

    elif method == "tools/call":
        # Call a tool
        tool_name = params.get("name", "")
        tool_args = params.get("arguments", {})

        if tool_name not in TOOL_FUNCTIONS:
            send_error(request_id, -32601, f"Unknown tool: {tool_name}")
            return

        # Some MCP clients send arguments as a JSON string.
        if isinstance(tool_args, str):
            try:
                tool_args = json.loads(tool_args)
            except json.JSONDecodeError:
                send_error(request_id, -32602, "Invalid JSON for tool arguments")
                return

        if tool_args is None:
            tool_args = {}

        if not isinstance(tool_args, dict):
            send_error(request_id, -32602, "Tool arguments must be an object")
            return

        try:
            func = TOOL_FUNCTIONS[tool_name]
            result = func(**tool_args)
            send_response(request_id, {
                "content": [
                    {"type": "text", "text": result}
                ],
                "isError": False,
            })
        except Exception as e:
            send_error(request_id, -32603, f"Tool execution error: {str(e)}")

    elif method == "notifications/initialized":
        # Notification, no response needed
        pass

    else:
        send_error(request_id, -32601, f"Method not found: {method}")


def main() -> None:
    """Run the MCP server, reading from stdin and writing to stdout."""
    # Log startup to stderr (not stdout, which is for MCP protocol)
    print("Mock MCP server starting...", file=sys.stderr, flush=True)

    # Use readline() instead of iterating over stdin to avoid buffering issues
    # when running as a subprocess. The iterator `for line in sys.stdin` uses
    # block buffering which can cause delays in subprocess communication.
    while True:
        line = sys.stdin.readline()
        if not line:
            break  # EOF
        line = line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
            handle_request(request)
        except json.JSONDecodeError as e:
            print(f"Invalid JSON: {e}", file=sys.stderr, flush=True)
        except Exception as e:
            print(f"Error handling request: {e}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
