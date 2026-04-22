"""Foundation layer — typed chat request/response hierarchy and pure translation functions.

This subpackage holds the protocol-agnostic building blocks used across the rest
of the library:

- ``chat_request`` — typed request hierarchy (OpenAI, Responses, Anthropic)
- ``chat_response`` — typed response hierarchy (streaming and non-streaming)
- ``translation`` — pure format-conversion functions and typed translation engines
- ``usage_cases`` — end-to-end wirings combining the above into ready-to-run apps
"""
