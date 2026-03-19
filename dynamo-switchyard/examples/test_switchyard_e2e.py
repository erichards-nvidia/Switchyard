#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
End-to-end tests for Dynamo Switchyard: multi-turn, tool calling, tool parser.

Usage:
    # Start the switchyard stack first (run_single_gpu_test.sh), then:
    python test_switchyard_e2e.py [--base-url http://localhost:8090]
"""

import argparse
import json
import sys
import traceback

from openai import OpenAI


def make_client(base_url: str) -> OpenAI:
    return OpenAI(base_url=f"{base_url}/v1", api_key="dummy")


# ======================================================================
# Test 1: Single-turn (baseline)
# ======================================================================

def test_single_turn(client: OpenAI, model: str) -> bool:
    print("\n=== Test 1: Single-turn conversation ===")
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "What is 2+2? Reply in one word."}],
            max_tokens=32,
        )
        content = resp.choices[0].message.content
        print(f"  Response: {content!r}")
        assert content and len(content) > 0, "Empty response"
        print("  PASS")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        traceback.print_exc()
        return False


# ======================================================================
# Test 2: Multi-turn conversation
# ======================================================================

def test_multi_turn(client: OpenAI, model: str) -> bool:
    print("\n=== Test 2: Multi-turn conversation ===")
    try:
        messages = [
            {"role": "user", "content": "My name is Alice."},
        ]
        # Turn 1
        resp1 = client.chat.completions.create(
            model=model, messages=messages, max_tokens=64,
        )
        assistant_msg1 = resp1.choices[0].message.content
        print(f"  Turn 1 response: {assistant_msg1!r}")
        assert assistant_msg1, "Empty turn 1 response"

        # Turn 2 — reference prior context
        messages.append({"role": "assistant", "content": assistant_msg1})
        messages.append({"role": "user", "content": "What is my name?"})

        resp2 = client.chat.completions.create(
            model=model, messages=messages, max_tokens=64,
        )
        assistant_msg2 = resp2.choices[0].message.content
        print(f"  Turn 2 response: {assistant_msg2!r}")
        assert assistant_msg2, "Empty turn 2 response"
        assert "alice" in assistant_msg2.lower(), (
            f"Model didn't recall the name. Got: {assistant_msg2!r}"
        )
        print("  PASS")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        traceback.print_exc()
        return False


# ======================================================================
# Test 3: Tool call (single turn)
# ======================================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name",
                    },
                },
                "required": ["city"],
            },
        },
    },
]


def test_tool_call_single(client: OpenAI, model: str) -> bool:
    print("\n=== Test 3: Tool call (single turn) ===")
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": "What's the weather in Tokyo?"},
            ],
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=256,
        )
        msg = resp.choices[0].message
        print(f"  Finish reason: {resp.choices[0].finish_reason}")
        print(f"  Content: {msg.content!r}")
        print(f"  Tool calls: {msg.tool_calls}")

        if msg.tool_calls:
            tc = msg.tool_calls[0]
            print(f"  Tool name: {tc.function.name}")
            print(f"  Tool args: {tc.function.arguments}")
            assert tc.function.name == "get_weather", (
                f"Expected get_weather, got {tc.function.name}"
            )
            args = json.loads(tc.function.arguments)
            assert "city" in args, f"Missing 'city' in args: {args}"
            print("  PASS (tool call detected and parsed)")
            return True
        else:
            print("  FAIL: No tool calls in response (tool parser not working?)")
            return False
    except Exception as e:
        print(f"  FAIL: {e}")
        traceback.print_exc()
        return False


# ======================================================================
# Test 4: Multi-turn tool call (call → result → follow-up)
# ======================================================================

def test_tool_call_multi_turn(client: OpenAI, model: str) -> bool:
    print("\n=== Test 4: Multi-turn tool call ===")
    try:
        # Turn 1: User asks a question that needs a tool
        messages = [
            {"role": "user", "content": "What's the weather in Paris?"},
        ]
        resp1 = client.chat.completions.create(
            model=model, messages=messages, tools=TOOLS,
            tool_choice="auto", max_tokens=256,
        )
        msg1 = resp1.choices[0].message
        print(f"  Turn 1 - tool_calls: {msg1.tool_calls is not None}")

        if not msg1.tool_calls:
            print("  FAIL: No tool call in turn 1")
            return False

        tc = msg1.tool_calls[0]
        print(f"  Turn 1 - called: {tc.function.name}({tc.function.arguments})")

        # Turn 2: Provide tool result
        messages.append(msg1.model_dump())
        messages.append({
            "role": "tool",
            "tool_call_id": tc.id,
            "content": json.dumps({
                "temperature": "18°C",
                "condition": "partly cloudy",
                "humidity": "65%",
            }),
        })

        resp2 = client.chat.completions.create(
            model=model, messages=messages, tools=TOOLS, max_tokens=256,
        )
        msg2 = resp2.choices[0].message
        print(f"  Turn 2 - response: {msg2.content!r}")
        assert msg2.content, "Empty response after tool result"
        # Model should reference the weather data
        content_lower = msg2.content.lower()
        assert any(w in content_lower for w in ["18", "cloudy", "paris"]), (
            f"Model didn't use tool result. Got: {msg2.content!r}"
        )

        # Turn 3: Follow-up referencing prior context
        messages.append({"role": "assistant", "content": msg2.content})
        messages.append({
            "role": "user",
            "content": "Should I bring an umbrella?",
        })

        resp3 = client.chat.completions.create(
            model=model, messages=messages, tools=TOOLS, max_tokens=256,
        )
        msg3 = resp3.choices[0].message
        print(f"  Turn 3 - response: {msg3.content!r}")
        print(f"  Turn 3 - tool_calls: {msg3.tool_calls is not None}")
        # Model may respond with text OR another tool call — both are valid
        assert msg3.content or msg3.tool_calls, "Empty response in follow-up turn"
        print("  PASS")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        traceback.print_exc()
        return False


# ======================================================================
# Test 5: Streaming with tool calls
# ======================================================================

def test_streaming_tool_call(client: OpenAI, model: str) -> bool:
    print("\n=== Test 5: Streaming with tool calls ===")
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": "What's the weather in London?"},
            ],
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=256,
            stream=True,
        )

        chunks = []
        tool_call_chunks = []
        for chunk in stream:
            chunks.append(chunk)
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.tool_calls:
                tool_call_chunks.append(delta.tool_calls)

        print(f"  Received {len(chunks)} chunks")
        print(f"  Tool call chunks: {len(tool_call_chunks)}")

        if tool_call_chunks:
            # Reconstruct the tool call from streaming deltas
            name_parts = []
            args_parts = []
            for tc_list in tool_call_chunks:
                for tc in tc_list:
                    if tc.function:
                        if tc.function.name:
                            name_parts.append(tc.function.name)
                        if tc.function.arguments:
                            args_parts.append(tc.function.arguments)
            name = "".join(name_parts)
            args = "".join(args_parts)
            print(f"  Streamed tool: {name}({args})")
            assert name == "get_weather", f"Expected get_weather, got {name}"
            print("  PASS (streaming tool call parsed)")
            return True
        else:
            print("  FAIL: No tool call chunks in stream")
            return False
    except Exception as e:
        print(f"  FAIL: {e}")
        traceback.print_exc()
        return False


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="Switchyard E2E tests")
    parser.add_argument(
        "--base-url", default="http://localhost:8090",
        help="Frontend base URL (default: http://localhost:8090)",
    )
    parser.add_argument(
        "--model", default="my-model",
        help="Model name (default: my-model)",
    )
    args = parser.parse_args()

    client = make_client(args.base_url)

    # Verify connectivity
    print(f"Testing against {args.base_url} with model={args.model!r}")
    try:
        models = client.models.list()
        print(f"Available models: {[m.id for m in models.data]}")
    except Exception as e:
        print(f"Cannot connect to {args.base_url}: {e}")
        sys.exit(1)

    tests = [
        ("single_turn", test_single_turn),
        ("multi_turn", test_multi_turn),
        ("tool_call_single", test_tool_call_single),
        ("tool_call_multi_turn", test_tool_call_multi_turn),
        ("streaming_tool_call", test_streaming_tool_call),
    ]

    results = {}
    for name, test_fn in tests:
        results[name] = test_fn(client, args.model)

    # Summary
    print("\n" + "=" * 50)
    print("RESULTS SUMMARY")
    print("=" * 50)
    passed = 0
    failed = 0
    for name, ok in results.items():
        status = "PASS" if ok else "FAIL"
        print(f"  {name}: {status}")
        if ok:
            passed += 1
        else:
            failed += 1

    print(f"\n  {passed} passed, {failed} failed out of {len(tests)} tests")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
