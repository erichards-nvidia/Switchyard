"""Quick test client for a locally hosted vLLM model."""

import argparse
import sys

from openai import OpenAI


def main() -> int:
    parser = argparse.ArgumentParser(description="Test a locally hosted vLLM model")
    parser.add_argument("--port", "-p", type=int, default=8000, help="Server port")
    parser.add_argument("--host", default="127.0.0.1", help="Server host")
    parser.add_argument("--model", "-m", default=None, help="Model name (auto-detects if not set)")
    parser.add_argument("--prompt", default="What is 2+2? Answer in one word.", help="Test prompt")
    args = parser.parse_args()

    base_url = f"http://{args.host}:{args.port}/v1"
    client = OpenAI(base_url=base_url, api_key="not-needed")

    # Auto-detect model name if not provided
    model = args.model
    if not model:
        models = client.models.list()
        if not models.data:
            print("Error: No models available on the server.", file=sys.stderr)
            return 1
        model = models.data[0].id
        print(f"  Auto-detected model: {model}")

    print(f"  Sending: {args.prompt!r}")
    print()

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": args.prompt}],
        max_tokens=256,
    )

    print(f"  Response: {response.choices[0].message.content}")
    print(f"  Tokens:   {response.usage.prompt_tokens} prompt + {response.usage.completion_tokens} completion")
    return 0


if __name__ == "__main__":
    sys.exit(main())
