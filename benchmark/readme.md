# Benchmark Suite

This module provides tools to run various LLM benchmarks through the adaptive-inference-proxy and compare results against direct API baselines.

## Supported Benchmarks

| Benchmark | Description | Complexity |
|-----------|-------------|------------|
| **BFCL** | Berkeley Function Calling Leaderboard - tests function calling correctness | Low |
| **HLE** | Humanity's Last Exam - tests raw model capability with expert questions | Low |
| **GAIA** | General AI Assistants - tests multi-step agent reasoning | Medium (Docker) |
| **TerminalBench** | Tests terminal/CLI capabilities | Medium (Docker) |
| **SWE-bench** | Tests software engineering capabilities | High |

## Quick Start

### Prerequisites

1. **API Keys**: Set your OpenAI API key:
   ```bash
   export OPENAI_API_KEY="your-key-here"
   ```

2. **Start the Proxy**: In a separate terminal:
   ```bash
   ./run_proxy_openai.sh
   ```

3. **Install Dependencies**:
   ```bash
   uv pip install -e ".[benchmark]"
   ```

### Running Benchmarks

```bash
# Quick smoke test (minimal samples)
uv run python -m benchmark.run_benchmarks --smoke-test --benchmark bfcl

# Run specific benchmark
uv run python -m benchmark.run_benchmarks --benchmark hle --model gpt-4o

# Run with baseline comparison
uv run python -m benchmark.run_benchmarks --benchmark bfcl --compare-baseline

# Run all benchmarks
uv run python -m benchmark.run_benchmarks --all

# List available benchmarks
uv run python -m benchmark.run_benchmarks --list
```

## Benchmark Details

### BFCL (Berkeley Function Calling Leaderboard)

Tests function calling correctness - whether the model correctly selects tools and formats JSON arguments.

**Installation:**
```bash
uv pip install bfcl-eval
```

**What it measures:**
- Tool selection accuracy
- JSON argument formatting
- Multi-turn function calling

### HLE (Humanity's Last Exam)

Tests raw model capability with expert-level academic questions across mathematics, humanities, and sciences.

**Installation:**
```bash
uv pip install openai datasets
```

**What it measures:**
- Expert-level reasoning
- Multi-domain knowledge
- Answer accuracy

### GAIA (General AI Assistants)

Tests multi-step agent reasoning - combining reasoning, file reading, and tool usage.

**Installation:**
```bash
uv pip install inspect_ai
uv pip install git+https://github.com/UKGovernmentBEIS/inspect_evals
```

**Prerequisites:**
- Docker installed and running
- HuggingFace token with GAIA dataset access (`HF_TOKEN` env var)

**What it measures:**
- Multi-step reasoning
- Tool orchestration
- File handling

### TerminalBench

Tests terminal/CLI capabilities.

**Installation:**
```bash
uv tool install terminal-bench
```

**Prerequisites:**
- Docker installed and running
- git installed

**What it measures:**
- Command line proficiency
- Shell scripting
- System administration tasks

### SWE-bench

Tests software engineering capability - navigating codebases and generating patches.

**Installation:**
```bash
uv pip install swebench
```

**Prerequisites:**
- Docker installed
- Significant disk space for repositories

**What it measures:**
- Code understanding
- Bug fixing
- Patch generation

## Configuration

Create a configuration file or use command-line arguments:

```python
from benchmark.config import BenchmarkConfig

config = BenchmarkConfig(
    proxy_url="http://localhost:4000/v1",
    direct_url="https://api.openai.com/v1",
    model="gpt-4o",
    results_dir="./benchmark/results",
    run_baseline=True,
)
```

## Output

Results are saved to `./benchmark/results/` in JSON format:

```
results/
├── 2026-01-29_bfcl_proxy.json
├── 2026-01-29_bfcl_baseline.json
├── 2026-01-29_hle_proxy.json
└── ...
```

Generate a summary report:

```bash
# Markdown report to stdout
uv run python -m benchmark.run_benchmarks --benchmark bfcl --compare-baseline

# JSON output
uv run python -m benchmark.run_benchmarks --benchmark bfcl --json -o results.json

# Save markdown report
uv run python -m benchmark.run_benchmarks --all -o report.md
```

## Interpreting Results

### Key Metrics

- **Score**: Benchmark-specific accuracy/success rate
- **Duration**: Total time for the benchmark
- **Score Delta**: Difference between proxy and baseline scores
- **Overhead**: Additional latency introduced by the proxy

### What to Look For

1. **Score Preservation**: Proxy scores should be within 1% of baseline
2. **Latency Overhead**: Monitor for excessive overhead (>10%)
3. **Error Rates**: Any benchmark failures should be investigated

### Example Report Output

```
# Benchmark Results

## Summary

| Benchmark | Model | Score | Duration (s) | Status |
|-----------|-------|-------|--------------|--------|
| bfcl (proxy) | gpt-4o | 94.50% | 120.5 | Pass |
| bfcl (baseline) | gpt-4o | 94.80% | 118.2 | Pass |

## Proxy vs Baseline Comparison

| Benchmark | Proxy Score | Baseline Score | Delta | Overhead |
|-----------|-------------|----------------|-------|----------|
| bfcl | 94.50% | 94.80% | -0.32% | +1.9% |
```

## Troubleshooting

### Proxy Not Available

```
Error: Proxy not available at http://localhost:4000/v1
```

Solution: Start the proxy server with `./run_proxy_openai.sh`

### Missing Dependencies

```
Error: bfcl-eval not installed
```

Solution: Install benchmark dependencies:
```bash
uv pip install -e ".[benchmark]"
```

### Docker Not Running

```
Error: Docker daemon not running
```

Solution: Start Docker and ensure it's accessible from your terminal.

### HuggingFace Access Denied

```
Error: HF_TOKEN environment variable not set
```

Solution: Get access to the GAIA dataset on HuggingFace and set your token:
```bash
export HF_TOKEN="your-huggingface-token"
```
