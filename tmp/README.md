# Temporary Test Data

This directory stores test data from integration tests.

## Contents

- `rl_data/` - RL data logs from integration tests (streaming traces)

## Usage

After running integration tests, you can inspect the traces:

```bash
# View latest trace
tail -1 tmp/rl_data/*.jsonl | python -m json.tool

# List all trace files
ls -la tmp/rl_data/

# Clear test data
rm -rf tmp/rl_data/*
```

## Notes

- All files in this directory (except this README) are git-ignored
- Data persists between test runs for inspection
- Clear manually when no longer needed
