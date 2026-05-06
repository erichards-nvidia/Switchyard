# TODO: Move Back to tests/ When CI Ready

**Status**: Currently in `dev/offline_production_tests/` (temporary location)

**Action**: When CI/CD pipeline is ready to run integration tests:
1. Move this folder from `dev/offline_production_tests/` back to `tests/offline_production_tests/`
2. Update `.github/workflows/ci.yml` to run these tests as part of the CI pipeline
3. Ensure all required API keys are configured in GitHub Actions secrets
4. Update `dev/scripts/run-tests.sh` to point back to `tests/offline_production_tests/`

**Why moved temporarily**: Integration tests require external API keys and live network access. While developing locally, they can stay in `dev/` for convenience. In CI, they should be part of the main test suite with appropriate guards.

**Tests in this folder**:
- `test_claude_v2.py` — Claude/Anthropic integration
- `test_openai_v2.py` — OpenAI integration
- `conftest.py` — Fixtures and setup for integration tests

**Setup for local testing**:
```bash
# Set API keys
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
export NVIDIA_API_KEY=nvapi-...

# Run
bash dev/scripts/run-tests.sh integration
```

**CI setup** (when ready):
- Add secrets to GitHub Actions
- Add integration test step to `ci.yml`
- Run on scheduled basis or on demand (not on every commit to avoid API costs)
