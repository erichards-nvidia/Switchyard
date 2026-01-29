# Secrets Directory

This directory contains sensitive configuration files that are git-ignored.

## Setup

1. Copy the template file to create your secrets file:
   ```bash
   cp secrets.template.json secrets.json
   ```

2. Edit `secrets.json` with your actual credentials.

## File Requirements

| File | Required | Description |
|------|----------|-------------|
| `secrets.json` | Yes | Your actual secrets (git-ignored) |
| `secrets.template.json` | No (provided) | Template showing expected structure |

## File Format

The secrets file must be valid JSON with the following structure:

```json
{
  "nvidia": {
    "api_key": "your-nvidia-api-key",
    "base_url": "https://inference-api.nvidia.com/v1",
    "model": "nvidia/openai/gpt-oss-20b"
  }
}
```

### Fields

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `nvidia.api_key` | Yes | - | Your NVIDIA inference API key |
| `nvidia.base_url` | No | `https://inference-api.nvidia.com/v1` | API base URL |
| `nvidia.model` | No | `nvidia/openai/gpt-oss-20b` | Model name to use |

## Priority

The integration tests use a hybrid approach for configuration:

1. **Environment variables** (highest priority)
   - `NVIDIA_API_KEY`
   - `NVIDIA_BASE_URL`
   - `NVIDIA_MODEL`

2. **Secrets file** (fallback)
   - `secrets/secrets.json`

Environment variables override secrets file values when both are set.

## Security Notes

- `secrets.json` is git-ignored and will NOT be committed
- Never commit actual API keys to the repository
- Only `secrets.template.json` and this README are tracked in git
