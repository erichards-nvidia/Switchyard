# Secrets

Local credentials for development and testing.

## Setup

Copy the template and add your API keys:

```bash
cp secrets/secrets.json secrets/secrets.template.json
```

Edit `secrets/secrets.json` and fill in your credentials:

```json
{
  "openai": {
    "api_key": "sk-..."
  },
  "anthropic": {
    "api_key": "sk-ant-..."
  },
  "nvidia": {
    "api_key": "nvapi-..."
  }
}
```

## Usage

The server CLI automatically loads credentials from this file when environment variables aren't set:

```bash
nemo-switchyard passthrough  # Uses credentials from secrets/secrets.json
```

You can also set environment variables to override:

```bash
export OPENAI_API_KEY="sk-..."
nemo-switchyard passthrough
```

## Security

- **Do not commit** `secrets.json` — it's in `.gitignore`
- Keep your API keys private
- Use environment variables in production/CI
