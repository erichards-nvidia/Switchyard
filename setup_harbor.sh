#!/bin/bash
set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

HARBOR_INSTALL_URL='harbor @ git+https://github.com/laude-institute/harbor.git@edff2f966ad398a5b2bf9d97f2f17c59c54c4065'

# Don't run as root/sudo
if [ "$(id -u)" = "0" ]; then
    echo -e "${RED}Error: Do not run this script with sudo or as root.${NC}"
    echo "Run it as your regular user: ./setup_harbor.sh"
    exit 1
fi

echo -e "${GREEN}=== Harbor Installation ===${NC}"

# Check we're in the nemo-switchyard directory
if [ ! -f "pyproject.toml" ]; then
    echo -e "${RED}Error: This script must be run from the nemo-switchyard directory.${NC}"
    echo "  cd /path/to/nemo-switchyard"
    echo "  ./setup_harbor.sh"
    exit 1
fi

# Check uv is available
if ! which uv >/dev/null 2>&1; then
    export PATH="$HOME/.local/bin:$PATH"
fi

if ! which uv >/dev/null 2>&1; then
    echo -e "${RED}Error: uv is not installed. Run setup.sh first.${NC}"
    exit 1
fi

# Check Python version >= 3.12
PYTHON_VERSION=$(uv run python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)

if [ "$PYTHON_MAJOR" -lt 3 ] || { [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 12 ]; }; then
    echo -e "${RED}Error: Harbor requires Python >= 3.12 (found ${PYTHON_VERSION}).${NC}"
    echo "Re-run setup with: ./setup.sh --python 3.12"
    exit 1
fi

echo -e "${BLUE}Python version: ${PYTHON_VERSION}${NC}"

# Check if virtual environment exists
if [ ! -f ".venv/bin/activate" ]; then
    echo -e "${RED}Error: Virtual environment not found. Run setup.sh first.${NC}"
    exit 1
fi

# Check if harbor is already installed
if uv run python -c "import harbor" 2>/dev/null; then
    echo -e "${BLUE}Harbor is already installed.${NC}"
    echo -e "${YELLOW}Reinstalling to ensure correct version...${NC}"
fi

# Install harbor
echo -e "${YELLOW}Installing harbor from git...${NC}"
uv pip install "$HARBOR_INSTALL_URL"

# Verify
if uv run python -c "import harbor" 2>/dev/null; then
    echo -e "${GREEN}Harbor installed successfully!${NC}"
else
    echo -e "${RED}Harbor installation failed. Check the output above for errors.${NC}"
    exit 1
fi
