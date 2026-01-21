#!/bin/bash
set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== Adaptive Inference Proxy Setup ===${NC}"

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo -e "${YELLOW}uv is not installed. Installing uv...${NC}"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    
    # Add uv to PATH for current session
    export PATH="$HOME/.local/bin:$PATH"
    
    if ! command -v uv &> /dev/null; then
        echo -e "${RED}Failed to install uv. Please install manually:${NC}"
        echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
        exit 1
    fi
    echo -e "${GREEN}uv installed successfully!${NC}"
fi

echo -e "${GREEN}uv version: $(uv --version)${NC}"

# Parse arguments
INSTALL_MODE="default"
PYTHON_VERSION=""

print_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --dev         Install with development dependencies"
    echo "  --routellm    Install with RouteLLM support"
    echo "  --all         Install all optional dependencies"
    echo "  --python VER  Specify Python version (e.g., 3.11, 3.12)"
    echo "  --help        Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0              # Basic installation"
    echo "  $0 --dev        # Development installation"
    echo "  $0 --all        # Full installation with all extras"
    echo "  $0 --python 3.12 --dev  # Dev install with Python 3.12"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --dev)
            INSTALL_MODE="dev"
            shift
            ;;
        --routellm)
            INSTALL_MODE="routellm"
            shift
            ;;
        --all)
            INSTALL_MODE="all"
            shift
            ;;
        --python)
            PYTHON_VERSION="$2"
            shift 2
            ;;
        --help)
            print_usage
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            print_usage
            exit 1
            ;;
    esac
done

# Create virtual environment
echo -e "${GREEN}Creating virtual environment...${NC}"
if [ -n "$PYTHON_VERSION" ]; then
    uv venv --python "$PYTHON_VERSION"
else
    uv venv
fi

# Install dependencies based on mode
echo -e "${GREEN}Installing dependencies (mode: ${INSTALL_MODE})...${NC}"

case $INSTALL_MODE in
    dev)
        uv pip install -e ".[dev]"
        ;;
    routellm)
        uv pip install -e ".[routellm]"
        ;;
    all)
        uv pip install -e ".[all]"
        ;;
    *)
        uv pip install -e .
        ;;
esac

echo ""
echo -e "${GREEN}=== Setup Complete! ===${NC}"
echo ""
echo "To activate the virtual environment:"
echo -e "  ${YELLOW}source .venv/bin/activate${NC}"
echo ""
echo "To run the server:"
echo -e "  ${YELLOW}nemo-llm-proxy --config config/nemo_llm_proxy_server_config.example.yaml${NC}"
echo ""
echo "To run tests (if dev dependencies installed):"
echo -e "  ${YELLOW}pytest${NC}"
