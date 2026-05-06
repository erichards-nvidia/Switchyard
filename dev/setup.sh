#!/bin/bash
set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Don't run as root/sudo
if [ "$(id -u)" = "0" ]; then
    echo -e "${RED}Error: Do not run this script with sudo or as root.${NC}"
    echo "Run it as your regular user: ./dev/setup.sh"
    exit 1
fi

echo -e "${GREEN}=== Nemo Switchyard V2 Development Setup ===${NC}"

# Detect operating system
detect_os() {
    case "$(uname -s)" in
        Darwin*)
            OS="macos"
            OS_NAME="macOS"
            ;;
        Linux*)
            OS="linux"
            OS_NAME="Linux"
            ;;
        *)
            OS="unknown"
            OS_NAME="Unknown"
            ;;
    esac
}

detect_os
echo -e "${BLUE}Detected OS: ${OS_NAME}${NC}"

# Check for required dependencies
check_dependencies() {
    if [ "$OS" = "macos" ]; then
        if ! xcode-select -p &> /dev/null; then
            echo -e "${YELLOW}Xcode Command Line Tools not found. Installing...${NC}"
            xcode-select --install
            echo -e "${YELLOW}Please re-run this script after installation completes.${NC}"
            exit 1
        fi
    fi

    # Check for git
    if ! command -v git &> /dev/null; then
        echo -e "${RED}Error: git is required but not installed.${NC}"
        exit 1
    fi

    # Check for python3
    if ! command -v python3 &> /dev/null; then
        echo -e "${RED}Error: python3 is required but not installed.${NC}"
        exit 1
    fi

    # Check Python version (3.10+)
    PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
    REQUIRED_VERSION="3.10"
    if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" = "$REQUIRED_VERSION" ]; then
        echo -e "${GREEN}✓ Python $PYTHON_VERSION (required ≥ $REQUIRED_VERSION)${NC}"
    else
        echo -e "${RED}Error: Python $PYTHON_VERSION found, but $REQUIRED_VERSION+ required.${NC}"
        exit 1
    fi
}

check_dependencies

echo -e "${BLUE}Checking for uv package manager...${NC}"
if ! command -v uv &> /dev/null; then
    echo -e "${YELLOW}uv not found. Installing...${NC}"
    curl -LsSf https://astral.sh/uv/install.sh | sh

    # Add uv to PATH for this session
    if [ -f "$HOME/.cargo/bin/uv" ]; then
        export PATH="$HOME/.cargo/bin:$PATH"
    elif [ -f "$HOME/.local/bin/uv" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    fi
fi

echo -e "${GREEN}✓ uv is available${NC}"

# Create virtual environment and install dependencies
echo -e "${BLUE}Creating virtual environment and installing dependencies...${NC}"
uv sync --all-extras

echo -e "${GREEN}✓ Virtual environment created and dependencies installed${NC}"

# Activate virtual environment
echo -e "${BLUE}Setting up shell environment...${NC}"
VENV_PATH=".venv/bin/activate"

if [ -f "$VENV_PATH" ]; then
    echo -e "${GREEN}✓ Setup complete!${NC}"
    echo ""
    echo -e "${YELLOW}To activate the virtual environment, run:${NC}"
    echo "  source $VENV_PATH"
    echo ""
    echo -e "${YELLOW}Or use uv directly:${NC}"
    echo "  uv run pytest tests/"
    echo "  uv run ruff check ."
    echo "  uv run mypy nemo_switchyard"
else
    echo -e "${RED}Error: Failed to create virtual environment${NC}"
    exit 1
fi

echo ""
echo -e "${GREEN}=== Development Setup Complete ===${NC}"
echo -e "${BLUE}Next steps:${NC}"
echo "  1. source $VENV_PATH"
echo "  2. Run tests: pytest tests/ -v"
echo "  3. Check linting: uv run ruff check ."
echo "  4. Type check: uv run mypy nemo_switchyard"
echo ""
