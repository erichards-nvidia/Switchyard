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
    echo "Run it as your regular user: ./setup.sh"
    exit 1
fi

echo -e "${GREEN}=== Nemo Switchyard Setup ===${NC}"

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

# Check for required dependencies based on OS
check_dependencies() {
    if [ "$OS" = "macos" ]; then
        # Check for Xcode Command Line Tools (provides git, etc.)
        if ! xcode-select -p &> /dev/null; then
            echo -e "${YELLOW}Xcode Command Line Tools not found. Installing...${NC}"
            xcode-select --install
            echo -e "${YELLOW}Please re-run this script after installation completes.${NC}"
            exit 1
        fi
    elif [ "$OS" = "linux" ]; then
        # Check for curl (needed for uv installation)
        if ! which curl >/dev/null 2>&1; then
            echo -e "${RED}curl is required but not installed.${NC}"
            echo "Install it with:"
            echo "  Ubuntu/Debian: sudo apt-get install curl"
            echo "  Fedora/RHEL:   sudo dnf install curl"
            echo "  Arch:          sudo pacman -S curl"
            exit 1
        fi
    fi
}

check_dependencies

# Check if uv is installed
install_uv() {
    if ! which uv >/dev/null 2>&1; then
        echo -e "${YELLOW}uv is not installed. Installing uv...${NC}"
        curl -LsSf https://astral.sh/uv/install.sh | sh
        
        # Add uv to PATH for current session
        export PATH="$HOME/.local/bin:$PATH"
        
        if ! which uv >/dev/null 2>&1; then
            echo -e "${RED}Failed to install uv. Please install manually:${NC}"
            echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
            exit 1
        fi
        echo -e "${GREEN}uv installed successfully!${NC}"
        
        # Remind user to add to shell profile
        echo ""
        echo -e "${YELLOW}Note: To make uv available in future sessions, add to your shell profile:${NC}"
        if [ "$OS" = "macos" ]; then
            echo -e "  ${BLUE}echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.zshrc${NC}"
        else
            echo -e "  ${BLUE}echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.bashrc${NC}"
        fi
        echo ""
    fi
}

install_uv
echo -e "${GREEN}uv version: $(uv --version)${NC}"

# Install OpenCode CLI (for test mode)
install_opencode_cli() {
    echo -e "${GREEN}Installing OpenCode CLI...${NC}"

    # Check if opencode is already installed
    if which opencode >/dev/null 2>&1; then
        echo -e "${BLUE}OpenCode CLI already installed: $(opencode --version 2>/dev/null || echo 'installed')${NC}"
        return 0
    fi

    # Try different installation methods based on OS
    if [ "$OS" = "macos" ]; then
        # Prefer Homebrew on macOS
        if which brew >/dev/null 2>&1; then
            echo -e "${YELLOW}Installing OpenCode via Homebrew...${NC}"
            brew install opencode
        else
            echo -e "${YELLOW}Installing OpenCode via install script...${NC}"
            curl -fsSL https://opencode.ai/install | bash
        fi
    elif [ "$OS" = "linux" ]; then
        echo -e "${YELLOW}Installing OpenCode via install script...${NC}"
        curl -fsSL https://opencode.ai/install | bash
    fi

    # Verify installation
    if which opencode >/dev/null 2>&1; then
        echo -e "${GREEN}OpenCode CLI installed successfully!${NC}"
        echo -e "${BLUE}OpenCode CLI version: $(opencode --version 2>/dev/null || echo 'installed')${NC}"
    else
        echo -e "${YELLOW}Warning: OpenCode CLI installation may require PATH update.${NC}"
        echo -e "${YELLOW}Try running: source ~/.bashrc (or ~/.zshrc on macOS)${NC}"
    fi
}

# Install Claude CLI (for test mode)
install_claude_cli() {
    echo -e "${GREEN}Installing Claude CLI...${NC}"
    
    # Check if npm is available
    if ! which npm >/dev/null 2>&1; then
        echo -e "${YELLOW}npm is not installed. Attempting to install Node.js...${NC}"
        
        if [ "$OS" = "macos" ]; then
            if which brew >/dev/null 2>&1; then
                brew install node
            else
                echo -e "${RED}Homebrew not found. Please install Node.js manually:${NC}"
                echo "  https://nodejs.org/en/download/"
                exit 1
            fi
        elif [ "$OS" = "linux" ]; then
            # Try to detect package manager and install nodejs
            if which apt-get >/dev/null 2>&1; then
                echo -e "${YELLOW}Installing Node.js via apt...${NC}"
                sudo apt-get update && sudo apt-get install -y nodejs npm
            elif which dnf >/dev/null 2>&1; then
                echo -e "${YELLOW}Installing Node.js via dnf...${NC}"
                sudo dnf install -y nodejs npm
            elif which pacman >/dev/null 2>&1; then
                echo -e "${YELLOW}Installing Node.js via pacman...${NC}"
                sudo pacman -S --noconfirm nodejs npm
            else
                echo -e "${RED}Could not detect package manager. Please install Node.js manually:${NC}"
                echo "  https://nodejs.org/en/download/"
                exit 1
            fi
        fi
    fi
    
    # Verify npm is now available
    if ! which npm >/dev/null 2>&1; then
        echo -e "${RED}npm is still not available. Please install Node.js manually.${NC}"
        exit 1
    fi
    
    echo -e "${BLUE}npm version: $(npm --version)${NC}"
    
    # Set up user-local npm prefix to avoid permission issues
    NPM_PREFIX="$HOME/.npm-global"
    if [ ! -d "$NPM_PREFIX" ]; then
        echo -e "${YELLOW}Setting up user-local npm prefix at $NPM_PREFIX...${NC}"
        mkdir -p "$NPM_PREFIX"
        npm config set prefix "$NPM_PREFIX"
    fi
    
    # Ensure npm global bin is in PATH for this session
    export PATH="$NPM_PREFIX/bin:$PATH"
    
    # Install Claude CLI to user-local prefix
    echo -e "${YELLOW}Installing @anthropic-ai/claude-code to $NPM_PREFIX...${NC}"
    npm install -g @anthropic-ai/claude-code
    
    # Verify installation
    if which claude >/dev/null 2>&1; then
        echo -e "${GREEN}Claude CLI installed successfully!${NC}"
        echo -e "${BLUE}Claude CLI version: $(claude --version 2>/dev/null || echo 'installed')${NC}"
    else
        echo -e "${YELLOW}Warning: Claude CLI installed but not found in PATH.${NC}"
    fi
    
    # Remind user to add to shell profile for persistence
    echo ""
    echo -e "${YELLOW}Note: To make Claude CLI available in future sessions, add to your shell profile:${NC}"
    if [ "$OS" = "macos" ]; then
        echo -e "  ${BLUE}echo 'export PATH=\"\$HOME/.npm-global/bin:\$PATH\"' >> ~/.zshrc${NC}"
    else
        echo -e "  ${BLUE}echo 'export PATH=\"\$HOME/.npm-global/bin:\$PATH\"' >> ~/.bashrc${NC}"
    fi
}

# Parse arguments
INSTALL_MODE="default"
PYTHON_VERSION=""

print_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --dev         Install with development dependencies"
    echo "  --benchmark   Install with benchmark dependencies"
    echo "  --routellm    Install with RouteLLM support"
    echo "  --test        Install with test dependencies (includes Claude CLI and OpenCode CLI)"
    echo "  --all         Install all optional dependencies"
    echo "  --python VER  Specify Python version (e.g., 3.11, 3.12)"
    echo "  --help        Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0              # Basic installation"
    echo "  $0 --dev        # Development installation"
    echo "  $0 --benchmark  # Benchmark installation"
    echo "  $0 --test       # Test installation with Claude CLI"
    echo "  $0 --all        # Full installation with all extras"
    echo "  $0 --python 3.12 --dev  # Dev install with Python 3.12"
    echo ""
    echo "Supported platforms: macOS, Linux"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --dev)
            INSTALL_MODE="dev"
            shift
            ;;
        --benchmark)
            INSTALL_MODE="benchmark"
            shift
            ;;
        --routellm)
            INSTALL_MODE="routellm"
            shift
            ;;
        --test)
            INSTALL_MODE="test"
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

# Install dependencies based on mode using uv sync
echo -e "${GREEN}Installing dependencies (mode: ${INSTALL_MODE})...${NC}"

# Build uv sync command with optional Python version
UV_SYNC_CMD="uv sync"
if [ -n "$PYTHON_VERSION" ]; then
    UV_SYNC_CMD="$UV_SYNC_CMD --python $PYTHON_VERSION"
fi

case $INSTALL_MODE in
    dev)
        $UV_SYNC_CMD --extra dev
        ;;
    benchmark)
        $UV_SYNC_CMD --extra benchmark
        ;;
    routellm)
        $UV_SYNC_CMD --extra routellm
        ;;
    test)
        $UV_SYNC_CMD --extra dev
        install_claude_cli
        install_opencode_cli
        ;;
    all)
        $UV_SYNC_CMD --all-extras
        ;;
    *)
        $UV_SYNC_CMD
        ;;
esac

echo ""
echo -e "${GREEN}=== Setup Complete! ===${NC}"
echo ""
echo "To activate the virtual environment:"
if [ "$OS" = "macos" ]; then
    echo -e "  ${YELLOW}source .venv/bin/activate${NC}  (zsh/bash)"
else
    echo -e "  ${YELLOW}source .venv/bin/activate${NC}  (bash)"
fi
echo ""
echo "To run the server:"
echo -e "  ${YELLOW}nemo-switchyard-openai --port 4000${NC}"
echo -e "  ${YELLOW}nemo-switchyard-anthropic --port 4000${NC}"
echo -e "  ${YELLOW}nemo-switchyard-opencode --port 4000${NC}  (with RL logging)"
echo ""
echo "To run tests (if dev dependencies installed):"
echo -e "  ${YELLOW}pytest${NC}"
