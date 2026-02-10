#!/bin/bash
# =============================================================================
# setup_claude_proxy_linux.sh
#
# Complete setup script for Claude proxy (nemo-switchyard) on fresh Linux machines.
# Installs all dependencies, configures the proxy, and optionally starts the server.
#
# Usage:
#   ./setup_claude_proxy_linux.sh [OPTIONS]
#
# Examples:
#   # Basic setup with backend API configuration
#   ./setup_claude_proxy_linux.sh --api-key "your-key" --base-url "https://api.example.com/v1"
#
#   # Setup only (install deps, don't start server)
#   ./setup_claude_proxy_linux.sh --setup-only
#
#   # With RL logging enabled
#   ./setup_claude_proxy_linux.sh --api-key "$KEY" --base-url "$URL" --enable-rl-logging
#
#   # Using environment variables
#   export OPENAI_API_KEY="your-key"
#   export OPENAI_BASE_URL="https://api.example.com/v1"
#   ./setup_claude_proxy_linux.sh
#
# =============================================================================
set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# PID of the server process (used for cleanup)
SERVER_PID=""

# Default values
PORT=4000
HOST="0.0.0.0"
SKIP_CLAUDE_CLI=false
ENABLE_RL_LOGGING=false
RL_LOG_DIR="./rl_data"
SETUP_ONLY=false
SKIP_BASHRC_INJECTION=false
API_KEY=""
BASE_URL=""
MODEL=""
CLAUDE_AUTH_TOKEN=""

# =============================================================================
# Helper Functions
# =============================================================================

print_usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Setup script for Claude proxy (nemo-switchyard) on fresh Linux machines.

Proxy Server Configuration:
  --port PORT           Proxy server port (default: 4000)
  --host HOST           Proxy server host (default: 0.0.0.0)
  --api-key KEY         Backend API key (or set OPENAI_API_KEY env var)
  --base-url URL        Backend API URL (or set OPENAI_BASE_URL env var)
  --model MODEL         Model to use (optional, uses model from request if not set)
  --enable-rl-logging   Enable RL data logging
  --rl-log-dir DIR      RL logging directory (default: ./rl_data)

Claude Code Configuration:
  --claude-auth-token TOKEN   Auth token for Claude Code to use with proxy
  --skip-claude-cli           Skip Claude CLI installation
  --no-bashrc-inject           Don't inject env vars into ~/.bashrc

Script Behavior:
  --setup-only          Only install dependencies, don't start server
  --help                Show this help message

Examples:
  # Complete setup with backend API
  $0 --api-key "your-key" --base-url "https://api.openai.com/v1"

  # Setup only (install deps, configure, but don't start server)
  $0 --setup-only

  # With RL logging
  $0 --api-key "\$KEY" --base-url "\$URL" --enable-rl-logging --rl-log-dir /data/traces

  # Using environment variables
  export OPENAI_API_KEY="your-key"
  export OPENAI_BASE_URL="https://api.example.com/v1"
  $0 --port 8080

Environment Variables:
  OPENAI_API_KEY    Backend API key (alternative to --api-key)
  OPENAI_BASE_URL   Backend API URL (alternative to --base-url)

EOF
}

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[OK]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# =============================================================================
# Validation Functions
# =============================================================================

check_linux() {
    if [ "$(uname -s)" != "Linux" ]; then
        log_error "This script is designed for Linux systems only."
        log_info "Detected OS: $(uname -s)"
        log_info "For macOS, use the standard setup.sh script instead."
        exit 1
    fi
    log_success "Running on Linux"
}

check_not_root() {
    if [ "$(id -u)" = "0" ]; then
        log_error "Do not run this script with sudo or as root."
        echo "Run it as your regular user: ./setup_claude_proxy_linux.sh"
        exit 1
    fi
    log_success "Running as non-root user"
}

check_repo_dir() {
    if [ ! -f "pyproject.toml" ]; then
        log_error "This script must be run from the nemo-switchyard directory."
        echo ""
        echo "Please navigate to the nemo-switchyard directory first:"
        echo "  cd /path/to/nemo-switchyard"
        echo "  ./setup_claude_proxy_linux.sh"
        exit 1
    fi

    # Verify it's actually nemo-switchyard by checking for a specific marker
    if ! grep -q "nemo-switchyard" pyproject.toml 2>/dev/null; then
        log_warn "pyproject.toml found but may not be nemo-switchyard project"
    fi

    log_success "Running from nemo-switchyard directory"
}

check_curl() {
    if ! which curl >/dev/null 2>&1; then
        log_error "curl is required but not installed."
        echo ""
        echo "Install it with:"
        echo "  Ubuntu/Debian: sudo apt-get install curl"
        echo "  Fedora/RHEL:   sudo dnf install curl"
        echo "  Arch:          sudo pacman -S curl"
        exit 1
    fi
    log_success "curl is available"
}

# =============================================================================
# Installation Functions
# =============================================================================

detect_package_manager() {
    if which apt-get >/dev/null 2>&1; then
        PKG_MANAGER="apt"
        PKG_INSTALL="sudo apt-get install -y"
        PKG_UPDATE="sudo apt-get update"
    elif which dnf >/dev/null 2>&1; then
        PKG_MANAGER="dnf"
        PKG_INSTALL="sudo dnf install -y"
        PKG_UPDATE="sudo dnf check-update || true"
    elif which pacman >/dev/null 2>&1; then
        PKG_MANAGER="pacman"
        PKG_INSTALL="sudo pacman -S --noconfirm"
        PKG_UPDATE="sudo pacman -Sy"
    elif which apk >/dev/null 2>&1; then
        PKG_MANAGER="apk"
        PKG_INSTALL="sudo apk add"
        PKG_UPDATE="sudo apk update"
    else
        PKG_MANAGER="unknown"
    fi
    log_info "Detected package manager: $PKG_MANAGER"
}

install_nodejs() {
    if which node >/dev/null 2>&1 && which npm >/dev/null 2>&1; then
        log_success "Node.js already installed: $(node --version)"
        return 0
    fi

    log_info "Installing Node.js..."

    detect_package_manager

    case $PKG_MANAGER in
        apt)
            log_info "Installing Node.js via apt..."
            $PKG_UPDATE
            $PKG_INSTALL nodejs npm
            ;;
        dnf)
            log_info "Installing Node.js via dnf..."
            $PKG_INSTALL nodejs npm
            ;;
        pacman)
            log_info "Installing Node.js via pacman..."
            $PKG_UPDATE
            $PKG_INSTALL nodejs npm
            ;;
        apk)
            log_info "Installing Node.js via apk..."
            $PKG_UPDATE
            $PKG_INSTALL nodejs npm
            ;;
        *)
            log_error "Could not detect package manager. Please install Node.js manually:"
            echo "  https://nodejs.org/en/download/"
            exit 1
            ;;
    esac

    if which node >/dev/null 2>&1 && which npm >/dev/null 2>&1; then
        log_success "Node.js installed: $(node --version)"
    else
        log_error "Failed to install Node.js. Please install manually."
        exit 1
    fi
}

install_claude_cli() {
    if [ "$SKIP_CLAUDE_CLI" = true ]; then
        log_info "Skipping Claude CLI installation (--skip-claude-cli)"
        return 0
    fi

    # Check if claude is already installed
    if which claude >/dev/null 2>&1; then
        log_success "Claude CLI already installed: $(claude --version 2>/dev/null || echo 'installed')"
        return 0
    fi

    log_info "Installing Claude Code CLI..."

    # Use the native installer (recommended, auto-updates)
    curl -fsSL https://claude.ai/install.sh | bash

    # The native installer adds to ~/.local/bin
    export PATH="$HOME/.local/bin:$PATH"

    # Verify installation
    if which claude >/dev/null 2>&1; then
        log_success "Claude CLI installed successfully!"
        log_info "Claude CLI version: $(claude --version 2>/dev/null || echo 'installed')"
    else
        log_warn "Claude CLI installed but not found in PATH."
        log_info "You may need to restart your shell or add ~/.local/bin to PATH"
    fi
}

install_uv() {
    if which uv >/dev/null 2>&1; then
        log_success "uv already installed: $(uv --version)"
        return 0
    fi

    log_info "Installing uv (Python package manager)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh

    # Add uv to PATH for current session
    export PATH="$HOME/.local/bin:$PATH"

    if which uv >/dev/null 2>&1; then
        log_success "uv installed: $(uv --version)"
    else
        log_error "Failed to install uv. Please install manually:"
        echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
        exit 1
    fi
}

setup_python_env() {
    log_info "Setting up Python environment with uv sync..."
    uv sync --extra anthropic
    log_success "Python environment configured (with anthropic/sse-starlette support)"
}

# =============================================================================
# Configuration Functions
# =============================================================================

inject_bashrc_env_vars() {
    if [ "$SKIP_BASHRC_INJECTION" = true ]; then
        log_info "Skipping ~/.bashrc injection (--no-bashrc-inject)"
        return 0
    fi

    local proxy_url="http://localhost:${PORT}"
    local auth_token="${API_KEY:-$OPENAI_API_KEY}"

    local bashrc="$HOME/.bashrc"
    local marker="# >>> nemo-switchyard claude proxy >>>"
    local marker_end="# <<< nemo-switchyard claude proxy <<<"

    # Remove any previous block we added
    if grep -q "$marker" "$bashrc" 2>/dev/null; then
        log_info "Updating existing Claude proxy env vars in ~/.bashrc..."
        sed -i "/$marker/,/$marker_end/d" "$bashrc"
    fi

    log_info "Adding Claude proxy env vars to ~/.bashrc..."
    {
        echo ""
        echo "$marker"
        echo "export ANTHROPIC_BASE_URL=\"${proxy_url}\""
        [ -n "$auth_token" ] && echo "export ANTHROPIC_AUTH_TOKEN=\"${auth_token}\""
        [ -n "$MODEL" ] && echo "export ANTHROPIC_MODEL=\"${MODEL}\""
        echo "export PATH=\"\$HOME/.local/bin:\$HOME/.npm-global/bin:\$PATH\""
        echo "$marker_end"
    } >> "$bashrc"

    log_success "Claude proxy env vars added to ~/.bashrc (will apply to all new terminals)"
}

print_instructions() {
    echo ""
    echo -e "${GREEN}==============================================================================${NC}"
    echo -e "${GREEN}                         Setup Complete!${NC}"
    echo -e "${GREEN}==============================================================================${NC}"
    echo ""

    if [ "$SETUP_ONLY" = true ]; then
        echo -e "${BLUE}Dependencies installed. To start the proxy server:${NC}"
        echo ""
        echo "  source .venv/bin/activate"
        echo "  nemo-switchyard-anthropic --port ${PORT} --host ${HOST} \\"
        if [ -n "$API_KEY" ]; then
            echo "    --api-key \"\$OPENAI_API_KEY\" \\"
        fi
        if [ -n "$BASE_URL" ]; then
            echo "    --base-url \"\$OPENAI_BASE_URL\""
        fi
        echo ""
    fi

    echo -e "${BLUE}To use Claude Code with the proxy:${NC}"
    echo ""
    echo "  1. Start the proxy server (if not already running)"
    echo "  2. Open a new terminal (env vars are auto-loaded from ~/.bashrc), then run:"
    echo ""
    echo "     claude -p \"Hello, world!\""
    echo ""
    echo "  Or in the current terminal, reload ~/.bashrc first:"
    echo ""
    echo "     source ~/.bashrc"
    echo "     claude -p \"Hello, world!\""
    echo ""
}

# =============================================================================
# Cleanup & Signal Handling
# =============================================================================

cleanup() {
    echo ""
    log_info "Shutting down proxy server..."

    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        # Send SIGTERM for graceful shutdown
        kill -TERM "$SERVER_PID" 2>/dev/null

        # Wait up to 5 seconds for graceful exit
        local timeout=5
        while [ $timeout -gt 0 ] && kill -0 "$SERVER_PID" 2>/dev/null; do
            sleep 1
            timeout=$((timeout - 1))
        done

        # Force kill if still running
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            log_warn "Server did not stop gracefully, force killing (PID: $SERVER_PID)..."
            kill -9 "$SERVER_PID" 2>/dev/null
            wait "$SERVER_PID" 2>/dev/null
        fi
    fi

    # Ensure the port is freed
    if command -v fuser >/dev/null 2>&1; then
        fuser -k "${PORT}/tcp" 2>/dev/null || true
    elif command -v lsof >/dev/null 2>&1; then
        local remaining_pid
        remaining_pid=$(lsof -ti :"$PORT" 2>/dev/null || true)
        if [ -n "$remaining_pid" ]; then
            log_warn "Killing remaining process on port ${PORT} (PID: $remaining_pid)..."
            kill -9 $remaining_pid 2>/dev/null || true
        fi
    fi

    log_success "Server stopped and port ${PORT} released."
    exit 0
}

# =============================================================================
# Server Functions
# =============================================================================

start_server() {
    if [ "$SETUP_ONLY" = true ]; then
        log_info "Setup-only mode, not starting server"
        return 0
    fi

    # Use API key from argument or environment variable
    local api_key="${API_KEY:-$OPENAI_API_KEY}"
    local base_url="${BASE_URL:-$OPENAI_BASE_URL}"

    if [ -z "$api_key" ] && [ -z "$base_url" ]; then
        log_warn "No backend API configuration provided."
        log_info "Set --api-key and --base-url, or OPENAI_API_KEY and OPENAI_BASE_URL env vars"
        log_info "Starting server anyway (will fail on API calls without configuration)"
    fi

    # Activate virtual environment
    if [ -f ".venv/bin/activate" ]; then
        log_info "Activating virtual environment..."
        source .venv/bin/activate
    else
        log_error "Virtual environment not found at .venv/bin/activate"
        log_info "Run 'uv sync' first to create the environment"
        exit 1
    fi

    echo ""
    echo -e "${GREEN}Starting Nemo Switchyard server (Anthropic format) on ${HOST}:${PORT}...${NC}"
    echo ""

    # Build command with optional arguments
    CMD="nemo-switchyard-anthropic --host $HOST --port $PORT"

    if [ -n "$api_key" ]; then
        CMD="$CMD --api-key $api_key"
        echo -e "${BLUE}Backend API key:${NC} [configured]"
    fi
    if [ -n "$base_url" ]; then
        CMD="$CMD --base-url $base_url"
        echo -e "${BLUE}Backend URL:${NC} ${base_url}"
    fi
    if [ -n "$MODEL" ]; then
        CMD="$CMD --model $MODEL"
        echo -e "${BLUE}Model:${NC} ${MODEL}"
    fi
    if [ "$ENABLE_RL_LOGGING" = true ]; then
        CMD="$CMD --enable-rl-logging --rl-log-dir $RL_LOG_DIR"
        echo -e "${BLUE}RL logging:${NC} enabled (${RL_LOG_DIR})"
    fi

    echo ""
    echo -e "${YELLOW}Press Ctrl+C to stop the server${NC}"
    echo ""

    # Register signal handlers for clean shutdown
    trap cleanup SIGINT SIGTERM

    # Start the server in the background so we can manage its lifecycle
    $CMD &
    SERVER_PID=$!

    # Wait for the server process (allows trap to fire on Ctrl+C)
    wait "$SERVER_PID" 2>/dev/null
    local exit_code=$?

    # If we get here without the trap, server exited on its own
    SERVER_PID=""
    if [ $exit_code -ne 0 ]; then
        log_error "Server exited with code $exit_code"
        exit $exit_code
    fi
}

# =============================================================================
# Argument Parsing
# =============================================================================

parse_arguments() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --port)
                PORT="$2"
                shift 2
                ;;
            --port=*)
                PORT="${1#*=}"
                shift
                ;;
            --host)
                HOST="$2"
                shift 2
                ;;
            --host=*)
                HOST="${1#*=}"
                shift
                ;;
            --api-key)
                API_KEY="$2"
                shift 2
                ;;
            --api-key=*)
                API_KEY="${1#*=}"
                shift
                ;;
            --base-url)
                BASE_URL="$2"
                shift 2
                ;;
            --base-url=*)
                BASE_URL="${1#*=}"
                shift
                ;;
            --model)
                MODEL="$2"
                shift 2
                ;;
            --model=*)
                MODEL="${1#*=}"
                shift
                ;;
            --claude-auth-token)
                CLAUDE_AUTH_TOKEN="$2"
                shift 2
                ;;
            --claude-auth-token=*)
                CLAUDE_AUTH_TOKEN="${1#*=}"
                shift
                ;;
            --rl-log-dir)
                RL_LOG_DIR="$2"
                shift 2
                ;;
            --rl-log-dir=*)
                RL_LOG_DIR="${1#*=}"
                shift
                ;;
            --enable-rl-logging)
                ENABLE_RL_LOGGING=true
                shift
                ;;
            --skip-claude-cli)
                SKIP_CLAUDE_CLI=true
                shift
                ;;
            --no-bashrc-inject)
                SKIP_BASHRC_INJECTION=true
                shift
                ;;
            --setup-only)
                SETUP_ONLY=true
                shift
                ;;
            --help|-h)
                print_usage
                exit 0
                ;;
            *)
                log_error "Unknown option: $1"
                echo ""
                print_usage
                exit 1
                ;;
        esac
    done
}

# =============================================================================
# Main
# =============================================================================

main() {
    echo ""
    echo -e "${GREEN}==============================================================================${NC}"
    echo -e "${GREEN}           Nemo Switchyard - Claude Proxy Setup for Linux${NC}"
    echo -e "${GREEN}==============================================================================${NC}"
    echo ""

    # Parse command line arguments
    parse_arguments "$@"

    # Step 1: Validate environment
    log_info "Checking prerequisites..."
    check_linux
    check_not_root
    check_repo_dir
    check_curl
    echo ""

    # Step 2: Install dependencies
    log_info "Installing dependencies..."
    install_nodejs
    install_claude_cli
    install_uv
    echo ""

    # Step 3: Setup Python environment
    log_info "Setting up Python environment..."
    setup_python_env
    echo ""

    # Step 4: Inject env vars into ~/.bashrc
    log_info "Configuring environment variables..."
    inject_bashrc_env_vars
    echo ""

    # Step 5: Print instructions
    print_instructions

    # Step 6: Start server (unless --setup-only)
    start_server
}

# Run main with all arguments
main "$@"
