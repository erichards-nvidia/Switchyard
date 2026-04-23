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
    echo "Run it as your regular user: ./setup_dev.sh"
    exit 1
fi

echo -e "${GREEN}=== Nemo Switchyard Dev Setup ===${NC}"
echo -e "${BLUE}This installs everything from setup.sh plus Docker and terminal-bench.${NC}"
echo ""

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

# -----------------------------------------------------------------------
# Step 1: Run setup.sh --dev to get base dependencies
# -----------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo -e "${GREEN}[1/3] Running base setup (setup.sh --dev)...${NC}"
echo -e "${BLUE}--------------------------------------------------------------${NC}"

# Forward --python flag if provided
PYTHON_FLAG=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --python)
            PYTHON_FLAG="--python $2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --python VER  Specify Python version (e.g., 3.11, 3.12)"
            echo "  --help        Show this help message"
            echo ""
            echo "This script runs setup.sh --dev, then installs:"
            echo "  - Docker (if not already installed)"
            echo "  - terminal-bench CLI (via uv tool install)"
            echo ""
            echo "Examples:"
            echo "  $0                    # Full dev setup"
            echo "  $0 --python 3.12      # Dev setup with Python 3.12"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            echo "Run $0 --help for usage."
            exit 1
            ;;
    esac
done

bash "${SCRIPT_DIR}/setup.sh" --dev $PYTHON_FLAG

echo ""
echo -e "${BLUE}--------------------------------------------------------------${NC}"
echo -e "${GREEN}Base setup complete.${NC}"
echo ""

# -----------------------------------------------------------------------
# Step 2: Install Docker
# -----------------------------------------------------------------------

install_docker() {
    echo -e "${GREEN}[2/3] Checking Docker...${NC}"

    if which docker >/dev/null 2>&1; then
        echo -e "${BLUE}Docker already installed: $(docker --version)${NC}"

        # Check if Docker daemon is running
        if docker info >/dev/null 2>&1; then
            echo -e "${GREEN}Docker daemon is running.${NC}"
        else
            echo -e "${YELLOW}Docker is installed but the daemon is not running.${NC}"
            if [ "$OS" = "macos" ]; then
                echo -e "${YELLOW}Starting Docker Desktop...${NC}"
                open -a Docker 2>/dev/null || true
                echo -e "${YELLOW}Please wait for Docker Desktop to finish starting, then re-run if needed.${NC}"
            else
                echo -e "${YELLOW}Start the Docker daemon with:${NC}"
                echo -e "  ${BLUE}sudo systemctl start docker${NC}"
            fi
        fi
        return 0
    fi

    echo -e "${YELLOW}Docker not found. Installing...${NC}"

    if [ "$OS" = "macos" ]; then
        if which brew >/dev/null 2>&1; then
            echo -e "${YELLOW}Installing Docker via Homebrew cask...${NC}"
            brew install --cask docker
            echo ""
            echo -e "${YELLOW}Docker Desktop installed. Please launch it from Applications.${NC}"
            echo -e "${YELLOW}After Docker Desktop is running, re-run this script or proceed manually.${NC}"
        else
            echo -e "${RED}Homebrew not found. Please install Docker Desktop manually:${NC}"
            echo "  https://docs.docker.com/desktop/install/mac-install/"
            echo ""
            echo -e "${YELLOW}After installing, re-run this script.${NC}"
            return 1
        fi

    elif [ "$OS" = "linux" ]; then
        # Use Docker's convenience script for broad distro support
        if which apt-get >/dev/null 2>&1; then
            echo -e "${YELLOW}Installing Docker via apt...${NC}"
            sudo apt-get update
            sudo apt-get install -y ca-certificates curl gnupg
            sudo install -m 0755 -d /etc/apt/keyrings
            curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg 2>/dev/null || true
            sudo chmod a+r /etc/apt/keyrings/docker.gpg
            echo \
              "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
              $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
              sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
            sudo apt-get update
            sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
        elif which dnf >/dev/null 2>&1; then
            echo -e "${YELLOW}Installing Docker via dnf...${NC}"
            sudo dnf -y install dnf-plugins-core
            sudo dnf config-manager --add-repo https://download.docker.com/linux/fedora/docker-ce.repo
            sudo dnf install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
        elif which pacman >/dev/null 2>&1; then
            echo -e "${YELLOW}Installing Docker via pacman...${NC}"
            sudo pacman -S --noconfirm docker docker-compose
        else
            echo -e "${RED}Could not detect package manager. Please install Docker manually:${NC}"
            echo "  https://docs.docker.com/engine/install/"
            return 1
        fi

        # Start and enable Docker
        echo -e "${YELLOW}Starting Docker daemon...${NC}"
        sudo systemctl start docker
        sudo systemctl enable docker

        # Add current user to docker group (avoids needing sudo for docker commands)
        if ! groups | grep -q docker; then
            echo -e "${YELLOW}Adding $USER to the docker group...${NC}"
            sudo usermod -aG docker "$USER"
            echo -e "${YELLOW}Note: You may need to log out and back in for group changes to take effect.${NC}"
        fi
    else
        echo -e "${RED}Unsupported OS for automatic Docker installation.${NC}"
        echo "Please install Docker manually: https://docs.docker.com/engine/install/"
        return 1
    fi

    # Verify
    if which docker >/dev/null 2>&1; then
        echo -e "${GREEN}Docker installed: $(docker --version)${NC}"
    else
        echo -e "${YELLOW}Docker installed but may require a shell restart to appear in PATH.${NC}"
    fi
}

install_docker

echo ""

# -----------------------------------------------------------------------
# Step 3: Install terminal-bench CLI
# -----------------------------------------------------------------------

install_terminal_bench() {
    echo -e "${GREEN}[3/3] Installing/upgrading terminal-bench CLI...${NC}"

    # Ensure uv is available (setup.sh should have installed it)
    if ! which uv >/dev/null 2>&1; then
        export PATH="$HOME/.local/bin:$PATH"
    fi

    if ! which uv >/dev/null 2>&1; then
        echo -e "${RED}uv not found. Cannot install terminal-bench.${NC}"
        echo "Install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"
        return 1
    fi

    # Always install/upgrade to the latest stable version.
    # --upgrade ensures an existing install is brought up to date.
    if which tb >/dev/null 2>&1 || which terminal-bench >/dev/null 2>&1; then
        CURRENT_VERSION=$(tb --version 2>/dev/null || terminal-bench --version 2>/dev/null || echo 'unknown')
        echo -e "${BLUE}terminal-bench currently installed: ${CURRENT_VERSION}${NC}"
        echo -e "${YELLOW}Upgrading to latest version...${NC}"
    else
        echo -e "${YELLOW}Installing terminal-bench via uv...${NC}"
    fi

    uv tool install --upgrade terminal-bench

    # Verify
    if which tb >/dev/null 2>&1; then
        echo -e "${GREEN}terminal-bench installed successfully!${NC}"
        echo -e "${BLUE}tb version: $(tb --version 2>/dev/null || echo 'installed')${NC}"
    elif which terminal-bench >/dev/null 2>&1; then
        echo -e "${GREEN}terminal-bench installed successfully!${NC}"
        echo -e "${BLUE}terminal-bench version: $(terminal-bench --version 2>/dev/null || echo 'installed')${NC}"
    else
        echo -e "${YELLOW}terminal-bench installed but not found in PATH.${NC}"
        echo -e "${YELLOW}You may need to add uv's tool bin to your PATH:${NC}"
        if [ "$OS" = "macos" ]; then
            echo -e "  ${BLUE}echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.zshrc${NC}"
        else
            echo -e "  ${BLUE}echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.bashrc${NC}"
        fi
    fi
}

install_terminal_bench

# -----------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------

echo ""
echo -e "${GREEN}=== Dev Setup Complete! ===${NC}"
echo ""
echo "What was installed:"
echo -e "  ${BLUE}1.${NC} Base dependencies (via setup.sh --dev)"
echo -e "  ${BLUE}2.${NC} Docker (for TerminalBench tasks)"
echo -e "  ${BLUE}3.${NC} terminal-bench CLI (tb command)"
echo ""
echo "To activate the virtual environment:"
if [ "$OS" = "macos" ]; then
    echo -e "  ${YELLOW}source .venv/bin/activate${NC}"
else
    echo -e "  ${YELLOW}source .venv/bin/activate${NC}"
fi
echo ""
echo "To verify everything works:"
echo -e "  ${YELLOW}docker info${NC}                    # Docker is running"
echo -e "  ${YELLOW}tb --version${NC}                   # terminal-bench CLI"
echo -e "  ${YELLOW}uv run python -m pytest --co -q tests/offline_production_tests/test_routellm_router.py${NC}"
echo ""
echo "To run the RouteLLM router tests:"
echo -e "  ${YELLOW}uv run python -m pytest tests/offline_production_tests/test_routellm_router.py -v${NC}"
echo ""
echo "To run a quick TerminalBench smoke test manually (two terminals):"
echo -e "  ${YELLOW}# Terminal 1:${NC}"
echo -e "  ${YELLOW}nemo-switchyard-v2 random-routing \\${NC}"
echo -e "  ${YELLOW}  --strong-model openai/openai/openai/gpt-5.2 \\${NC}"
echo -e "  ${YELLOW}  --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \\${NC}"
echo -e "  ${YELLOW}  --strong-probability 0.5 --port 4000${NC}"
echo -e "  ${YELLOW}# Terminal 2:${NC}"
echo -e "  ${YELLOW}./benchmark/run_terminal_bench_harbor.sh --smoke${NC}"
