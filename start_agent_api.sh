#!/bin/bash

# SIEM Agent API Startup Script
# This script starts the Agent API server with streaming tool call support

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}╔════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║     SIEM Agent API Server Startup         ║${NC}"
echo -e "${BLUE}╔════════════════════════════════════════════╗${NC}"

# Check if .env file exists
if [ ! -f .env ]; then
    echo -e "${RED}❌ Error: .env file not found${NC}"
    echo -e "${YELLOW}Please create a .env file with your API_KEY${NC}"
    exit 1
fi

# Source environment variables
source .env

# Check if API_KEY is set
if [ -z "$API_KEY" ]; then
    echo -e "${RED}❌ Error: API_KEY not set in .env file${NC}"
    exit 1
fi

echo -e "${GREEN}✅ Environment variables loaded${NC}"

# Check if uv is installed, install if not
if ! command -v uv &> /dev/null; then
    echo -e "${YELLOW}📦 Installing uv package manager...${NC}"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # Add uv to PATH for this session
    export PATH="$HOME/.local/bin:$PATH"
fi

# Verify uv is available
if ! command -v uv &> /dev/null; then
    echo -e "${RED}❌ Failed to install uv. Please install it manually.${NC}"
    exit 1
fi

echo -e "${GREEN}✅ uv is available${NC}"

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo -e "${BLUE}🔧 Creating virtual environment...${NC}"
    uv venv
fi

# Activate virtual environment
echo -e "${BLUE}🔧 Activating virtual environment...${NC}"
source .venv/bin/activate

# Check if dependencies are installed, install if not
if ! python -c "import langchain_openai" 2>/dev/null; then
    echo -e "${BLUE}📦 Installing dependencies...${NC}"

    # If there's a pyproject.toml, use uv sync
    if [ -f "pyproject.toml" ]; then
        echo -e "${BLUE}📦 Using pyproject.toml for dependency management${NC}"
        uv sync
    else
        echo -e "${BLUE}📦 Installing from requirements.txt${NC}"
        # Install dependencies from requirements.txt using uv
        while IFS= read -r package || [[ -n "$package" ]]; do
            # Skip empty lines and comments
            [[ -z "$package" || "$package" =~ ^[[:space:]]*# ]] && continue
            echo -e "${BLUE}📦 Installing $package...${NC}"
            uv add "$package"
        done < requirements.txt
    fi
else
    echo -e "${GREEN}✅ Dependencies are already installed${NC}"
fi

# Function to check if port is in use
check_port() {
    local port=$1
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null ; then
        echo "Port $port is already in use"
        return 1
    else
        echo "Port $port is available"
        return 0
    fi
}

# Function to start a server
start_server() {
    local name=$1
    local port=$2
    local script=$3

    echo -e "${BLUE}🚀 Starting $name on port $port...${NC}"
    python "$script" &
    local pid=$!

    # Wait a moment for server to start
    sleep 3

    # Check if server is still running
    if kill -0 $pid 2>/dev/null; then
        echo -e "${GREEN}✅ $name started successfully (PID: $pid)${NC}"
        return 0
    else
        echo -e "${RED}❌ Failed to start $name${NC}"
        return 1
    fi
}

# Function to kill process using a port (macOS & Linux)
kill_port() {
    local port=$1
    local pid
    pid=$(lsof -t -i ":$port" 2>/dev/null)
    if [ -n "$pid" ]; then
        echo -e "${YELLOW}🔪 Killing process $pid using port $port...${NC}"
        kill -9 $pid 2>/dev/null
        sleep 2
        echo -e "${GREEN}✅ Process killed${NC}"
    fi
}

# Check if required MCP servers are running
echo -e "${BLUE}🔍 Checking MCP servers...${NC}"

check_server() {
    local url=$1
    local name=$2
    if curl -s --max-time 2 "$url" > /dev/null 2>&1; then
        echo -e "${GREEN}✅ $name is running${NC}"
        return 0
    else
        echo -e "${YELLOW}⚠️  $name is not responding at $url${NC}"
        return 1
    fi
}

# Check all MCP servers
ALL_SERVERS_UP=true
SERVERS_TO_START=()

check_server "http://localhost:8000/health" "Analyze CSV Agent (8000)" || { ALL_SERVERS_UP=false; SERVERS_TO_START+=("Analyze CSV Agent:8000:tools/analyze_csv.py"); }
check_server "http://localhost:8001/health" "SIEM Agent (8001)" || { ALL_SERVERS_UP=false; SERVERS_TO_START+=("SIEM Agent:8001:tools/csv_server.py"); }
check_server "http://localhost:8002/health" "CSV Edit Agent (8002)" || { ALL_SERVERS_UP=false; SERVERS_TO_START+=("CSV Edit Agent:8002:tools/edit_csv.py"); }
check_server "http://localhost:8003/health" "ML Agent (8003)" || { ALL_SERVERS_UP=false; SERVERS_TO_START+=("ML Agent:8003:tools/ml_server.py"); }

# Start missing servers
if [ "$ALL_SERVERS_UP" = false ]; then
    echo -e "${YELLOW}⚠️  Some MCP servers are not running. Starting them now...${NC}"
    echo ""

    servers_started=0
    total_servers=${#SERVERS_TO_START[@]}

    for server_info in "${SERVERS_TO_START[@]}"; do
        IFS=':' read -r name port script <<< "$server_info"
        kill_port "$port"
        if start_server "$name" "$port" "$script"; then
            ((servers_started++))
        fi
    done

    if [ $servers_started -eq $total_servers ]; then
        echo -e "${GREEN}✅ All MCP servers started successfully!${NC}"
    else
        echo -e "${RED}❌ Failed to start all MCP servers. Started $servers_started out of $total_servers.${NC}"
        echo -e "${YELLOW}Continuing with Agent API startup anyway...${NC}"
    fi
    echo ""
fi

# Free port 8080 so Agent API can bind (e.g. from a previous run)
echo -e "${BLUE}🔍 Freeing port 8080 for Agent API...${NC}"
kill_port 8080
sleep 1
echo -e "${GREEN}✅ Port 8080 ready for Agent API${NC}"

echo ""

# Start the Agent API server
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}🚀 Starting Agent API Server on port 8080...${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo -e "${GREEN}📡 API Endpoints:${NC}"
echo -e "  ${BLUE}Health Check:${NC}      http://localhost:8080/health"
echo -e "  ${BLUE}List Tools:${NC}        http://localhost:8080/tools"
echo -e "  ${BLUE}Query (Normal):${NC}    POST http://localhost:8080/query"
echo -e "  ${BLUE}Query (Stream):${NC}    POST http://localhost:8080/query/stream"
echo ""
echo -e "${GREEN}🌐 Test Client:${NC}      file://$(pwd)/agent_test_client.html"
echo ""
echo -e "${GREEN}🖥️  Streamlit UI:${NC}      Run 'streamlit run app.py' in another terminal"
echo ""
echo -e "${YELLOW}Press Ctrl+C to stop the server${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

# Run the server
python -m uvicorn agent_api:app --host 0.0.0.0 --port 8080 --reload

