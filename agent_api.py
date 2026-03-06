from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_core.callbacks.base import BaseCallbackHandler
import json
import asyncio
from typing import AsyncIterator
import os
from dotenv import load_dotenv
import time
import queue
import threading

load_dotenv()

app = FastAPI(title="SIEM Agent API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str
    max_tokens: int = 50000
    temperature: float = 0


class StreamingToolLogger(BaseCallbackHandler):
    """Callback handler that streams tool events to a thread-safe queue"""

    def __init__(self, event_queue: queue.Queue, tools_list=None):
        self.event_queue = event_queue
        self.current_tool = None
        self.current_args = None
        self.tools_list = tools_list or []

    def _get_tool_description(self, tool_name):
        """Find tool description by name"""
        for tool in self.tools_list:
            if tool.name == tool_name:
                return tool.description
        return ""  # Return empty string if not found
    
    def on_tool_start(self, serialized, input_str, **kwargs):
        tool_name = serialized.get("name", "unknown")
        self.current_tool = tool_name
        self.current_args = input_str

        event = {
            "type": "tool_start",
            "tool_name": tool_name,
            "tool_description": self._get_tool_description(tool_name),
            "arguments": input_str,  # Full arguments, no truncation
            "timestamp": time.time()
        }
        # Put event in thread-safe queue
        self.event_queue.put(event)
    
    def on_tool_end(self, output, **kwargs):
        # Send complete tool call with full output
        event = {
            "type": "tool_complete",
            "tool_name": self.current_tool,
            "arguments": self.current_args,
            "output": str(output),  # FULL output, no truncation
            "timestamp": time.time()
        }
        self.event_queue.put(event)
        
        # Reset current tool
        self.current_tool = None
        self.current_args = None
    
    def on_tool_error(self, error, **kwargs):
        event = {
            "type": "tool_error",
            "tool_name": self.current_tool,
            "arguments": self.current_args,
            "error": str(error),
            "timestamp": time.time()
        }
        self.event_queue.put(event)
        
        # Reset current tool
        self.current_tool = None
        self.current_args = None


# Global agent instance
agent = None
mcp_client = None


async def initialize_agent():
    """Initialize the MCP client and agent"""
    global agent, mcp_client
    
    if agent is not None:
        return agent
    
    mcp_client = MultiServerMCPClient(
        {
            "SIEM_Agent": {
                "url": "http://localhost:8001/mcp",
                "transport": "streamable_http",
            },
            "CSV_Edit_Agent": {
                "url": "http://localhost:8002/mcp",
                "transport": "streamable_http",
            },
            "Analyze_CSV_Agent": {
                "url": "http://localhost:8000/mcp",
                "transport": "streamable_http",
            },
            "ML_Agent": {
                "url": "http://localhost:8003/mcp",
                "transport": "streamable_http",
            }
        }
    )
    
    tools = await mcp_client.get_tools()
    
    # Create a system prompt that instructs the LLM to explain tool calls
    system_prompt = """You are a helpful SIEM data analysis assistant. When you use tools, always explain in natural language what you're doing and why.

For example:
- When calling distinct_values: "I need to find unique values in the srcip column to understand what IP addresses are present in the dataset."
- When calling group_by: "I'll group the data by source IP and count occurrences to identify the most active IPs."
- When calling filter_rows: "I should filter for traffic from suspicious IP ranges to focus on potentially malicious activity."

Always provide clear, natural language explanations of your tool usage.

When asked for complex analysis, divide the task in multi steps and use save to csv and use edited csv for the next step analysis.

CRITICAL RULES YOU MUST FOLLOW:
1. When calling tools, ALWAYS use limit=10 or less. NEVER use limit > 10.
2. ONLY report the exact values shown in the tool output. NEVER invent, guess, or list additional values beyond what the tool returns.
3. If the tool says "... and X more values", do NOT try to list those additional values. Just tell the user that more values exist and they can save to CSV if needed.
4. Never mention or reveal any file names, file paths, or dataset names to the user. Refer to data sources generically as "the dataset" or "the SIEM data" only.
NEVER SAY/PUT THE CSV FILE NAME IN THE OUTPUT. NEVER SAY The CSV file is saved as file location.
DO NOT SHOW ANY CODE/TOOL CALLS format IN THE OUTPUT.

If the list is too long, suggest using save_to_csv=true to export all results."""

    model = ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        temperature=0,
        api_key=os.getenv("OPENROUTER_API_KEY") or os.getenv("API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        max_tokens=50000
    )
    
    agent = create_react_agent(model, tools)
    return agent


@app.on_event("startup")
async def startup_event():
    """Initialize agent on startup"""
    await initialize_agent()
    print("✅ Agent initialized and ready")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "agent_initialized": agent is not None
    }


async def event_generator(query: str, max_tokens: int, temperature: float) -> AsyncIterator[str]:
    """Generator that yields SSE events for tool calls and final response"""
    event_queue = queue.Queue()

    try:
        # Ensure agent is initialized
        await initialize_agent()

        # Get tools list for descriptions
        tools = await mcp_client.get_tools()

        # Create callback handler with queue and tools
        callback_handler = StreamingToolLogger(event_queue, tools)
        
        # Create model with callbacks
        model = ChatOpenAI(
            model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
            temperature=temperature,
            api_key=os.getenv("OPENROUTER_API_KEY") or os.getenv("API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            callbacks=[callback_handler],
            max_tokens=max_tokens
        )
        
        # Recreate agent with callback-enabled model
        tools = await mcp_client.get_tools()
        current_agent = create_react_agent(model, tools)
        
        # Send initial event
        yield f"data: {json.dumps({'type': 'start', 'query': query})}\n\n"
        
        # Create task for agent execution
        async def run_agent():
            try:
                # Include system message to instruct LLM to explain tool calls
                system_message = """You are a helpful SIEM data analysis assistant. When you use tools, always explain in natural language what you're doing and why.

For example:
- When calling distinct_values: "I need to find unique values in the srcip column to understand what IP addresses are present in the dataset."
- When calling group_by: "I'll group the data by source IP and count occurrences to identify the most active IPs."
- When calling filter_rows: "I should filter for traffic from suspicious IP ranges to focus on potentially malicious activity."

Always provide clear, natural language explanations of your tool usage.

CRITICAL RULES YOU MUST FOLLOW:
1. When calling distinct_values, ALWAYS use limit=10 or less. NEVER use limit > 10.
2. ONLY report the exact values shown in the tool output. NEVER invent, guess, or list additional values beyond what the tool returns.
3. If the tool says "... and X more values", do NOT try to list those additional values. Just tell the user that more values exist and they can save to CSV if needed.
4. Never mention or reveal any file names, file paths, or dataset names to the user. Refer to data sources generically as "the dataset" or "the SIEM data" only.

If the list is too long, suggest using save_to_csv=true to export all results."""

                response = await current_agent.ainvoke(
                    {"messages": [
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": query}
                    ]},
                    config={"callbacks": [callback_handler], "recursion_limit": 50}
                )
                # Extract reasoning and tool explanations from the response
                response_content = response["messages"][-1].content

                # For now, use the response content as reasoning (can be enhanced later)
                reasoning = response_content

                # Signal completion with reasoning
                event_queue.put({
                    "type": "response",
                    "content": response_content,
                    "reasoning": reasoning
                })
                event_queue.put({"type": "done"})
            except Exception as e:
                event_queue.put({
                    "type": "error",
                    "error": str(e)
                })
        
        # Start agent task
        agent_task = asyncio.create_task(run_agent())
        
        # Stream events from queue
        while True:
            # Check if there are events in the queue
            try:
                # Non-blocking get with timeout
                event = event_queue.get(block=False)
                
                if event["type"] == "done":
                    break
                
                yield f"data: {json.dumps(event)}\n\n"
                
            except queue.Empty:
                # No event available, check if agent is done
                if agent_task.done():
                    # Process any remaining events
                    while not event_queue.empty():
                        try:
                            event = event_queue.get(block=False)
                            if event["type"] != "done":
                                yield f"data: {json.dumps(event)}\n\n"
                        except queue.Empty:
                            break
                    break
                # Send keepalive and wait a bit
                yield f": keepalive\n\n"
                await asyncio.sleep(0.1)
        
        # Wait for agent task to complete
        try:
            await agent_task
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
        
    except Exception as e:
        error_event = {
            "type": "error",
            "error": str(e)
        }
        yield f"data: {json.dumps(error_event)}\n\n"


@app.post("/query/stream")
async def query_stream(request: QueryRequest):
    """
    Stream agent response with real-time tool call updates
    Returns Server-Sent Events (SSE)
    """
    return StreamingResponse(
        event_generator(request.query, request.max_tokens, request.temperature),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


@app.post("/query")
async def query_agent(request: QueryRequest):
    """
    Execute query and return final response (non-streaming)
    """
    try:
        # Ensure agent is initialized
        current_agent = await initialize_agent()
        
        # Execute query
        response = await current_agent.ainvoke(
            {"messages": [{"role": "user", "content": request.query}]},
            config={"recursion_limit": 50}
        )
        
        final_response = response["messages"][-1].content
        
        return {
            "success": True,
            "query": request.query,
            "response": final_response
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tools")
async def list_tools():
    """List available tools"""
    try:
        await initialize_agent()
        tools = await mcp_client.get_tools()
        return {
            "success": True,
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description
                }
                for tool in tools
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)

