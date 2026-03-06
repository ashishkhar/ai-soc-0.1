
import streamlit as st
import pandas as pd
import asyncio
import os
import time
from dotenv import load_dotenv
from pathlib import Path
from datetime import datetime
import json
import httpx
import aiohttp
import io
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER

load_dotenv()

# API configuration
API_BASE_URL = "http://localhost:8080"

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "tool_calls" not in st.session_state:
    st.session_state.tool_calls = []

if "message_tool_mapping" not in st.session_state:
    st.session_state.message_tool_mapping = {}

# Async function to check API health and get available tools
async def check_api_health():
    """Check if the API server is available and get available tools"""
    try:
        async with httpx.AsyncClient() as client:
            # Check health endpoint
            health_response = await client.get(f"{API_BASE_URL}/health", timeout=5.0)
            if health_response.status_code != 200:
                return False, "API health check failed"

            # Get available tools
            tools_response = await client.get(f"{API_BASE_URL}/tools", timeout=5.0)
            if tools_response.status_code != 200:
                return False, "Failed to get tools list"

            tools_data = tools_response.json()
            return True, tools_data.get("tools", [])
    except Exception as e:
        return False, f"API connection error: {str(e)}"

def render_tool_calls(tool_placeholder, tool_calls):
    """Render tool calls in the placeholder"""
    tool_placeholder.empty()  # Clear previous content

    with tool_placeholder.container():
        if tool_calls:
            # Show all tool calls in descending time order (most recent first)
            for tool_call in reversed(tool_calls):
                tool_name = tool_call.get("tool_name", "unknown")
                arguments = tool_call.get("arguments", "")
                status = tool_call.get("status", "unknown")
                timestamp = tool_call.get("timestamp", "")
                output = tool_call.get("output", None)

                # Truncate arguments to ~500 chars (2 lines approx)
                args_display = str(arguments)[:500]
                if len(str(arguments)) > 500:
                    args_display += "..."

                # Format arguments if they're JSON
                try:
                    if isinstance(arguments, str) and arguments.strip().startswith('{'):
                        args_dict = json.loads(arguments)
                        args_display = json.dumps(args_dict, indent=2)[:500]
                    elif isinstance(arguments, dict):
                        args_display = json.dumps(arguments, indent=2)[:500]
                except:
                    pass

                status_emoji = {
                    "completed": "✅",
                    "running": "🔄",
                    "error": "❌"
                }.get(status, "🔄")
                status_class = "running" if status == "running" else ""
                name_class = "running" if status == "running" else ""

                output_html = ""
                if output and status == "completed":
                    output_display = output[:200] + "..." if len(output) > 200 else output
                    output_html = f'<div class="tool-output">[TOOL END] {output_display}</div>'

                st.markdown(f"""
                    <div class="tool-call-box {status_class}">
                        <div class="tool-header">
                            <div class="tool-name {name_class}">[TOOL START] {tool_name}</div>
                            <div class="tool-timestamp">{timestamp}</div>
                        </div>
                        <div class="tool-params">Arguments: {args_display}</div>
                        {output_html}
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No tool calls yet. Start chatting to see tool usage!")

def format_content_for_pdf(content):
    """Format content for PDF, handling markdown tables and special characters"""
    import re
    
    # Escape special XML/HTML characters for reportlab
    content = content.replace('&', '&amp;')
    content = content.replace('<', '&lt;')
    content = content.replace('>', '&gt;')
    
    # Convert markdown bold to HTML bold
    content = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', content)
    
    # Convert markdown italic to HTML italic
    content = re.sub(r'\*(.*?)\*', r'<i>\1</i>', content)
    
    # Add line breaks for better formatting
    content = content.replace('\n', '<br/>')
    
    return content

def parse_markdown_table(content):
    """Check if content contains a markdown table and parse it"""
    import re
    
    lines = content.split('\n')
    table_data = []
    in_table = False
    
    for i, line in enumerate(lines):
        # Check if line contains pipes (table row)
        if '|' in line:
            # Check if this is a separator line
            if re.match(r'^\s*\|[\s\-:|\-]+\|\s*$', line):
                continue  # Skip separator line
            
            # Parse table row
            cells = [cell.strip() for cell in line.split('|')]
            # Remove empty first/last cells if they exist
            if cells and cells[0] == '':
                cells = cells[1:]
            if cells and cells[-1] == '':
                cells = cells[:-1]
            
            if cells:
                table_data.append(cells)
                in_table = True
        elif in_table:
            # Table ended
            break
    
    return table_data if len(table_data) > 1 else None

def generate_chat_pdf(messages, message_tool_mapping=None):
    """Generate PDF from chat messages with tool calls linked to each message"""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, 
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )
    styles = getSampleStyleSheet()
    story = []

    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        spaceAfter=20,
        alignment=TA_CENTER,
        textColor=colors.HexColor('#1f77b4')
    )

    user_style = ParagraphStyle(
        'UserMessage',
        parent=styles['Normal'],
        fontSize=10,
        leftIndent=10,
        rightIndent=10,
        spaceAfter=8,
        leading=14
    )

    assistant_style = ParagraphStyle(
        'AssistantMessage',
        parent=styles['Normal'],
        fontSize=10,
        leftIndent=10,
        rightIndent=10,
        spaceAfter=8,
        leading=14
    )

    timestamp_style = ParagraphStyle(
        'Timestamp',
        parent=styles['Normal'],
        fontSize=9,
        textColor=colors.HexColor('#666666'),
        alignment=TA_LEFT,
        spaceAfter=4
    )
    
    tool_style = ParagraphStyle(
        'ToolCall',
        parent=styles['Normal'],
        fontSize=8,
        textColor=colors.HexColor('#FF8C00'),
        leftIndent=20,
        fontName='Courier',
        spaceAfter=2
    )
    
    tool_header_style = ParagraphStyle(
        'ToolHeader',
        parent=styles['Normal'],
        fontSize=8,
        textColor=colors.HexColor('#666666'),
        leftIndent=15,
        spaceAfter=3
    )

    # Title
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph(f"🛡️ SIEM Agent Chat Export", title_style))
    story.append(Paragraph(f"<font size=10>{current_time}</font>", timestamp_style))
    story.append(Spacer(1, 0.3 * inch))

    # Add messages
    for i, message in enumerate(messages, 1):
        role = message.get("role", "unknown")
        content = message.get("content", "")
        timestamp = message.get("timestamp", current_time)
        message_id = message.get("id", i)

        # Message header
        role_display = "👤 User" if role == "user" else "🤖 Assistant"
        header_text = f"<b>{role_display}</b> · {timestamp}"
        story.append(Paragraph(header_text, timestamp_style))
        
        # Check if content has a markdown table
        table_data = parse_markdown_table(content)
        
        if table_data:
            # Split content into before-table, table, and after-table
            table_start = content.find('|')
            before_table = content[:table_start].strip()
            
            # Add text before table
            if before_table:
                formatted_content = format_content_for_pdf(before_table)
                style = user_style if role == "user" else assistant_style
                story.append(Paragraph(formatted_content, style))
            
            # Add table
            table_style = TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4CAF50')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 9),
                ('FONTSIZE', (0, 1), (-1, -1), 8),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
                ('TOPPADDING', (0, 0), (-1, 0), 8),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f0f0f0')])
            ])
            
            t = Table(table_data, repeatRows=1)
            t.setStyle(table_style)
            story.append(t)
            story.append(Spacer(1, 0.1 * inch))
        else:
            # Regular content without table
            formatted_content = format_content_for_pdf(content)
            style = user_style if role == "user" else assistant_style
            story.append(Paragraph(formatted_content, style))

        # Add tool calls for this specific message if user role
        if role == "user" and message_tool_mapping and message_id in message_tool_mapping:
            tool_calls_for_message = message_tool_mapping[message_id]
            if tool_calls_for_message:
                story.append(Spacer(1, 0.05 * inch))
                story.append(Paragraph("<i>Tools used:</i>", tool_header_style))
                for tool_call in tool_calls_for_message:
                    tool_name = tool_call.get("tool_name", "unknown")
                    status = tool_call.get("status", "unknown")
                    tool_timestamp = tool_call.get("timestamp", "")
                    
                    status_symbol = {"completed": "✓", "running": "⟳", "error": "✗"}.get(status, "?")
                    tool_text = f"[{status_symbol}] {tool_name} ({tool_timestamp})"
                    story.append(Paragraph(tool_text, tool_style))
                story.append(Spacer(1, 0.05 * inch))

        story.append(Spacer(1, 0.15 * inch))

    doc.build(story)
    buffer.seek(0)
    return buffer

# Async function to process query with real-time tool updates via API
async def process_query(user_query, tool_placeholder):
    """Process query using the FastAPI streaming endpoint"""
    tool_calls = []

    # Append user message with unique ID
    current_message_count = len(st.session_state.messages)
    message_id = current_message_count + 1  # Use position as ID
    st.session_state.messages.append({
        "role": "user", 
        "content": user_query,
        "id": message_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

    try:
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                f"{API_BASE_URL}/query/stream",
                json={
                    "query": user_query,
                    "max_tokens": 50000,
                    "temperature": 0
                },
                headers={"Accept": "text/event-stream"}
            ) as response:
                if response.status_code != 200:
                    error_msg = f"API Error: {response.status_code} - {response.text}"
                    st.error(error_msg)
                    return error_msg

                # Process streaming response
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue

                    # Parse SSE format (data: {...})
                    if line.startswith("data: "):
                        try:
                            event_data = json.loads(line[6:])  # Remove "data: " prefix
                            event_type = event_data.get("type")

                            if event_type == "tool_start":
                                # Add new tool call
                                tool_call = {
                                    "tool_name": event_data.get("tool_name", "unknown"),
                                    "arguments": event_data.get("arguments", ""),
                                    "status": "running",
                                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                                    "output": None
                                }
                                tool_calls.append(tool_call)

                            elif event_type == "tool_complete":
                                # Update latest tool call with output
                                if tool_calls:
                                    tool_calls[-1]["status"] = "completed"
                                    tool_calls[-1]["output"] = event_data.get("output", "")[:200]

                            elif event_type == "tool_error":
                                # Mark tool call as error
                                if tool_calls:
                                    tool_calls[-1]["status"] = "error"
                                    tool_calls[-1]["output"] = f"Error: {event_data.get('error', '')}"

                            elif event_type == "response":
                                # Final response received
                                response_content = event_data.get("content", "")
                                # Append assistant message
                                st.session_state.messages.append({
                                    "role": "assistant", 
                                    "content": response_content,
                                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                })
                                # Update tool calls in session state
                                st.session_state.tool_calls.extend(tool_calls)
                                # Map tool calls to this message
                                st.session_state.message_tool_mapping[message_id] = tool_calls.copy()
                                return response_content

                            elif event_type == "error":
                                error_msg = f"Agent Error: {event_data.get('error', 'Unknown error')}"
                                st.error(error_msg)
                                return error_msg

                            # Update UI with current tool calls
                            render_tool_calls(tool_placeholder, tool_calls)

                        except json.JSONDecodeError as e:
                            st.warning(f"Failed to parse streaming data: {e}")

    except Exception as e:
        error_msg = f"Connection Error: {str(e)}"
        st.error(error_msg)
        return error_msg

# Page config
st.set_page_config(
    page_title="SIEM Agent UI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .stTextInput > div > div > input {
        background-color: #262730;
    }
    .tool-call-box {
        background-color: #1a1a1a;
        padding: 12px;
        border-radius: 6px;
        margin-bottom: 12px;
        border-left: 4px solid #4CAF50;
        font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
    }
    .tool-call-box.running {
        border-left: 4px solid #FFA726;
        animation: pulse 1.5s ease-in-out infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.7; }
    }
    .tool-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    .tool-name {
        color: #4CAF50;
        font-weight: bold;
        font-size: 13px;
    }
    .tool-name.running {
        color: #FFA726;
    }
    .tool-timestamp {
        color: #666;
        font-size: 11px;
    }
    .tool-params {
        color: #B0B0B0;
        font-size: 11px;
        margin-top: 5px;
        line-height: 1.4;
        max-height: 60px;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .tool-output {
        color: #81C784;
        font-size: 11px;
        margin-top: 5px;
        padding-top: 5px;
        border-top: 1px solid #333;
    }
    </style>
""", unsafe_allow_html=True)

# Main title
st.title("🛡️ SIEM Agent Interface")

# Check API health
with st.spinner("Checking API connection..."):
    api_healthy, tools_info = asyncio.run(check_api_health())

if not api_healthy:
    st.error(f"❌ API Connection Failed: {tools_info}")
    st.stop()

st.success(f"✅ API Connected - Available tools: {len(tools_info)}")

# Display available tools
with st.expander("🔧 Available Tools"):
    for tool in tools_info:
        st.write(f"**{tool['name']}**: {tool['description']}")

# Create three columns
left_col, middle_col, right_col = st.columns([1, 2, 1.5])

# LEFT COLUMN - Tool Calls
with left_col:
    st.subheader("🔧 Tool Calls")

    # Create a placeholder for real-time tool updates
    tool_placeholder = st.empty()

    # Display current tool calls (for when not processing)
    with tool_placeholder.container():
        if st.session_state.tool_calls:
            # Show all tool calls in descending time order (most recent first)
            for tool_call in reversed(st.session_state.tool_calls):
                tool_name = tool_call.get("tool_name", "unknown")
                arguments = tool_call.get("arguments", "")
                status = tool_call.get("status", "unknown")
                timestamp = tool_call.get("timestamp", "")
                output = tool_call.get("output", None)

                # Truncate arguments to ~500 chars (2 lines approx)
                args_display = str(arguments)[:500]
                if len(str(arguments)) > 500:
                    args_display += "..."

                # Format arguments if they're JSON
                try:
                    if isinstance(arguments, str) and arguments.strip().startswith('{'):
                        args_dict = json.loads(arguments)
                        args_display = json.dumps(args_dict, indent=2)[:500]
                    elif isinstance(arguments, dict):
                        args_display = json.dumps(arguments, indent=2)[:500]
                except:
                    pass

                status_emoji = {
                    "completed": "✅",
                    "running": "🔄",
                    "error": "❌"
                }.get(status, "🔄")
                status_class = "running" if status == "running" else ""
                name_class = "running" if status == "running" else ""

                output_html = ""
                if output and status == "completed":
                    output_display = output[:200] + "..." if len(output) > 200 else output
                    output_html = f'<div class="tool-output">[TOOL END] {output_display}</div>'

                st.markdown(f"""
                    <div class="tool-call-box {status_class}">
                        <div class="tool-header">
                            <div class="tool-name {name_class}">[TOOL START] {tool_name}</div>
                            <div class="tool-timestamp">{timestamp}</div>
                        </div>
                        <div class="tool-params">Arguments: {args_display}</div>
                        {output_html}
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No tool calls yet. Start chatting to see tool usage!")
    
    # Clear button
    if st.button("🗑️ Clear Tool Calls"):
        st.session_state.tool_calls = []
        st.rerun()

# MIDDLE COLUMN - Chat Interface
with middle_col:
    st.subheader("💬 Chat")
    
    # Chat container
    chat_container = st.container(height=500)
    
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])
    
    # Chat input
    user_input = st.chat_input("Ask about your SIEM data...")
    
    if user_input:
        with chat_container:
            with st.chat_message("user"):
                st.write(user_input)
        
        with st.spinner("Agent is thinking..."):
            response = asyncio.run(process_query(user_input, tool_placeholder))
        
        with chat_container:
            with st.chat_message("assistant"):
                st.write(response)
        
        st.rerun()
    
    # Export and Clear buttons
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📄 Export Chat as PDF"):
            if st.session_state.messages:
                try:
                    # Add timestamp and ID to each message if not present
                    messages_with_timestamps = []
                    for i, msg in enumerate(st.session_state.messages):
                        msg_copy = msg.copy()
                        if "timestamp" not in msg_copy:
                            msg_copy["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        if "id" not in msg_copy:
                            msg_copy["id"] = i + 1
                        messages_with_timestamps.append(msg_copy)

                    pdf_buffer = generate_chat_pdf(messages_with_timestamps, st.session_state.message_tool_mapping)

                    # Create download button for PDF
                    st.download_button(
                        label="⬇️ Download PDF",
                        data=pdf_buffer,
                        file_name=f"siem_chat_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf",
                        key="pdf_download"
                    )
                    st.success("✅ PDF generated successfully!")
                except Exception as e:
                    st.error(f"❌ Error generating PDF: {e}")
            else:
                st.warning("⚠️ No messages to export")

    with col2:
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.session_state.message_tool_mapping = {}
            st.rerun()

# RIGHT COLUMN - CSV Display
with right_col:
    st.subheader("📊 CSV Data")
    
    # Try to load edited CSV first, fallback to original
    csv_path = Path("dataset/siem_data_edit.csv")
    if not csv_path.exists():
        csv_path = Path("dataset/siem_data.csv")
    
    try:
        if csv_path.exists():
            df = pd.read_csv(csv_path, low_memory=False)

            # Limit display to first 100,000 rows to avoid memory issues
            total_rows = len(df)
            display_rows = min(100000, total_rows)

            st.caption(f"📁 {csv_path.name} ({total_rows:,} rows, {len(df.columns)} cols - showing first {display_rows:,} rows)")

            # Display only first 100,000 rows
            df_display = df.head(display_rows)
            st.dataframe(
                df_display,
                height=500,
                width="stretch"
            )

            # Download button for full file
            csv_data = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="⬇️ Download Full CSV",
                data=csv_data,
                file_name=csv_path.name,
                mime="text/csv",
            )
        else:
            st.warning("No CSV file found")
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
    
    # Refresh button
    if st.button("🔄 Refresh CSV"):
        st.rerun()

# Footer
st.markdown("---")
st.caption("SIEM Agent powered by LangChain MCP and Streamlit")

