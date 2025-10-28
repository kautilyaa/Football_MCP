# Football Player Re-Identification System

## Quick Start Guide

This system provides AI-powered football player tracking and re-identification using MCP (Model Context Protocol) and Streamlit.

### Prerequisites

1. **Python 3.11+** with pip
2. **Node.js** (for Supergateway)
3. **YOLO model** (`data/models/best.pt`)

### Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install Node.js dependencies:**
   ```bash
   npm install -g supergateway
   ```

### Running the System

#### Option 1: Using the Helper Script (Recommended)

1. **Start the MCP server:**
   ```bash
   python start_mcp_server.py
   ```

2. **In a new terminal, start the Streamlit app:**
   ```bash
   streamlit run src/ui/streamlit_app.py
   ```

#### Option 2: Manual Setup

1. **Start MCP server with Supergateway:**
   ```bash
   npx -y supergateway --stdio "python -m src.mcp_server.football_mcp" --port 8000 --cors
   ```

2. **Start Streamlit app:**
   ```bash
   streamlit run src/ui/streamlit_app.py
   ```

### Usage

1. **Open your browser** to `http://localhost:8501` (Streamlit default port)
2. **Upload a football match video** using the sidebar
3. **Configure detection settings:**
   - Detection Confidence (0.0-1.0)
   - Re-ID Similarity threshold (0.0-1.0)
4. **Enable analysis options:**
   - Player Tracking
   - Re-entry Detection
   - Statistics Generation
5. **Click "Start Analysis"** to process the video
6. **View results** in the right panel and query the AI interface

### Features

- **Player Detection:** YOLO-based player detection
- **Player Tracking:** Kalman filter-based tracking
- **Re-identification:** Feature-based player re-identification
- **Re-entry Detection:** Find players who left and returned
- **Statistics:** Player movement analysis and heatmaps
- **AI Query Interface:** Natural language queries about the match

### Troubleshooting

#### Import Error: `cannot import name 'Client' from 'mcp'`

This error has been fixed! The system now uses a custom HTTP-based MCP client instead of the problematic direct import.

#### MCP Server Not Running

If you see "MCP server not running" in the Streamlit app:
1. Make sure the MCP server is started (see running instructions above)
2. Check that port 8000 is available
3. Verify the server is accessible at `http://localhost:8000/health`

#### Model Not Found

Ensure you have the YOLO model file at `data/models/best.pt`. If missing:
1. Train your own model using `train_model.py`
2. Or download a pre-trained football detection model

### Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Streamlit UI  │────│   MCP Server    │────│  AI Components │
│                 │    │                 │    │                 │
│ - Video Upload  │    │ - Tool Registry │    │ - YOLO Detector │
│ - Configuration │    │ - HTTP/SSE API  │    │ - Kalman Tracker│
│ - Results Display│    │ - Async Tools   │    │ - ReID Features │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### API Endpoints

When the MCP server is running, these endpoints are available:

- `GET /health` - Server health check
- `POST /message` - MCP tool calls
- `GET /sse` - Server-sent events

### Development

To extend the system:

1. **Add new tools** in `src/mcp_server/football_mcp.py`
2. **Update UI** in `src/ui/streamlit_app.py`
3. **Add components** in respective `src/` subdirectories

### Support

For issues or questions, check the logs in the terminal where you started the MCP server.
