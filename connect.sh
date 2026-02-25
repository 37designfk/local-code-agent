#!/bin/bash
# Ubuntu Ollama SSH tunnel
if lsof -i :11434 >/dev/null 2>&1; then
    echo "Port 11434 is already in use:"
    lsof -i :11434 | head -5
    echo ""
    echo "Already connected, or local Ollama is running."
    echo "To kill existing connection: kill $(lsof -ti :11434)"
    exit 0
fi
echo "Connecting to Ubuntu Ollama via SSH tunnel..."
echo "Local http://localhost:11434 → Ubuntu Ollama"
echo "Press Ctrl+C to disconnect"
ssh -N -L 11434:localhost:11434 u
