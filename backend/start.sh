#!/bin/bash

# RL Playground Backend Startup Script

echo "🚀 Starting RL Playground Backend..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Check if dependencies are installed
if [ ! -f "venv/lib/python*/site-packages/fastapi/__init__.py" ]; then
    echo "📥 Installing dependencies..."
    pip install -r requirements.txt
else
    echo "✅ Dependencies already installed"
fi

# Run validation
echo "🧪 Running setup validation..."
python test_setup.py

if [ $? -eq 0 ]; then
    echo "✅ Validation passed!"
    echo "🌟 Starting server..."
    python main.py
else
    echo "❌ Validation failed. Please check the errors above."
    exit 1
fi
