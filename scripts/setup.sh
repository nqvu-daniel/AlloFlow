#!/bin/bash

# AlloFlow Setup Script
# Installs dependencies and sets up development environment

set -e  # Exit on error

echo "🧬 AlloFlow Setup Script"
echo "======================="

# Check Python version
python_version=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
required_version="3.9"

if [ "$(echo "$python_version >= $required_version" | bc -l)" -eq 0 ]; then
    echo "❌ Python 3.9+ required, found: $python_version"
    exit 1
fi

echo "✅ Python version: $python_version"

# Ask user for installation mode
echo ""
echo "Select installation mode:"
echo "1) Lite mode (CPU-only, fast setup)"
echo "2) Full mode (GPU support, slower setup)"
echo "3) Development mode (all dependencies)"
echo ""
read -p "Enter choice [1-3]: " mode_choice

case $mode_choice in
    1)
        mode="lite"
        echo "📦 Installing Lite mode dependencies..."
        ;;
    2)
        mode="full"
        echo "🚀 Installing Full mode dependencies..."
        ;;
    3)
        mode="dev"
        echo "🛠️ Installing Development mode dependencies..."
        ;;
    *)
        echo "❌ Invalid choice"
        exit 1
        ;;
esac

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "🐍 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "📦 Upgrading pip..."
pip install --upgrade pip wheel setuptools

# Install base package
echo "📦 Installing AlloFlow..."
pip install -e .

# Install mode-specific dependencies
case $mode in
    "lite")
        echo "📦 Installing Lite mode dependencies..."
        pip install -e ".[lite]"
        ;;
    "full")
        echo "📦 Installing Full mode dependencies..."
        pip install -e ".[full]"
        ;;
    "dev")
        echo "📦 Installing Development dependencies..."
        pip install -e ".[dev]"
        
        # Setup pre-commit hooks
        if command -v pre-commit &> /dev/null; then
            echo "🔧 Setting up pre-commit hooks..."
            pre-commit install
        fi
        ;;
esac

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p models data cache logs

# Check external dependencies
echo ""
echo "🔍 Checking external dependencies..."

# Check for fpocket (required for Lite mode)
if [ "$mode" = "lite" ] || [ "$mode" = "dev" ]; then
    if command -v fpocket &> /dev/null; then
        echo "✅ fpocket found"
    else
        echo "⚠️  fpocket not found - install separately for pocket detection"
        echo "   Ubuntu/Debian: sudo apt-get install fpocket"
        echo "   macOS: brew install fpocket"
        echo "   Or download from: https://github.com/Discngine/fpocket"
    fi
fi

# Check for CUDA (required for Full mode)
if [ "$mode" = "full" ] || [ "$mode" = "dev" ]; then
    if command -v nvidia-smi &> /dev/null; then
        echo "✅ CUDA GPU detected:"
        nvidia-smi --query-gpu=name --format=csv,noheader | head -1
    else
        echo "⚠️  CUDA GPU not detected - Full mode will fall back to CPU"
    fi
fi

# Run basic validation
echo ""
echo "🧪 Running validation tests..."
python -c "
import alloflow
from alloflow.core.protein import Protein
from config.settings import AlloFlowSettings
print('✅ AlloFlow imports successfully')
print('✅ Core modules accessible')
"

# Display setup summary
echo ""
echo "🎉 Setup Complete!"
echo "================="
echo "Mode: $mode"
echo "Virtual environment: $(pwd)/venv"
echo ""
echo "To activate environment:"
echo "  source venv/bin/activate"
echo ""
echo "To test installation:"
echo "  alloflow info"
echo ""
echo "To run a prediction:"
echo "  alloflow predict examples/protein.pdb --mode lite"
echo ""
echo "For more information:"
echo "  alloflow --help"
echo ""

# Deactivate virtual environment
deactivate

echo "Happy predicting! 🧬"