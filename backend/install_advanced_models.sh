#!/bin/bash

# Installation script for advanced AI models
# Run this after installing basic requirements

echo "🚀 Installing Advanced AI Models..."
echo ""

# Activate virtual environment
source venv/bin/activate

echo "📦 Installing basicsr (foundation library)..."
pip install basicsr

echo "📦 Installing facexlib (face detection & parsing)..."
pip install facexlib

echo "📦 Installing GFPGAN (face restoration)..."
pip install gfpgan

echo "📦 Installing Real-ESRGAN (super-resolution)..."
pip install realesrgan

echo "📦 Installing insightface (face analysis)..."
pip install insightface

echo ""
echo "✅ Advanced models installed successfully!"
echo ""
echo "📥 Downloading model weights..."
echo "Models will be downloaded automatically on first use"
echo ""
echo "📁 Create a 'models' directory:"
mkdir -p models
echo "   ✓ models/ directory created"
echo ""
echo "🎉 Setup complete!"
echo ""
echo "To download models manually:"
echo "  GFPGAN: https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
echo "  Real-ESRGAN: https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x4plus.pth"
echo ""
echo "Place models in: backend/models/"
