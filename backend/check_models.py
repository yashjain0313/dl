#!/usr/bin/env python3
"""
Test script to check which advanced models are available
"""

import sys

print("🔍 Checking Advanced AI Models...\n")

# Check basic dependencies
print("📦 Basic Dependencies:")
try:
    import cv2
    print(f"  ✅ OpenCV: {cv2.__version__}")
except ImportError:
    print("  ❌ OpenCV not found")

try:
    import torch
    print(f"  ✅ PyTorch: {torch.__version__}")
    print(f"     CUDA Available: {torch.cuda.is_available()}")
except ImportError:
    print("  ❌ PyTorch not found")

try:
    import numpy as np
    print(f"  ✅ NumPy: {np.__version__}")
except ImportError:
    print("  ❌ NumPy not found")

print("\n📦 Advanced Models:")

# Check GFPGAN
try:
    from gfpgan import GFPGANer
    print("  ✅ GFPGAN installed")
except ImportError:
    print("  ❌ GFPGAN not found - Run: pip install gfpgan")

# Check Real-ESRGAN
try:
    from realesrgan import RealESRGANer
    print("  ✅ Real-ESRGAN installed")
except ImportError:
    print("  ❌ Real-ESRGAN not found - Run: pip install realesrgan")

# Check BasicSR
try:
    import basicsr
    print("  ✅ BasicSR installed")
except ImportError:
    print("  ❌ BasicSR not found - Run: pip install basicsr")

# Check FaceXLib
try:
    import facexlib
    print("  ✅ FaceXLib installed")
except ImportError:
    print("  ❌ FaceXLib not found - Run: pip install facexlib")

# Check rembg
try:
    from rembg import remove
    print("  ✅ rembg installed")
except ImportError:
    print("  ❌ rembg not found - Run: pip install rembg")

# Check InsightFace
try:
    import insightface
    print("  ✅ InsightFace installed")
except ImportError:
    print("  ❌ InsightFace not found - Run: pip install insightface")

print("\n🎯 Summary:")
print("Run './install_advanced_models.sh' to install missing packages")
print("\n💡 Model weights will download automatically on first use")
print("   Or download manually - see ADVANCED_MODELS.md")
