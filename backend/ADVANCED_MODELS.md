# 🚀 Advanced AI Models Integration

This document describes the advanced AI models integrated from state-of-the-art GitHub repositories.

## 📦 Integrated Models

### 1. **GFPGAN** - Face Restoration

- **Repository**: https://github.com/TencentARC/GFPGAN
- **Purpose**: Professional face enhancement and restoration
- **Features**:
  - Removes blur and noise from faces
  - Restores fine facial details
  - Enhances skin texture naturally
  - Works on old/degraded photos
- **API Endpoint**: `POST /api/gfpgan-enhance`
- **Parameters**:
  - `weight`: 0.5-1.0 (enhancement strength)

### 2. **Real-ESRGAN** - Super-Resolution

- **Repository**: https://github.com/xinntao/Real-ESRGAN
- **Purpose**: AI-powered image upscaling
- **Features**:
  - 2x or 4x resolution increase
  - Preserves fine details
  - Superior to traditional interpolation
  - Works on faces, landscapes, anime
- **API Endpoint**: `POST /api/realesrgan-upscale`
- **Parameters**:
  - `scale`: 2 or 4

### 3. **rembg (U2-Net)** - Background Removal

- **Repository**: https://github.com/danielgatis/rembg
- **Purpose**: Advanced AI background removal
- **Features**:
  - Better accuracy than GrabCut
  - Clean edge detection
  - Portrait-optimized
  - Fast processing
- **API Endpoint**: `POST /api/advanced-remove-bg`

### 4. **Color Transfer & LUTs**

- **Inspired by**: Professional color grading workflows
- **Purpose**: Cinematic color grading
- **Features**:
  - Cinematic (Teal & Orange)
  - Warm (Golden hour)
  - Cool (Blue tone)
  - Vintage (Film look)
  - Dramatic (High contrast)
- **API Endpoint**: `POST /api/color-grade`
- **Parameters**:
  - `lut_type`: cinematic, warm, cool, vintage, dramatic

## 🛠️ Installation

### Quick Install

```bash
cd backend
chmod +x install_advanced_models.sh
./install_advanced_models.sh
```

### Manual Install

```bash
cd backend
source venv/bin/activate

# Install advanced libraries
pip install basicsr facexlib gfpgan realesrgan insightface
```

### Download Model Weights

Models will auto-download on first use, or download manually:

```bash
# Create models directory
mkdir -p backend/models

# GFPGAN model
wget https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth \
  -O backend/models/GFPGANv1.4.pth

# Real-ESRGAN model
wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x4plus.pth \
  -O backend/models/RealESRGAN_x4plus.pth
```

## 🎯 Usage Examples

### GFPGAN Face Enhancement

```bash
curl -X POST "http://localhost:8000/api/gfpgan-enhance" \
  -F "file=@photo.jpg" \
  -F "weight=0.7" \
  --output enhanced.png
```

### Real-ESRGAN Upscaling

```bash
curl -X POST "http://localhost:8000/api/realesrgan-upscale" \
  -F "file=@photo.jpg" \
  -F "scale=4" \
  --output upscaled.png
```

### Advanced Background Removal

```bash
curl -X POST "http://localhost:8000/api/advanced-remove-bg" \
  -F "file=@photo.jpg" \
  --output no_bg.png
```

### Color Grading

```bash
curl -X POST "http://localhost:8000/api/color-grade" \
  -F "file=@photo.jpg" \
  -F "lut_type=cinematic" \
  --output graded.png
```

## 🔍 Comparison: Basic vs Advanced

| Feature            | Basic (OpenCV/TF) | Advanced (SOTA Models)     |
| ------------------ | ----------------- | -------------------------- |
| Face Enhancement   | Good              | **Excellent (GFPGAN)**     |
| Upscaling          | Bicubic/EDSR      | **Real-ESRGAN (Superior)** |
| Background Removal | GrabCut           | **U2-Net (More Accurate)** |
| Color Grading      | Basic adjustments | **Professional LUTs**      |

## 💡 Performance Tips

1. **GPU Acceleration**: Models run faster with CUDA

   ```bash
   # Check if CUDA is available
   python -c "import torch; print(torch.cuda.is_available())"
   ```

2. **Model Caching**: Models are loaded once and cached
3. **Batch Processing**: Process multiple images sequentially
4. **Image Size**: Larger images take longer
   - GFPGAN: Optimal for faces 256x256 to 1024x1024
   - Real-ESRGAN: Works well up to 2048x2048

## 🎨 Frontend Integration

Add these features to your Next.js frontend:

```typescript
// GFPGAN Enhancement
const enhanceWithGFPGAN = async (file: File, weight: number = 0.7) => {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("weight", weight.toString());

  const response = await fetch("http://localhost:8000/api/gfpgan-enhance", {
    method: "POST",
    body: formData,
  });

  return await response.blob();
};

// Real-ESRGAN Upscaling
const upscaleWithRealESRGAN = async (file: File, scale: number = 2) => {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("scale", scale.toString());

  const response = await fetch("http://localhost:8000/api/realesrgan-upscale", {
    method: "POST",
    body: formData,
  });

  return await response.blob();
};
```

## 🐛 Troubleshooting

### Models not loading

```bash
# Check if packages are installed
pip list | grep -E "gfpgan|realesrgan|basicsr"

# Reinstall if needed
pip install --upgrade gfpgan realesrgan
```

### Out of memory errors

```bash
# Reduce image size before processing
# Or use CPU instead of GPU
```

### Missing model files

```bash
# Models auto-download, but if it fails:
# Download manually and place in backend/models/
```

## 📚 Additional Resources

- [GFPGAN Paper](https://arxiv.org/abs/2101.04061)
- [Real-ESRGAN Paper](https://arxiv.org/abs/2107.10833)
- [U2-Net Paper](https://arxiv.org/abs/2005.09007)

## 🎉 What's Next?

Consider adding:

- **InstantID**: Face identity preservation
- **ControlNet**: Guided image generation
- **Segment Anything (SAM)**: Advanced segmentation
- **CLIP**: Image understanding and search
