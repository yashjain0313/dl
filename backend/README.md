# AI Image Enhancer Backend

ML-powered image processing API built with FastAPI, OpenCV, and deep learning models.

## 🚀 Quick Start

### 1. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # macOS/Linux
# OR
venv\Scripts\activate  # Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** First installation may take 5-10 minutes (downloading ML models and libraries)

### 3. Run the Server

```bash
python main.py
# OR
uvicorn main:app --reload --port 8000
```

Server will start at: `http://localhost:8000`

## 📚 API Documentation

- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

## 🧠 AI/ML Features

### 1. **Image Enhancement** (`/api/enhance`)
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Intelligent sharpening
- Advanced denoising
- Brightness & contrast auto-adjustment

### 2. **Background Removal** (`/api/remove-bg`)
- U2-Net deep learning model
- Accurate edge detection
- Transparent PNG output

### 3. **Background Change** (`/api/change-bg`)
- Gradient backgrounds
- Solid color backgrounds
- Blurred original background
- Custom color picker support

### 4. **Dark Spots Removal** (`/api/remove-spots`)
- AI inpainting algorithm
- Automatic blemish detection
- Adjustable sensitivity

### 5. **Artistic Filters** (`/api/artistic`)
- Cartoon effect
- Pencil sketch
- Oil painting style

### 6. **Super-resolution** (`/api/upscale`)
- AI upscaling (2x, 3x, 4x)
- Quality preservation

## 📁 Project Structure

```
backend/
├── main.py                    # FastAPI app & endpoints
├── requirements.txt           # Python dependencies
├── utils/
│   ├── __init__.py
│   └── image_processing.py   # ML/AI functions
└── README.md                 # This file
```

## 🛠️ Tech Stack

- **FastAPI** - Modern Python web framework
- **OpenCV** - Computer vision (4.10+)
- **rembg** - U2-Net background removal
- **NumPy** - Numerical operations
- **Pillow** - Image manipulation
- **PyTorch** - Deep learning backend
- **scikit-image** - Image processing

## 🧪 Testing

### Test with cURL:

```bash
# Enhance image
curl -X POST "http://localhost:8000/api/enhance" \
  -F "file=@image.jpg" \
  --output enhanced.png

# Remove background
curl -X POST "http://localhost:8000/api/remove-bg" \
  -F "file=@image.jpg" \
  --output no-bg.png
```

### Test with Python:

```python
import requests

with open('image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/api/enhance',
        files={'file': f}
    )
    
with open('enhanced.png', 'wb') as f:
    f.write(response.content)
```

## 🔧 Configuration

CORS is configured for Next.js frontend:
- `http://localhost:3000`
- `http://127.0.0.1:3000`

Modify in `main.py` if needed.

## 🚨 Troubleshooting

### Import errors after installation
```bash
# Make sure virtual environment is activated
source venv/bin/activate
pip list  # Check installed packages
```

### Port already in use
```bash
# Kill process on port 8000
lsof -ti:8000 | xargs kill -9

# Or use different port
uvicorn main:app --port 8001
```

### U2-Net model download (first run)
- Model (~176MB) downloads automatically on first use
- Stored in `~/.u2net/`
- Only happens once

## 📝 License

MIT
