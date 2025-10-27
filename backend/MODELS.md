# 🧠 TensorFlow AI Models

This document explains all the deep learning models used in the image enhancer.

## 📊 **Models Overview**

| Model            | Purpose            | Framework  | Type              |
| ---------------- | ------------------ | ---------- | ----------------- |
| **DnCNN**        | Image Denoising    | TensorFlow | CNN               |
| **EDSR**         | Super-resolution   | TensorFlow | Residual Network  |
| **VGG19**        | Style Transfer     | TensorFlow | Pre-trained CNN   |
| **Custom CNN**   | Image Enhancement  | TensorFlow | U-Net style       |
| **U2-Net**       | Background Removal | PyTorch    | Dual-branch U-Net |
| **Haar Cascade** | Face Detection     | OpenCV     | Traditional CV    |

---

## 🎯 **1. Image Enhancement (TensorFlow CNN)**

### **Architecture:**

```
Encoder-Decoder CNN with skip connections
- Input: RGB image (any size)
- Encoder: 2 conv blocks (32, 64 filters)
- Middle: 128 filters
- Decoder: 2 upsampling blocks
- Output: Enhanced RGB image
```

### **What it does:**

- ✅ Auto-adjusts exposure
- ✅ Enhances contrast
- ✅ Improves color balance
- ✅ Increases sharpness

### **Usage:**

```python
enhancer = get_ai_enhancer()
enhanced = enhancer.enhance(image)
```

---

## 🧹 **2. DnCNN (Deep Denoising CNN)**

### **Architecture:**

```
Residual Learning Network
- 7 convolutional layers (64 filters each)
- Learns noise patterns instead of clean images
- Predicts noise, then subtracts from input
```

### **What it does:**

- ✅ Removes image noise
- ✅ Preserves fine details
- ✅ Works on various noise types

### **Science:**

- Uses **residual learning** - learns what to remove instead of what to keep
- More effective than traditional denoising

### **Usage:**

```python
denoiser = get_denoiser()
clean = denoiser.denoise(noisy_image)
```

---

## 🔍 **3. EDSR (Enhanced Deep Super-Resolution)**

### **Architecture:**

```
Deep Residual Network
- 8 residual blocks (64 filters)
- Sub-pixel convolution for upscaling
- No batch normalization (better quality)
```

### **What it does:**

- ✅ Upscales 2x or 4x
- ✅ Preserves edges and textures
- ✅ Better than bicubic interpolation

### **Science:**

- Uses **depth-to-space** operation
- Learns how to reconstruct high-frequency details
- Trained on large image datasets

### **Usage:**

```python
sr_model = get_super_resolution()
upscaled = sr_model.upscale(image, scale=2)
```

---

## 🎨 **4. VGG19 Neural Style Transfer**

### **Architecture:**

```
Pre-trained VGG19 from ImageNet
- Uses layers: block1-5_conv1 for style
- Uses block5_conv2 for content
- Gram matrices for style representation
```

### **What it does:**

- ✅ Transfers artistic style
- ✅ Preserves content structure
- ✅ Creates artistic effects

### **Science:**

- **Style** = correlations between feature maps (Gram matrix)
- **Content** = high-level features
- Optimization minimizes style + content loss

### **Usage:**

```python
style_transfer = get_style_transfer()
stylized = style_transfer.apply_style(image, "abstract")
```

---

## 👤 **5. Face Enhancement**

### **Architecture:**

```
Hybrid approach:
- Haar Cascade for face detection (OpenCV)
- Bilateral filter for skin smoothing
- HSV color space manipulation
```

### **What it does:**

- ✅ Detects faces automatically
- ✅ Smooths skin texture
- ✅ Brightens complexion
- ✅ Preserves facial features (eyes, nose, mouth)

### **Usage:**

```python
face_enhancer = get_face_enhancer()
enhanced = face_enhancer.enhance_face(image)
```

---

## 🎭 **6. U2-Net (Background Removal)** [PyTorch]

### **Architecture:**

```
Nested U-structure
- Two-level nested U-networks (RSU blocks)
- Multi-scale feature extraction
- 176MB pre-trained model
```

### **What it does:**

- ✅ Segments foreground/background
- ✅ Clean edge detection
- ✅ Works on complex backgrounds

### **Science:**

- **U-Net** = Encoder-Decoder with skip connections
- **U2** = Nested U-structures (more powerful)
- Trained on 15,000+ images with masks

### **Usage:**

```python
from utils.image_processing import remove_background_ai
img_no_bg, alpha = remove_background_ai(image)
```

---

## ⚙️ **Model Loading & Performance**

### **Lazy Loading:**

All models use **singleton pattern** - loaded once, cached for reuse:

```python
# First call - loads model (slow)
enhancer = get_ai_enhancer()

# Subsequent calls - reuses cached model (fast)
enhancer = get_ai_enhancer()  # Instant!
```

### **Performance Tips:**

1. **First request is slow** (model loading)

   - DnCNN: ~2-3 seconds
   - EDSR: ~3-4 seconds
   - VGG19: ~5-6 seconds (pre-trained weights)

2. **Subsequent requests are fast**

   - Models stay in memory
   - Only inference time matters

3. **Memory usage:**
   - Each model: 50-200MB RAM
   - All models loaded: ~1GB RAM

---

## 🚀 **Adding Your Own Models**

### **Example: Add GFPGAN for face restoration**

1. **Install:**

```bash
pip install gfpgan
```

2. **Create class:**

```python
class GFPGANEnhancer:
    def __init__(self):
        from gfpgan import GFPGANer
        self.model = GFPGANer(model_path='weights/gfpgan.pth')

    def enhance(self, image):
        _, _, restored = self.model.enhance(image)
        return restored
```

3. **Add endpoint:**

```python
@app.post("/api/gfpgan")
async def api_gfpgan(file: UploadFile):
    img = await read_image_file(file)
    enhancer = GFPGANEnhancer()
    result = enhancer.enhance(img)
    return StreamingResponse(numpy_to_bytes(result))
```

---

## 📚 **References**

- **DnCNN:** [Beyond a Gaussian Denoiser](https://arxiv.org/abs/1608.03981)
- **EDSR:** [Enhanced Deep Residual Networks](https://arxiv.org/abs/1707.02921)
- **VGG19:** [Very Deep Convolutional Networks](https://arxiv.org/abs/1409.1556)
- **U2-Net:** [U²-Net: Going Deeper with Nested U-Structure](https://arxiv.org/abs/2005.09007)
- **Neural Style Transfer:** [A Neural Algorithm of Artistic Style](https://arxiv.org/abs/1508.06576)

---

## 🎓 **Learn More**

- **TensorFlow Tutorials:** https://www.tensorflow.org/tutorials
- **Keras Applications:** https://keras.io/api/applications/
- **OpenCV-Python:** https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html
- **PyTorch Hub:** https://pytorch.org/hub/

---

**Built with ❤️ using TensorFlow, PyTorch, and OpenCV**
