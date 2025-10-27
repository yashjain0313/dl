"""
AI/ML Image Processing Functions
Contains all computer vision and deep learning operations
"""

import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional

# Note: rembg removed to avoid dependency issues
# Background removal functionality disabled for now

def enhance_image(image: np.ndarray) -> np.ndarray:
    """
    NATURAL ENHANCEMENT - iPhone-style subtle improvements
    - Gentle skin smoothing
    - Natural tone correction
    - Subtle sharpness boost
    - Even skin tone
    """
    if image is None or image.size == 0:
        return image

    # Ensure 3-channel BGR input
    result = image.copy()
    if len(result.shape) == 2:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    elif result.shape[2] == 4:
        result = cv2.cvtColor(result, cv2.COLOR_BGRA2BGR)

    # Step 1: Gentle skin smoothing
    skin_mask = _skin_mask(result)
    if np.any(skin_mask):
        skin_3 = cv2.cvtColor(skin_mask, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
        smooth = cv2.bilateralFilter(result, 5, 40, 40)
        result = (smooth.astype(np.float32) * (0.25 * skin_3) + result.astype(np.float32) * (1 - 0.25 * skin_3)).astype(np.uint8)

    # Step 2: Natural contrast
    lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Step 3: Even skin tone
    if np.any(skin_mask):
        lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB).astype(np.float32)
        skin_mask_norm = skin_mask.astype(float) / 255.0
        a_channel = lab[:, :, 1]
        a_mean = np.mean(a_channel[skin_mask > 0])
        a_channel = a_channel - ((a_channel - a_mean) * 0.15 * skin_mask_norm)
        lab[:, :, 1] = a_channel
        result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # Step 4: Gentle sharpening
    blur = cv2.GaussianBlur(result, (0, 0), 1.0)
    highpass = result.astype(np.float32) - blur.astype(np.float32)
    sharpened = result.astype(np.float32) + 0.35 * highpass
    result = np.clip(sharpened, 0, 255).astype(np.uint8)

    # Step 5: Subtle vibrance
    hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
    s = hsv[:, :, 1]
    skin_protect = (255 - skin_mask).astype(np.float32) / 255.0
    s_norm = s / 255.0
    s = s + (255.0 * 0.08) * (1.0 - s_norm) * skin_protect
    hsv[:, :, 1] = np.clip(s, 0, 255)
    result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Step 6: Tiny warmth
    lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 2] = np.clip(lab[:, :, 2] + 2, 0, 255)
    result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # Step 7: Light denoise
    result = cv2.fastNlMeansDenoisingColored(result, None, 3, 3, 7, 21)

    return result


def remove_background_ai(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    FAST background removal using optimized GrabCut algorithm
    
    Args:
        image: Input image (BGR format)
        
    Returns:
        Tuple of (foreground_image, alpha_mask)
    """
    # Ensure BGR format
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    
    # SPEED OPTIMIZATION: Resize large images for faster processing
    h, w = image.shape[:2]
    max_dimension = 800
    scale_factor = 1.0
    
    if max(h, w) > max_dimension:
        scale_factor = max_dimension / max(h, w)
        new_w = int(w * scale_factor)
        new_h = int(h * scale_factor)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        resized = image
        new_h, new_w = h, w
    
    # Create mask for GrabCut
    mask = np.zeros(resized.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    
    # Define a rectangle around the subject (center 70%)
    rect = (int(new_w*0.15), int(new_h*0.15), int(new_w*0.7), int(new_h*0.7))
    
    # Apply GrabCut algorithm - REDUCED TO 2 ITERATIONS FOR SPEED
    cv2.grabCut(resized, mask, rect, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_RECT)
    
    # Create binary mask (0 = background, 1 = foreground)
    mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
    
    # Resize mask back to original size if needed
    if scale_factor != 1.0:
        mask2 = cv2.resize(mask2, (w, h), interpolation=cv2.INTER_LINEAR)
        mask2 = (mask2 > 0.5).astype('uint8')  # Re-threshold after resize
    
    # Smooth the alpha edges for better quality
    mask2 = cv2.GaussianBlur(mask2, (5, 5), 0)
    
    # Create alpha channel (0-255)
    alpha = (mask2 * 255).astype(np.uint8)

    # Extract foreground by applying alpha mask
    alpha_3 = np.stack([mask2] * 3, axis=2).astype(np.uint8)
    foreground = (image * alpha_3).astype(np.uint8)

    return foreground, alpha


def change_background(foreground: np.ndarray, alpha: np.ndarray, 
                      bg_type: str = "gradient", 
                      color1: str = "#4F46E5", 
                      color2: str = "#7C3AED") -> np.ndarray:
    """
    Replace background with custom background
    Supports: gradient, solid, blur
    """
    height, width = foreground.shape[:2]
    
    if bg_type == "gradient":
        # Parse hex colors to BGR
        c1 = hex_to_bgr(color1)
        c2 = hex_to_bgr(color2)
        new_bg = create_gradient_background(width, height, c1, c2)
    
    elif bg_type == "solid":
        color = hex_to_bgr(color1)
        new_bg = np.full((height, width, 3), color, dtype=np.uint8)
    
    elif bg_type == "blur":
        # Use blurred original as background
        new_bg = cv2.GaussianBlur(foreground, (51, 51), 0)
    
    else:
        # Default to white background
        new_bg = np.full((height, width, 3), (255, 255, 255), dtype=np.uint8)
    
    # Composite foreground onto background using alpha mask
    alpha_normalized = alpha.astype(float) / 255.0
    alpha_3channel = np.stack([alpha_normalized] * 3, axis=2)
    
    result = (foreground * alpha_3channel + new_bg * (1 - alpha_3channel)).astype(np.uint8)
    
    return result


def remove_dark_spots(image: np.ndarray, sensitivity: int = 50) -> np.ndarray:
    """
    PROFESSIONAL SKIN HEALING - Remove ALL skin imperfections:
    - Acne and pimples
    - Dark spots and pigmentation
    - Redness and inflammation
    - Uneven skin tone
    - Blemishes and scars
    
    Creates smooth, even-toned skin like professional retouching
    """
    result = image.copy()
    
    # Detect faces
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=3, minSize=(50, 50)
    )
    
    if len(faces) == 0:
        # No faces - return original
        return image
    
    # Process each face
    for (x, y, w, h) in faces:
        # Add padding around face
        padding = int(w * 0.3)
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(result.shape[1], x + w + padding)
        y2 = min(result.shape[0], y + h + padding)
        
        face_region = result[y1:y2, x1:x2].copy()
        
        # ===== STEP 1: DETECT SKIN AREA =====
        # Convert to YCrCb for skin detection
        ycrcb = cv2.cvtColor(face_region, cv2.COLOR_BGR2YCrCb)
        
        # Skin color range (Cr: 133-173, Cb: 77-127)
        skin_mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
        
        # Clean up skin mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        skin_mask = cv2.GaussianBlur(skin_mask, (11, 11), 0)
        
        # ===== STEP 2: DETECT ALL IMPERFECTIONS =====
        face_gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
        imperfection_mask = np.zeros_like(face_gray)
        
        # A) Detect DARK SPOTS (acne, pigmentation)
        _, dark_spots = cv2.threshold(face_gray, 80, 255, cv2.THRESH_BINARY_INV)
        dark_spots = cv2.bitwise_and(dark_spots, skin_mask)
        
        # B) Detect REDNESS (inflammation, acne)
        # Extract red channel dominance
        b, g, r = cv2.split(face_region)
        # Red spots have high R, low G and B
        red_dominance = cv2.subtract(r, g)
        red_dominance = cv2.subtract(red_dominance, b)
        _, red_spots = cv2.threshold(red_dominance, 15, 255, cv2.THRESH_BINARY)
        red_spots = cv2.bitwise_and(red_spots, skin_mask)
        
        # C) Detect BRIGHT SPOTS (whiteheads, scars)
        _, bright_spots = cv2.threshold(face_gray, 200, 255, cv2.THRESH_BINARY)
        bright_spots = cv2.bitwise_and(bright_spots, skin_mask)
        
        # Combine all imperfections
        imperfection_mask = cv2.bitwise_or(dark_spots, red_spots)
        imperfection_mask = cv2.bitwise_or(imperfection_mask, bright_spots)
        
        # Filter by size - only keep actual spots (not shadows/highlights)
        contours, _ = cv2.findContours(imperfection_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        final_mask = np.zeros_like(imperfection_mask)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            # Keep spots between 3-800 pixels
            if 3 < area < 800:
                cv2.drawContours(final_mask, [contour], -1, 255, -1)
        
        # Dilate slightly to cover full spot area
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        final_mask = cv2.dilate(final_mask, kernel_small, iterations=1)
        
        # ===== STEP 3: PROFESSIONAL SKIN HEALING =====
        if np.any(final_mask):
            # Use advanced inpainting for natural healing
            face_healed = cv2.inpaint(face_region, final_mask, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
            
            # ===== STEP 4: SKIN SMOOTHING =====
            # Apply bilateral filter only on skin areas for smooth texture
            face_smooth = cv2.bilateralFilter(face_healed, 9, 75, 75)
            
            # Blend smooth skin only on skin mask
            skin_mask_3ch = cv2.cvtColor(skin_mask, cv2.COLOR_GRAY2BGR).astype(float) / 255.0
            face_final = (face_smooth * skin_mask_3ch + face_healed * (1 - skin_mask_3ch)).astype(np.uint8)
            
            # ===== STEP 5: EVEN OUT SKIN TONE =====
            # Convert to LAB for color correction
            lab = cv2.cvtColor(face_final, cv2.COLOR_BGR2LAB).astype(np.float32)
            l, a, b_channel = cv2.split(lab)
            
            # Neutralize excessive redness in skin areas
            # Apply only where skin is detected
            skin_mask_normalized = skin_mask.astype(float) / 255.0
            a_corrected = a.copy()
            a_mean = np.mean(a[skin_mask > 0])
            a_corrected = a_corrected - ((a_corrected - a_mean) * 0.3 * skin_mask_normalized)
            
            # Merge back
            lab = cv2.merge([l, a_corrected, b_channel])
            face_final = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
            
            # ===== STEP 6: FINAL BLEND =====
            # Blend 85% healed + 15% original for natural look
            face_final = cv2.addWeighted(face_final, 0.85, face_region, 0.15, 0)
            
            result[y1:y2, x1:x2] = face_final
    
    return result


def apply_artistic_filter(image: np.ndarray, filter_type: str = "cartoon") -> np.ndarray:
    """
    Apply artistic filters with improved quality.
    Supported: cartoon, pencil_sketch, oil_painting
    """
    if filter_type == "cartoon":
        # Sharper edges and smoother color quantization for a stylized look
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 3)
        edges = cv2.adaptiveThreshold(
            gray, 255, 
            cv2.ADAPTIVE_THRESH_MEAN_C, 
            cv2.THRESH_BINARY, 9, 5
        )
        
        # Use a smaller sigma for bilateral filter to preserve some texture
        color = cv2.bilateralFilter(image, d=9, sigmaColor=150, sigmaSpace=150)
        
        # Combine edges and color
        cartoon = cv2.bitwise_and(color, color, mask=edges)
        return cartoon
    
    elif filter_type == "pencil_sketch":
        # Classic pencil sketch effect
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        inv = cv2.bitwise_not(gray)
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        sketch = cv2.divide(gray, cv2.bitwise_not(blur), scale=256.0)
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
    
    elif filter_type == "oil_painting":
        # Use a slightly larger size for a more pronounced effect
        return cv2.xphoto.oilPainting(image, 10, 1)
    
    return image


def upscale_image(image: np.ndarray, scale: int = 2) -> np.ndarray:
    """
    AI super-resolution upscaling
    Uses OpenCV's DNN super-resolution
    """
    # For now, use bicubic interpolation
    # Can be replaced with ESRGAN or Real-ESRGAN models
    height, width = image.shape[:2]
    new_height, new_width = height * scale, width * scale
    upscaled = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    return upscaled


# Helper Functions

def hex_to_bgr(hex_color: str) -> tuple:
    """Convert hex color to BGR tuple"""
    hex_color = hex_color.lstrip('#')
    r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return (b, g, r)  # BGR format for OpenCV


def create_gradient_background(width: int, height: int, 
                               color1: tuple, color2: tuple) -> np.ndarray:
    """Create a gradient background"""
    background = np.zeros((height, width, 3), dtype=np.uint8)
    
    for i in range(height):
        ratio = i / height
        color = [
            int(color1[j] * (1 - ratio) + color2[j] * ratio)
            for j in range(3)
        ]
        background[i, :] = color
    
    return background


def detect_faces(image: np.ndarray):
    """
    Detect faces using Haar Cascade
    Can be used for face-specific enhancements
    """
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    return faces


def denoise_image(image: np.ndarray, strength: int = 10) -> np.ndarray:
    """
    Advanced denoising using Non-local Means Denoising
    """
    return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)


def adjust_brightness_contrast(image: np.ndarray, 
                               brightness: int = 0, 
                               contrast: int = 0) -> np.ndarray:
    """
    Adjust brightness and contrast
    brightness: -100 to 100
    contrast: -100 to 100
    """
    beta = brightness
    alpha = 1.0 + (contrast / 100.0)
    
    adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return adjusted


# ===== Helper utilities for natural enhancement =====

def _gray_world_white_balance(img: np.ndarray) -> np.ndarray:
    """Simple gray-world white balance to neutralize color cast."""
    img_f = img.astype(np.float32)
    mean_b, mean_g, mean_r = [np.mean(img_f[:, :, c]) for c in range(3)]
    mean_gray = (mean_b + mean_g + mean_r) / 3.0 + 1e-6
    gain_b = mean_gray / (mean_b + 1e-6)
    gain_g = mean_gray / (mean_g + 1e-6)
    gain_r = mean_gray / (mean_r + 1e-6)
    gains = np.array([gain_b, gain_g, gain_r], dtype=np.float32)
    balanced = np.clip(img_f * gains, 0, 255).astype(np.uint8)
    return balanced


def _advanced_white_balance(img: np.ndarray) -> np.ndarray:
    """Advanced gray-world white balance with gain limiting"""
    img_f = img.astype(np.float32)
    mean_b, mean_g, mean_r = [np.mean(img_f[:, :, c]) for c in range(3)]
    mean_gray = (mean_b + mean_g + mean_r) / 3.0 + 1e-6
    gain_b = mean_gray / (mean_b + 1e-6)
    gain_g = mean_gray / (mean_g + 1e-6)
    gain_r = mean_gray / (mean_r + 1e-6)
    # Limit gains to prevent over-correction
    gain_b = np.clip(gain_b, 0.8, 1.2)
    gain_g = np.clip(gain_g, 0.8, 1.2)
    gain_r = np.clip(gain_r, 0.8, 1.2)
    gains = np.array([gain_b, gain_g, gain_r], dtype=np.float32)
    balanced = np.clip(img_f * gains, 0, 255).astype(np.uint8)
    return balanced


def _shadow_highlight_recovery(img: np.ndarray) -> np.ndarray:
    """Recover details in shadows and highlights using tone mapping"""
    img_float = img.astype(np.float32) / 255.0
    lab = cv2.cvtColor((img_float * 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    l = lab[:, :, 0] / 255.0
    
    # Shadow boost
    shadow_mask = np.clip(1.0 - l, 0, 1) ** 2
    shadow_boost = shadow_mask * 0.15
    
    # Highlight recovery
    highlight_mask = np.clip(l - 0.7, 0, 1) ** 2
    highlight_reduce = highlight_mask * 0.10
    
    l = np.clip((l + shadow_boost - highlight_reduce) * 255, 0, 255)
    lab[:, :, 0] = l
    result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return result


def _apply_film_curve(img: np.ndarray) -> np.ndarray:
    """Apply film-like color response curve"""
    # Create custom LUT for each channel
    lut_b = _channel_curve_lut(lift=0, gamma=0.95, gain=1.02)
    lut_g = _channel_curve_lut(lift=0, gamma=1.0, gain=1.0)
    lut_r = _channel_curve_lut(lift=2, gamma=1.05, gain=1.03)
    
    b, g, r = cv2.split(img)
    b = cv2.LUT(b, lut_b)
    g = cv2.LUT(g, lut_g)
    r = cv2.LUT(r, lut_r)
    return cv2.merge([b, g, r])


def _channel_curve_lut(lift: float = 0, gamma: float = 1.0, gain: float = 1.0) -> np.ndarray:
    """Create per-channel color curve LUT"""
    x = np.arange(256, dtype=np.float32) / 255.0
    # Apply lift, gamma, gain
    y = ((x + lift / 255.0) ** gamma) * gain
    y = np.clip(y * 255.0, 0, 255).astype(np.uint8)
    return y


def _edge_mask(img: np.ndarray, threshold: int = 20) -> np.ndarray:
    """Edge mask from Sobel magnitude, blurred for soft blending. Returns 0..255."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = cv2.GaussianBlur(mag, (0, 0), 1.0)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    mask = (mag > float(threshold)).astype(np.uint8) * 255
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    return mask


def _s_curve_lut(strength: int = 10) -> np.ndarray:
    """
    Build a soft S-curve LUT. strength: 0-30 recommended.
    Higher values increase mid-tone contrast gently.
    """
    strength = max(0, min(30, int(strength)))
    x = np.arange(256, dtype=np.float32) / 255.0
    # Parametric S-curve around mid-point
    a = 1.0 + (strength / 50.0)  # 1.0 .. ~1.6
    y = 1.0 / (1.0 + np.exp(-a * (x - 0.5)))
    y = (y - y.min()) / (y.max() - y.min() + 1e-6)
    lut = np.clip((y * 255.0), 0, 255).astype(np.uint8)
    # Apply same LUT to all channels
    return lut


def _skin_mask(img: np.ndarray) -> np.ndarray:
    """Detect skin regions in YCrCb; returns 0..255 mask."""
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.GaussianBlur(mask, (9, 9), 0)
    return mask
