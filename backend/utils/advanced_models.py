"""
Advanced AI Models Integration
Real-ESRGAN, GFPGAN, and other state-of-the-art models
"""

import cv2
import numpy as np
from typing import Optional, Tuple
import os
import torch

# Global model instances
_gfpgan_enhancer = None
_realesrgan_upsampler = None


class GFPGANFaceEnhancer:
    """
    GFPGAN - Face Restoration and Enhancement
    Removes blur, noise, and enhances face quality
    """
    
    def __init__(self):
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
    def load_model(self):
        """Load GFPGAN model"""
        if self.model is None:
            try:
                from gfpgan import GFPGANer
                
                model_path = 'models/GFPGANv1.4.pth'
                
                self.model = GFPGANer(
                    model_path=model_path,
                    upscale=1,  # Don't upscale, just enhance
                    arch='clean',
                    channel_multiplier=2,
                    bg_upsampler=None,
                    device=self.device
                )
                print("✅ GFPGAN model loaded successfully")
            except Exception as e:
                print(f"⚠️ GFPGAN not available: {e}")
                self.model = None
        
        return self.model
    
    def enhance_face(self, image: np.ndarray, weight: float = 0.7) -> np.ndarray:
        """
        Enhance face quality using GFPGAN
        
        Args:
            image: Input image (BGR format)
            weight: Enhancement strength (0.5-1.0, higher = stronger)
        
        Returns:
            Enhanced image
        """
        if self.load_model() is None:
            # Fallback to simple enhancement
            return image
        
        try:
            # GFPGAN expects BGR format
            _, _, output = self.model.enhance(
                image, 
                has_aligned=False, 
                only_center_face=False, 
                paste_back=True,
                weight=weight
            )
            
            return output if output is not None else image
        except Exception as e:
            print(f"GFPGAN enhancement failed: {e}")
            return image


class RealESRGANUpscaler:
    """
    Real-ESRGAN - AI Super-Resolution
    4x upscaling with excellent quality
    """
    
    def __init__(self):
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
    def load_model(self, scale: int = 4):
        """Load Real-ESRGAN model"""
        if self.model is None:
            try:
                from basicsr.archs.rrdbnet_arch import RRDBNet
                from realesrgan import RealESRGANer
                
                model_path = 'models/RealESRGAN_x4plus.pth'
                
                model = RRDBNet(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_feat=64,
                    num_block=23,
                    num_grow_ch=32,
                    scale=4
                )
                
                self.model = RealESRGANer(
                    scale=4,
                    model_path=model_path,
                    model=model,
                    tile=400,
                    tile_pad=10,
                    pre_pad=0,
                    half=False,
                    device=self.device
                )
                print("✅ Real-ESRGAN model loaded successfully")
            except Exception as e:
                print(f"⚠️ Real-ESRGAN not available: {e}")
                self.model = None
        
        return self.model
    
    def upscale(self, image: np.ndarray, scale: int = 2) -> np.ndarray:
        """
        AI-powered super-resolution upscaling
        
        Args:
            image: Input image (BGR format)
            scale: Upscale factor (2 or 4)
        
        Returns:
            Upscaled image
        """
        if self.load_model() is None:
            # Fallback to bicubic
            h, w = image.shape[:2]
            return cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        
        try:
            output, _ = self.model.enhance(image, outscale=scale)
            return output
        except Exception as e:
            print(f"Real-ESRGAN upscaling failed: {e}")
            # Fallback
            h, w = image.shape[:2]
            return cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)


class AdvancedBackgroundRemover:
    """
    Enhanced background removal using rembg with U2-Net
    Better than GrabCut for portraits
    """
    
    def __init__(self):
        self.session = None
        
    def load_model(self):
        """Load rembg model"""
        if self.session is None:
            try:
                from rembg import new_session
                self.session = new_session("u2net")
                print("✅ U2-Net background removal loaded")
            except Exception as e:
                print(f"⚠️ rembg not available: {e}")
        
        return self.session
    
    def remove_background(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove background using AI
        
        Args:
            image: Input image (BGR format)
        
        Returns:
            Tuple of (foreground_image, alpha_mask)
        """
        try:
            from rembg import remove
            from PIL import Image
            
            self.load_model()
            
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            
            # Remove background
            output = remove(pil_image, session=self.session)
            
            # Convert back to numpy
            output_np = np.array(output)
            
            # Extract alpha and foreground
            if output_np.shape[2] == 4:
                alpha = output_np[:, :, 3]
                foreground_rgb = output_np[:, :, :3]
                foreground_bgr = cv2.cvtColor(foreground_rgb, cv2.COLOR_RGB2BGR)
                return foreground_bgr, alpha
            else:
                return image, np.ones(image.shape[:2], dtype=np.uint8) * 255
                
        except Exception as e:
            print(f"Advanced background removal failed: {e}")
            # Fallback to original
            return image, np.ones(image.shape[:2], dtype=np.uint8) * 255


class ColorTransfer:
    """
    Advanced color grading and transfer
    Apply professional color palettes
    """
    
    @staticmethod
    def apply_lut_3d(image: np.ndarray, lut_type: str = "cinematic") -> np.ndarray:
        """
        Apply 3D LUT for color grading
        
        Types: cinematic, warm, cool, vintage, dramatic
        """
        # Create color grading LUTs
        if lut_type == "cinematic":
            # Teal and Orange
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab[:, :, 1] = np.clip(lab[:, :, 1] + 5, 0, 255)  # Orange in highlights
            lab[:, :, 2] = np.clip(lab[:, :, 2] - 5, 0, 255)  # Teal in shadows
            return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        
        elif lut_type == "warm":
            # Golden hour
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab[:, :, 2] = np.clip(lab[:, :, 2] + 10, 0, 255)  # More yellow
            return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        
        elif lut_type == "cool":
            # Blue tone
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab[:, :, 2] = np.clip(lab[:, :, 2] - 10, 0, 255)  # More blue
            return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        
        elif lut_type == "vintage":
            # Faded film look
            result = image.copy().astype(np.float32)
            result = result * 0.9 + 20  # Lift blacks, reduce contrast
            return np.clip(result, 0, 255).astype(np.uint8)
        
        elif lut_type == "dramatic":
            # High contrast
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
            l = clahe.apply(l)
            return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        
        return image


# Global getter functions
def get_gfpgan_enhancer() -> GFPGANFaceEnhancer:
    """Get singleton GFPGAN instance"""
    global _gfpgan_enhancer
    if _gfpgan_enhancer is None:
        _gfpgan_enhancer = GFPGANFaceEnhancer()
    return _gfpgan_enhancer


def get_realesrgan_upsampler() -> RealESRGANUpscaler:
    """Get singleton Real-ESRGAN instance"""
    global _realesrgan_upsampler
    if _realesrgan_upsampler is None:
        _realesrgan_upsampler = RealESRGANUpscaler()
    return _realesrgan_upsampler


def get_advanced_bg_remover() -> AdvancedBackgroundRemover:
    """Get singleton advanced background remover"""
    return AdvancedBackgroundRemover()
