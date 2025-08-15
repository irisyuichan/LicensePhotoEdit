#!/usr/bin/env python3
"""
Photo Processing Script for License/ID Photos
Handles background removal, lighting adjustment, beautification, and resizing
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Optional, Tuple
import json
import time

# Image processing libraries
try:
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps
    import numpy as np
    import cv2
except ImportError as e:
    print(f"Error: Required library not installed: {e}")
    print("\nPlease install required libraries:")
    print("pip install pillow opencv-python numpy")
    sys.exit(1)

# Optional: Advanced background removal
try:
    from rembg import remove, new_session
    REMBG_AVAILABLE = True
except ImportError:
    REMBG_AVAILABLE = False
    print("Warning: rembg not installed. Background removal will use basic methods.")
    print("For better results, install: pip install rembg")

# Face detection for head size adjustment
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    # Fall back to OpenCV's face detection
    pass

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PhotoProcessor:
    """Main photo processing class with all transformation capabilities"""
    
    def __init__(self, model_name: str = 'u2net'):
        """
        Initialize the photo processor
        
        Args:
            model_name: Model to use for background removal (if rembg available)
        """
        self.model_name = model_name
        self.session = None
        if REMBG_AVAILABLE:
            try:
                self.session = new_session(model_name)
                logger.info(f"Initialized rembg with model: {model_name}")
            except Exception as e:
                logger.warning(f"Failed to initialize rembg session: {e}")
                self.session = None
        
        # Initialize face detection
        self.face_cascade = None
        self.mp_face_detection = None
        if MEDIAPIPE_AVAILABLE:
            try:
                self.mp_face_detection = mp.solutions.face_detection.FaceDetection(
                    model_selection=1, min_detection_confidence=0.5
                )
                logger.info("Initialized MediaPipe face detection")
            except Exception as e:
                logger.warning(f"Failed to initialize MediaPipe: {e}")
                self.mp_face_detection = None
        
        if not self.mp_face_detection:
            # Fallback to OpenCV Haar Cascades
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            logger.info("Using OpenCV Haar Cascade for face detection")
    
    def load_image(self, input_path: str) -> Image.Image:
        """Load and validate input image"""
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")
        
        try:
            img = Image.open(input_path)
            # Convert to RGB if necessary
            if img.mode in ('RGBA', 'LA', 'P'):
                rgb_img = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'RGBA':
                    rgb_img.paste(img, mask=img.split()[3])
                else:
                    rgb_img.paste(img)
                img = rgb_img
            elif img.mode != 'RGB':
                img = img.convert('RGB')
            
            logger.info(f"Loaded image: {img.size} pixels, {img.mode} mode")
            return img
        except Exception as e:
            raise ValueError(f"Failed to load image: {e}")
    
    def remove_background(self, img: Image.Image) -> Image.Image:
        """Remove background from image"""
        logger.info("Removing background...")
        
        if REMBG_AVAILABLE and self.session:
            try:
                # Use rembg for high-quality background removal
                img_no_bg = remove(img, session=self.session)
                logger.info("Background removed using AI model")
                return img_no_bg
            except Exception as e:
                logger.warning(f"rembg failed, falling back to basic method: {e}")
        
        # Fallback: Basic background removal using OpenCV
        return self._basic_background_removal(img)
    
    def _basic_background_removal(self, img: Image.Image) -> Image.Image:
        """Basic background removal using color threshold"""
        # Convert to numpy array
        img_array = np.array(img)
        
        # Convert to HSV for better color segmentation
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        
        # Create mask (assuming light background)
        # This is a simple approach - adjust thresholds as needed
        lower_bound = np.array([0, 0, 200])
        upper_bound = np.array([180, 30, 255])
        mask = cv2.inRange(hsv, lower_bound, upper_bound)
        
        # Invert mask to get foreground
        mask = cv2.bitwise_not(mask)
        
        # Apply morphological operations to clean up
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Create RGBA image
        rgba = cv2.cvtColor(img_array, cv2.COLOR_RGB2RGBA)
        rgba[:, :, 3] = mask
        
        # Convert back to PIL
        img_no_bg = Image.fromarray(rgba, 'RGBA')
        logger.info("Background removed using basic method")
        return img_no_bg
    
    def auto_crop_transparent(self, img: Image.Image, padding: int = 10) -> Image.Image:
        """Auto-crop image to remove transparent/white borders"""
        logger.info("Auto-cropping to remove extra white space...")
        
        if img.mode != 'RGBA':
            # Convert to RGBA if not already
            img = img.convert('RGBA')
        
        # Get the alpha channel as a numpy array
        alpha = np.array(img.split()[3])
        
        # Find non-transparent pixels
        rows = np.any(alpha > 0, axis=1)
        cols = np.any(alpha > 0, axis=0)
        
        # Find the bounding box
        if rows.any() and cols.any():
            ymin, ymax = np.where(rows)[0][[0, -1]]
            xmin, xmax = np.where(cols)[0][[0, -1]]
            
            # Add padding
            ymin = max(0, ymin - padding)
            ymax = min(img.height - 1, ymax + padding)
            xmin = max(0, xmin - padding)
            xmax = min(img.width - 1, xmax + padding)
            
            # Crop the image
            cropped = img.crop((xmin, ymin, xmax + 1, ymax + 1))
            logger.info(f"Cropped from {img.size} to {cropped.size}")
            return cropped
        
        return img
    
    def adjust_lighting(self, img: Image.Image) -> Image.Image:
        """Adjust image lighting and exposure"""
        logger.info("Adjusting lighting...")
        
        # Convert to RGB if RGBA
        if img.mode == 'RGBA':
            rgb_img = Image.new('RGB', img.size, (255, 255, 255))
            rgb_img.paste(img, mask=img.split()[3])
            alpha = img.split()[3]
            has_alpha = True
        else:
            rgb_img = img
            has_alpha = False
        
        # Apply histogram equalization using OpenCV
        img_array = np.array(rgb_img)
        
        # Convert to LAB color space
        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)
        
        # Merge channels
        lab_clahe = cv2.merge([l_clahe, a, b])
        
        # Convert back to RGB
        img_array_adjusted = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
        
        # Convert back to PIL
        img_adjusted = Image.fromarray(img_array_adjusted)
        
        # Enhance brightness and contrast
        enhancer_brightness = ImageEnhance.Brightness(img_adjusted)
        img_adjusted = enhancer_brightness.enhance(1.1)  # Slight brightness increase
        
        enhancer_contrast = ImageEnhance.Contrast(img_adjusted)
        img_adjusted = enhancer_contrast.enhance(1.05)  # Slight contrast increase
        
        # Restore alpha channel if present
        if has_alpha:
            img_adjusted.putalpha(alpha)
        
        logger.info("Lighting adjusted")
        return img_adjusted
    
    def beautify(self, img: Image.Image) -> Image.Image:
        """Apply beautification filters"""
        logger.info("Applying beautification...")
        
        # Save alpha channel if present
        if img.mode == 'RGBA':
            alpha = img.split()[3]
            has_alpha = True
            # Convert to RGB for processing
            rgb_img = Image.new('RGB', img.size, (255, 255, 255))
            rgb_img.paste(img, mask=alpha)
        else:
            rgb_img = img
            has_alpha = False
        
        # Convert to numpy array for OpenCV processing
        img_array = np.array(rgb_img)
        
        # Apply bilateral filter for skin smoothing while preserving edges
        smooth = cv2.bilateralFilter(img_array, 9, 75, 75)
        
        # Subtle sharpening
        kernel_sharpening = np.array([[-1, -1, -1],
                                     [-1, 9, -1],
                                     [-1, -1, -1]])
        sharpened = cv2.filter2D(smooth, -1, kernel_sharpening)
        
        # Blend original with processed for natural look
        result = cv2.addWeighted(img_array, 0.3, sharpened, 0.7, 0)
        
        # Convert back to PIL
        img_beauty = Image.fromarray(result)
        
        # Enhance color saturation slightly
        enhancer = ImageEnhance.Color(img_beauty)
        img_beauty = enhancer.enhance(1.05)
        
        # Restore alpha channel if present
        if has_alpha:
            img_beauty.putalpha(alpha)
        
        logger.info("Beautification applied")
        return img_beauty
    
    def detect_face(self, img: Image.Image) -> Optional[Tuple[int, int, int, int]]:
        """Detect face in image and return bounding box"""
        logger.info("Detecting face for head size adjustment...")
        
        # Convert to RGB if needed
        if img.mode == 'RGBA':
            rgb_img = Image.new('RGB', img.size, (255, 255, 255))
            rgb_img.paste(img, mask=img.split()[3])
        else:
            rgb_img = img if img.mode == 'RGB' else img.convert('RGB')
        
        # Convert to numpy array
        img_array = np.array(rgb_img)
        
        if self.mp_face_detection:
            # Use MediaPipe
            results = self.mp_face_detection.process(img_array)
            if results.detections:
                detection = results.detections[0]
                bbox = detection.location_data.relative_bounding_box
                h, w = img_array.shape[:2]
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                logger.info(f"Face detected at ({x}, {y}) with size {width}x{height}")
                return (x, y, width, height)
        elif self.face_cascade is not None:
            # Use OpenCV
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            if len(faces) > 0:
                x, y, w, h = faces[0]  # Take the first face
                logger.info(f"Face detected at ({x}, {y}) with size {w}x{h}")
                return (x, y, w, h)
        
        logger.warning("No face detected")
        return None
    
    def adjust_head_size(self, img: Image.Image, target_head_ratio: float = 0.7) -> Image.Image:
        """
        Adjust image so head takes appropriate proportion of frame
        
        Args:
            img: Input image
            target_head_ratio: Target ratio of head height to image height (0.6-0.8 typical for ID photos)
        """
        face_bbox = self.detect_face(img)
        if not face_bbox:
            logger.warning("Could not detect face, skipping head size adjustment")
            return img
        
        x, y, face_width, face_height = face_bbox
        
        # Estimate head size (face is about 60-70% of head)
        head_height = int(face_height * 1.5)  # Approximate head height
        head_width = int(face_width * 1.3)    # Approximate head width
        
        # Calculate center of head
        head_center_x = x + face_width // 2
        head_center_y = y + face_height // 2 - int(face_height * 0.15)  # Adjust for forehead
        
        # Calculate crop box to achieve target head ratio
        target_img_height = int(head_height / target_head_ratio)
        target_img_width = int(target_img_height * 0.75)  # 3:4 aspect ratio for ID photos
        
        # Calculate crop boundaries
        crop_left = max(0, head_center_x - target_img_width // 2)
        crop_top = max(0, head_center_y - int(target_img_height * 0.35))  # Head positioned in upper third
        crop_right = min(img.width, crop_left + target_img_width)
        crop_bottom = min(img.height, crop_top + target_img_height)
        
        # Adjust if crop goes out of bounds
        if crop_right > img.width:
            crop_left = max(0, img.width - target_img_width)
            crop_right = img.width
        if crop_bottom > img.height:
            crop_top = max(0, img.height - target_img_height)
            crop_bottom = img.height
        
        # Crop the image
        cropped = img.crop((crop_left, crop_top, crop_right, crop_bottom))
        logger.info(f"Adjusted head size: cropped from {img.size} to {cropped.size}")
        logger.info(f"Head takes approximately {target_head_ratio*100:.0f}% of frame height")
        
        return cropped
    
    def replace_background(self, img: Image.Image, bg_color: Tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
        """
        Replace transparent or removed background with solid color
        
        Args:
            img: Input image (should have alpha channel from background removal)
            bg_color: RGB color tuple for new background (default white)
        """
        logger.info(f"Replacing background with color RGB{bg_color}")
        
        if img.mode != 'RGBA':
            logger.warning("Image doesn't have alpha channel, returning original")
            return img
        
        # Create new image with background color
        new_img = Image.new('RGB', img.size, bg_color)
        
        # Paste the image using its alpha channel as mask
        new_img.paste(img, mask=img.split()[3])
        
        logger.info("Background replaced")
        return new_img
    
    def resize_and_format(self, img: Image.Image, size: Tuple[int, int], 
                         maintain_aspect: bool = True, bg_color: Tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
        """Resize image to specified dimensions with specified background color"""
        logger.info(f"Resizing to {size[0]}x{size[1]}...")
        
        if maintain_aspect:
            # Calculate aspect ratio
            img.thumbnail(size, Image.Resampling.LANCZOS)
            
            # Create new image with target size and specified background color
            new_img = Image.new('RGB', size, bg_color)
            
            # Paste resized image centered
            x = (size[0] - img.width) // 2
            y = (size[1] - img.height) // 2
            
            if img.mode == 'RGBA':
                new_img.paste(img, (x, y), img)
            else:
                new_img.paste(img, (x, y))
        else:
            # Direct resize without maintaining aspect ratio
            new_img = img.resize(size, Image.Resampling.LANCZOS)
            if new_img.mode == 'RGBA':
                # Convert to RGB for JPEG with specified background
                rgb_img = Image.new('RGB', size, bg_color)
                rgb_img.paste(new_img, mask=new_img.split()[3])
                new_img = rgb_img
        
        logger.info(f"Resized to {new_img.size}")
        return new_img
    
    def process_photo(self, input_path: str, output_path: str,
                     remove_bg: bool = True,
                     adjust_light: bool = True,
                     apply_beauty: bool = True,
                     target_size: Tuple[int, int] = (240, 320),
                     auto_crop: bool = True,
                     adjust_head: bool = True,
                     head_ratio: float = 0.7,
                     bg_color: Tuple[int, int, int] = (197, 195, 191),
                     quality: int = 95) -> dict:
        """
        Process photo with all transformations
        
        Args:
            input_path: Path to input image
            output_path: Path to save processed image
            remove_bg: Whether to remove background
            adjust_light: Whether to adjust lighting
            apply_beauty: Whether to apply beautification
            target_size: Target dimensions (width, height)
            auto_crop: Whether to auto-crop after background removal
            adjust_head: Whether to adjust head size
            head_ratio: Target ratio of head to image height (0.6-0.8)
            bg_color: RGB tuple for background color
            quality: JPEG quality (1-100)
        
        Returns:
            Dictionary with processing statistics
        """
        start_time = time.time()
        stats = {
            'input_path': input_path,
            'output_path': output_path,
            'operations': []
        }
        
        try:
            # Load image
            img = self.load_image(input_path)
            stats['original_size'] = img.size
            stats['original_mode'] = img.mode
            
            # Apply transformations
            if remove_bg:
                img = self.remove_background(img)
                stats['operations'].append('background_removal')
                
                # Auto-crop to remove extra white space if enabled
                if auto_crop:
                    img = self.auto_crop_transparent(img)
                    stats['operations'].append('auto_crop')
            
            # Adjust head size if face is detected
            if adjust_head:
                img = self.adjust_head_size(img, head_ratio)
                stats['operations'].append(f'head_size_adjustment_{int(head_ratio*100)}%')
            
            if adjust_light:
                img = self.adjust_lighting(img)
                stats['operations'].append('lighting_adjustment')
            
            if apply_beauty:
                img = self.beautify(img)
                stats['operations'].append('beautification')
            
            # Replace background with specified color if image has alpha
            if img.mode == 'RGBA':
                img = self.replace_background(img, bg_color)
                stats['operations'].append(f'background_color_RGB{bg_color}')
            
            # Resize and format
            img = self.resize_and_format(img, target_size, bg_color=bg_color)
            stats['operations'].append(f'resize_to_{target_size[0]}x{target_size[1]}')
            stats['final_size'] = img.size
            
            # Save as JPEG
            img.save(output_path, 'JPEG', quality=quality, optimize=True)
            stats['output_format'] = 'JPEG'
            stats['quality'] = quality
            
            # Calculate file sizes
            stats['input_file_size'] = os.path.getsize(input_path)
            stats['output_file_size'] = os.path.getsize(output_path)
            stats['compression_ratio'] = stats['input_file_size'] / stats['output_file_size']
            
            # Processing time
            stats['processing_time'] = time.time() - start_time
            stats['status'] = 'success'
            
            logger.info(f"Photo processed successfully in {stats['processing_time']:.2f} seconds")
            logger.info(f"Output saved to: {output_path}")
            
        except Exception as e:
            stats['status'] = 'error'
            stats['error'] = str(e)
            logger.error(f"Processing failed: {e}")
            raise
        
        return stats


def main():
    """Main entry point for command-line usage"""
    parser = argparse.ArgumentParser(
        description='Process photos for licenses/IDs with background removal, lighting adjustment, and beautification'
    )
    parser.add_argument('input', help='Input image path')
    parser.add_argument('output', help='Output image path')
    parser.add_argument('--no-bg-removal', action='store_true', 
                       help='Skip background removal')
    parser.add_argument('--no-lighting', action='store_true',
                       help='Skip lighting adjustment')
    parser.add_argument('--no-beauty', action='store_true',
                       help='Skip beautification')
    parser.add_argument('--width', type=int, default=240,
                       help='Target width in pixels (default: 240)')
    parser.add_argument('--height', type=int, default=320,
                       help='Target height in pixels (default: 320)')
    parser.add_argument('--no-auto-crop', action='store_true',
                       help='Skip auto-cropping after background removal')
    parser.add_argument('--no-head-adjust', action='store_true',
                       help='Skip head size adjustment')
    parser.add_argument('--head-ratio', type=float, default=0.7,
                       help='Target head to image height ratio (default: 0.7)')
    parser.add_argument('--bg-color', nargs=3, type=int, default=[197, 195, 191],
                       metavar=('R', 'G', 'B'),
                       help='Background color as RGB values (default: 197 195 191 matching sample)')
    parser.add_argument('--quality', type=int, default=95,
                       help='JPEG quality 1-100 (default: 95)')
    parser.add_argument('--model', default='u2net',
                       help='rembg model to use (default: u2net)')
    parser.add_argument('--json', action='store_true',
                       help='Output processing statistics as JSON')
    
    args = parser.parse_args()
    
    # Initialize processor
    processor = PhotoProcessor(model_name=args.model)
    
    # Process photo
    stats = processor.process_photo(
        input_path=args.input,
        output_path=args.output,
        remove_bg=not args.no_bg_removal,
        adjust_light=not args.no_lighting,
        apply_beauty=not args.no_beauty,
        target_size=(args.width, args.height),
        auto_crop=not args.no_auto_crop,
        adjust_head=not args.no_head_adjust,
        head_ratio=args.head_ratio,
        bg_color=tuple(args.bg_color),
        quality=args.quality
    )
    
    # Output statistics
    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print("\nProcessing Complete!")
        print(f"Input: {stats['input_path']}")
        print(f"Output: {stats['output_path']}")
        print(f"Operations: {', '.join(stats['operations'])}")
        print(f"Original size: {stats['original_size']}")
        print(f"Final size: {stats['final_size']}")
        print(f"Processing time: {stats['processing_time']:.2f} seconds")
        print(f"File size reduction: {(1 - stats['output_file_size']/stats['input_file_size'])*100:.1f}%")


if __name__ == '__main__':
    main()