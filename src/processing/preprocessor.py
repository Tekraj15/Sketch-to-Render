import numpy as np
from PIL import Image

class Preprocessor:
    def process_sketch_input(self, sketch_input) -> Image.Image:
        """
        Handles Gradio input and returns a PIL Image with
        BLACK lines on a WHITE background.
        """
        if sketch_input is None: return None
        
        # Gradio Dict handling
        if isinstance(sketch_input, dict):
            sketch_input = sketch_input.get("composite", None)
        if sketch_input is None: return None
            
        # Convert to PIL
        if isinstance(sketch_input, np.ndarray):
            image = Image.fromarray(sketch_input.astype('uint8'))
        else:
            image = sketch_input

        # Handle Transparency -> White Background
        # This ensures we have a solid white sheet with black lines
        if image.mode != 'RGB':
            background = Image.new("RGB", image.size, (255, 255, 255))
            if image.mode == 'RGBA':
                background.paste(image, mask=image.split()[3])
            else:
                background.paste(image)
            image = background
            
        return image

        return image

    def process_uploaded_sketch(self, image, input_mode="Digital Sketch") -> Image.Image:
        """
        Robustly handles uploads by ensuring lines are THICK and BRIGHT (High Contrast).
        """
        import cv2
        import numpy as np
        from PIL import Image, ImageOps

        # 1. Normalize to Numpy (RGB)
        if isinstance(image, Image.Image):
             img_np = np.array(image.convert("RGB"))
        else:
             img_np = image

        # 2. Process based on Input Mode
        if input_mode == "Real Photo":
            # CANNY EDGE DETECTION (For Photos of Objects/People)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            # Extract edges
            edges = cv2.Canny(gray, 100, 200)
            # DILATE: Thicken lines so ControlNet sees them clearly
            kernel = np.ones((2,2), np.uint8) 
            img_np = cv2.dilate(edges, kernel, iterations=1)
            # Canny is already White-on-Black, so convert to RGB and skip inversion
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
            do_invert = False 

        elif input_mode == "Paper Sketch":
            # ADAPTIVE THRESHOLD + DILATION (For Scanned Drawings)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            
            # A. Contrast Boost: Adaptive Threshold
            # This forces every pixel to be either 0 (Line) or 255 (Paper)
            thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
            )
            
            # B. Invert NOW (before thickening)
            # We want White Lines on Black Background
            thresh_inverted = cv2.bitwise_not(thresh)
            
            # C. Dilation (Thickening)
            # Crucial step: Make thin pencil lines BOLDER to survive resizing
            kernel = np.ones((2,2), np.uint8)
            dilated = cv2.dilate(thresh_inverted, kernel, iterations=1)
            
            img_np = cv2.cvtColor(dilated, cv2.COLOR_GRAY2RGB)
            do_invert = False # We already inverted manually above

        else: 
            # "Digital Sketch" (Default)
            # Just invert standard black-on-white drawings
            do_invert = True

        # 3. Final Inversion (Only if not handled above)
        image_pil = Image.fromarray(img_np)
        if do_invert:
            image_pil = ImageOps.invert(image_pil)

        # 4. Smart Padding (Letterboxing)
        target_size = 512
        w, h = image_pil.size
        scale = target_size / max(w, h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Use NEAREST for sketches to preserve hard lines (avoid blurring)
        image_pil = image_pil.resize((new_w, new_h), Image.NEAREST)
        
        # Create Black Canvas
        final_image = Image.new("RGB", (target_size, target_size), (0, 0, 0))
        
        # Paste centered
        paste_x = (target_size - new_w) // 2
        paste_y = (target_size - new_h) // 2
        final_image.paste(image_pil, (paste_x, paste_y))
        
        return final_image

    def get_canny(self, image: Image.Image) -> Image.Image:
        """
        PREPARES IMAGE FOR CONTROLNET SCRIBBLE
        
        CRITICAL CHANGE:
        We do NOT invert colors anymore.
        ControlNet Scribble expects: BLACK lines on WHITE background.
        """
        # We simply return the cleaned "Black-on-White" image.
        # No inversion (255 - img) needed.
        return image