import torch
import time
import os
import sys
from PIL import Image
import numpy as np
import cv2

# Ensure the root directory is in the python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.engine.pipeline import SketchToRenderEngine
from src.processing.preprocessor import Preprocessor

def run_distillation_benchmark():
    print("🚀 Starting Distillation Performance Benchmark...")
    os.makedirs("assets", exist_ok=True)
    
    preprocessor = Preprocessor()
    
    # Dummy Sketch
    dummy_sketch = np.zeros((512, 512, 3), dtype=np.uint8)
    cv2.circle(dummy_sketch, (256, 256), 150, (255, 255, 255), 3)
    sketch_pil = Image.fromarray(dummy_sketch)
    control_image = preprocessor.get_canny(sketch_pil)
    
    prompt = "A futuristic electric hypercar, side view, neon lights, 8k, photorealistic"
    neg_prompt = "blurry, low quality"

    # Configurations to test
    configs = [
        {"name": "High Fidelity (SD 1.5)", "steps": 50, "dist": "none", "model": "runwayml/stable-diffusion-v1-5"},
        {"name": "Real-Time (LCM-LoRA)", "steps": 4, "dist": "lcm", "model": "runwayml/stable-diffusion-v1-5"},
        # Turbo testing would require sd-turbo weights, which we'll skip if not cached
    ]

    results = []

    for cfg in configs:
        print(f"\n--- Testing: {cfg['name']} ---")
        
        # Temporary config for engine
        tmp_cfg = {
            'pipeline': {
                'base_model': cfg['model'],
                'controlnet_model': "lllyasviel/sd-controlnet-canny",
                'lcm_lora_id': "latent-consistency/lcm-lora-sdv1-5",
                'device': "mps" if torch.backends.mps.is_available() else "cpu",
                'distillation_type': cfg['dist']
            }
        }
        
        # Create a temp yaml
        with open("configs/tmp_bench.yaml", "w") as f:
            import yaml
            yaml.dump(tmp_cfg, f)
            
        try:
            engine = SketchToRenderEngine("configs/tmp_bench.yaml")
            
            # Warmup
            _ = engine.generate(prompt, neg_prompt, control_image, num_inference_steps=1)
            
            # Benchmark
            start = time.time()
            output = engine.generate(prompt, neg_prompt, control_image, num_inference_steps=cfg['steps'])
            latency = (time.time() - start) * 1000
            
            print(f"Latency: {latency:.2f}ms")
            results.append((cfg['name'], latency, output))
            
        except Exception as e:
            print(f"Error testing {cfg['name']}: {e}")

    # Generate Comparison Image
    if results:
        combined = Image.new('RGB', (512 * len(results), 512 + 50))
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(combined)
        
        for i, (name, latency, img) in enumerate(results):
            combined.paste(img, (i * 512, 50))
            draw.text((i * 512 + 10, 10), f"{name}: {latency:.0f}ms", fill="white")
            
        combined.save("assets/distillation_comparison.png")
        print("\n✅ Benchmark complete. Comparison saved to assets/distillation_comparison.png")

if __name__ == "__main__":
    run_distillation_benchmark()
