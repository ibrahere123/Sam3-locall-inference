"""
SAM3 Frame-by-Frame Video Inference Script (Memory Optimized for 6GB GPU)

This script processes video frame-by-frame using SAM3 IMAGE model to avoid OOM errors.
Perfect for GPUs with limited memory (like RTX 3050 6GB).

Make sure you have authenticated with Hugging Face before running:
    huggingface-cli login
"""

import torch
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
import gc
import os

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# ============================================================================
# CONFIGURATION - Update these values for your use case
# ============================================================================
VIDEO_PATH = r"C:\Users\Lenovo\Desktop\Personal\sam-3\test3.mp4"
TEXT_PROMPT = "Ball"  # Text description of what to segment
OUTPUT_DIR = r"C:\Users\Lenovo\Desktop\Personal\sam-3\output"  # Where to save results

# Memory optimization settings
MAX_FRAMES = 150  # Limit number of frames to process (None = all frames)
PROCESS_EVERY_N_FRAMES = 1  # Process every Nth frame (1=all, 2=every other, etc.)
RESIZE_FACTOR = 1  # Resize frames (0.5 = half size, saves LOTS of memory)
BATCH_CLEAR_INTERVAL = 1  # Clear cache every N frames

# ============================================================================
# GPU Detection and Setup
# ============================================================================
def check_gpu_availability():
    """Check and print GPU availability information."""
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
        
        print("=" * 70)
        print("GPU INFORMATION")
        print("=" * 70)
        print(f"✓ CUDA is available!")
        print(f"✓ Number of GPUs: {gpu_count}")
        print(f"✓ GPU Device: {gpu_name}")
        print(f"✓ GPU Memory: {gpu_memory:.2f} GB")
        print(f"✓ CUDA Version: {torch.version.cuda}")
        print("=" * 70)
        return "cuda"
    else:
        print("=" * 70)
        print("⚠ WARNING: CUDA is not available. Running on CPU.")
        print("=" * 70)
        return "cpu"


def clear_memory(device):
    """Aggressively clear memory to prevent OOM."""
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def get_video_info(video_path):
    """Get video information without loading entire video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    cap.release()
    
    return {
        "total_frames": total_frames,
        "fps": fps,
        "width": width,
        "height": height
    }


# ============================================================================
# Frame-by-Frame Video Processing
# ============================================================================
def process_video_frame_by_frame():
    """Process video frame-by-frame using SAM3 image model to avoid OOM."""
    
    # Check GPU availability
    device = check_gpu_availability()
    
    # Get video info
    print("\n" + "=" * 70)
    print("VIDEO INFORMATION")
    print("=" * 70)
    
    try:
        video_info = get_video_info(VIDEO_PATH)
        print(f"✓ Video path: {VIDEO_PATH}")
        print(f"✓ Total frames: {video_info['total_frames']}")
        print(f"✓ FPS: {video_info['fps']:.2f}")
        print(f"✓ Resolution: {video_info['width']}x{video_info['height']}")
    except Exception as e:
        print(f"✗ Error reading video: {e}")
        return None
    
    # Calculate frames to process
    frames_to_process = min(
        video_info['total_frames'],
        MAX_FRAMES if MAX_FRAMES else video_info['total_frames']
    )
    frames_to_process = frames_to_process // PROCESS_EVERY_N_FRAMES
    
    print(f"✓ Will process {frames_to_process} frames (every {PROCESS_EVERY_N_FRAMES} frame(s))")
    if RESIZE_FACTOR != 1.0:
        new_w = int(video_info['width'] * RESIZE_FACTOR)
        new_h = int(video_info['height'] * RESIZE_FACTOR)
        print(f"✓ Frames will be resized to: {new_w}x{new_h}")
    print("=" * 70)
    
    # Build SAM3 image model
    print("\n" + "=" * 70)
    print("BUILDING SAM3 IMAGE MODEL")
    print("=" * 70)
    print("Loading model from Hugging Face...")
    print("This may take a few minutes on first run...")
    
    try:
        clear_memory(device)
        
        # Build image model (much lighter than video model)
        model = build_sam3_image_model(
            device=device,
            eval_mode=True,
            enable_inst_interactivity=False  # Disable to save memory
        )
        
        processor = Sam3Processor(model)
        print("✓ Model loaded successfully!")
        
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        print("\nMake sure you have:")
        print("1. Authenticated with Hugging Face: huggingface-cli login")
        print("2. Requested access to the SAM3 model at: https://huggingface.co/facebook/sam3")
        return None
    
    # Create output directory
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"✓ Output directory: {output_path}")
    print("=" * 70)
    
    # Process video frame by frame
    print("\n" + "=" * 70)
    print("PROCESSING VIDEO FRAMES")
    print("=" * 70)
    
    cap = cv2.VideoCapture(VIDEO_PATH)
    results = []
    frame_idx = 0
    processed_count = 0
    
    try:
        while cap.isOpened() and (MAX_FRAMES is None or frame_idx < MAX_FRAMES):
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames based on PROCESS_EVERY_N_FRAMES
            if frame_idx % PROCESS_EVERY_N_FRAMES != 0:
                frame_idx += 1
                continue
            
            try:
                # Resize frame if needed
                if RESIZE_FACTOR != 1.0:
                    new_width = int(frame.shape[1] * RESIZE_FACTOR)
                    new_height = int(frame.shape[0] * RESIZE_FACTOR)
                    frame = cv2.resize(frame, (new_width, new_height))
                
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                
                # Process with SAM3 (with memory management)
                with torch.no_grad():
                    inference_state = processor.set_image(pil_image)
                    output = processor.set_text_prompt(
                        state=inference_state,
                        prompt=TEXT_PROMPT
                    )
                
                # Extract results
                masks = output.get("masks", None)
                boxes = output.get("boxes", None)
                scores = output.get("scores", None)
                
                # Store results (move to CPU to free GPU memory)
                frame_result = {
                    "frame_idx": frame_idx,
                    "masks": masks.cpu().numpy() if masks is not None and isinstance(masks, torch.Tensor) else masks,
                    "boxes": boxes.cpu().numpy() if boxes is not None and isinstance(boxes, torch.Tensor) else boxes,
                    "scores": scores.cpu().numpy() if scores is not None and isinstance(scores, torch.Tensor) else scores,
                }
                results.append(frame_result)
                
                processed_count += 1
                
                # Print progress
                if processed_count % 10 == 0 or processed_count == 1:
                    print(f"✓ Processed frame {frame_idx}/{video_info['total_frames']} "
                          f"({processed_count}/{frames_to_process})")
                    
                    if device == "cuda":
                        allocated = torch.cuda.memory_allocated(0) / 1024**3
                        print(f"  GPU Memory: {allocated:.2f} GB")
                
                # Aggressive memory cleanup every N frames
                if processed_count % BATCH_CLEAR_INTERVAL == 0:
                    clear_memory(device)
                
            except Exception as e:
                print(f"⚠ Error processing frame {frame_idx}: {e}")
                # Continue with next frame instead of failing
            
            frame_idx += 1
        
    finally:
        cap.release()
        clear_memory(device)
    
    print("\n" + "=" * 70)
    print("PROCESSING COMPLETE")
    print("=" * 70)
    print(f"✓ Successfully processed {processed_count} frames")
    print(f"✓ Results saved to: {output_path}")
    
    if device == "cuda":
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        reserved = torch.cuda.memory_reserved(0) / 1024**3
        print(f"✓ Final GPU Memory - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")
    
    print("=" * 70)
    
    # Save results to file
    save_results(results, output_path)
    
    # Create annotated video
    create_annotated_video(results, output_path)
    
    return results


def save_results(results, output_dir):
    """Save segmentation results to disk."""
    output_dir = Path(output_dir)
    
    # Save as numpy file
    np_file = output_dir / "segmentation_results.npz"
    np.savez_compressed(
        np_file,
        results=results
    )
    print(f"✓ Results saved to: {np_file}")
    
    # Save summary
    summary_file = output_dir / "summary.txt"
    with open(summary_file, 'w') as f:
        f.write(f"SAM3 Frame-by-Frame Segmentation Results\n")
        f.write(f"=" * 50 + "\n")
        f.write(f"Total frames processed: {len(results)}\n")
        f.write(f"Text prompt: {TEXT_PROMPT}\n")
        f.write(f"Video path: {VIDEO_PATH}\n")
        f.write(f"\nFrame-by-frame results:\n")
        for i, result in enumerate(results):
            masks = result.get('masks')
            boxes = result.get('boxes')
            scores = result.get('scores')
            f.write(f"\nFrame {result['frame_idx']}:\n")
            if masks is not None:
                f.write(f"  Masks shape: {masks.shape}\n")
            if boxes is not None:
                f.write(f"  Boxes shape: {boxes.shape}\n")
            if scores is not None:
                f.write(f"  Scores: {scores}\n")
    
    print(f"✓ Summary saved to: {summary_file}")


def create_annotated_video(results, output_dir):
    """Create an annotated video with segmentation masks overlaid."""
    output_dir = Path(output_dir)
    output_video_path = output_dir / "annotated_video.mp4"
    
    print("\n" + "=" * 70)
    print("CREATING ANNOTATED VIDEO")
    print("=" * 70)
    
    # Get video info
    video_info = get_video_info(VIDEO_PATH)
    
    # Calculate output dimensions based on resize factor
    output_width = int(video_info['width'] * RESIZE_FACTOR)
    output_height = int(video_info['height'] * RESIZE_FACTOR)
    fps = video_info['fps']
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(
        str(output_video_path),
        fourcc,
        fps / PROCESS_EVERY_N_FRAMES,  # Adjust FPS based on frame skipping
        (output_width, output_height)
    )
    
    if not out.isOpened():
        print("✗ Failed to create video writer")
        return None
    
    # Open original video
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    # Create a mapping of frame indices to results
    results_dict = {r['frame_idx']: r for r in results}
    
    frame_idx = 0
    written_frames = 0
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Only process frames that were in our results
            if frame_idx in results_dict:
                # Resize frame to match processing size
                if RESIZE_FACTOR != 1.0:
                    frame = cv2.resize(frame, (output_width, output_height))
                
                result = results_dict[frame_idx]
                masks = result.get('masks')
                boxes = result.get('boxes')
                scores = result.get('scores')
                
                # Overlay masks
                if masks is not None and len(masks) > 0:
                    frame = overlay_masks(frame, masks, boxes, scores)
                
                # Add frame info text
                cv2.putText(
                    frame,
                    f"Frame: {frame_idx} | Prompt: {TEXT_PROMPT}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )
                
                out.write(frame)
                written_frames += 1
                
                if written_frames % 30 == 0:
                    print(f"✓ Written {written_frames}/{len(results)} frames")
            
            frame_idx += 1
        
    finally:
        cap.release()
        out.release()
    
    print(f"✓ Annotated video saved to: {output_video_path}")
    print(f"✓ Total frames written: {written_frames}")
    print("=" * 70)
    
    return output_video_path


def overlay_masks(frame, masks, boxes=None, scores=None, alpha=0.5):
    """Overlay segmentation masks on frame with colors and bounding boxes."""
    # Create a copy to overlay
    overlay = frame.copy()
    
    # Define colors for different instances (BGR format)
    colors = [
        (255, 0, 0),    # Blue
        (0, 255, 0),    # Green
        (0, 0, 255),    # Red
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
    ]
    
    # Handle different mask shapes
    if len(masks.shape) == 2:
        # Single mask (H, W)
        masks = masks[np.newaxis, ...]
    elif len(masks.shape) == 4:
        # (B, 1, H, W) -> (B, H, W)
        masks = masks.squeeze(1)
    
    # Process each mask
    for idx, mask in enumerate(masks):
        if mask.max() == 0:
            continue  # Skip empty masks
        
        # Get color for this instance
        color = colors[idx % len(colors)]
        
        # Resize mask to frame size if needed
        if mask.shape[:2] != frame.shape[:2]:
            mask = cv2.resize(
                mask.astype(np.uint8),
                (frame.shape[1], frame.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )
        
        # Convert mask to binary
        binary_mask = (mask > 0.5).astype(np.uint8)
        
        # Create colored mask
        colored_mask = np.zeros_like(frame)
        colored_mask[binary_mask == 1] = color
        
        # Blend with overlay
        overlay = cv2.addWeighted(overlay, 1, colored_mask, alpha, 0)
        
        # Draw contours
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, color, 2)
        
        # Draw bounding box if available
        if boxes is not None and idx < len(boxes):
            box = boxes[idx]
            x1, y1, x2, y2 = map(int, box[:4])
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            
            # Draw score if available
            if scores is not None and idx < len(scores):
                score = scores[idx]
                label = f"{score:.2f}"
                cv2.putText(
                    overlay,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )
    
    return overlay


# ============================================================================
# Entry Point
# ============================================================================
if __name__ == "__main__":
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "SAM3 FRAME-BY-FRAME INFERENCE" + " " * 23 + "║")
    print("║" + " " * 20 + "(Memory Optimized)" + " " * 30 + "║")
    print("╚" + "=" * 68 + "╝")
    print("\n")
    
    # Validate configuration
    if not Path(VIDEO_PATH).exists():
        print(f"✗ ERROR: Video file not found: {VIDEO_PATH}")
        print("Please update VIDEO_PATH in the script configuration!")
        exit(1)
    
    print("Configuration:")
    print(f"  Video: {VIDEO_PATH}")
    print(f"  Text Prompt: '{TEXT_PROMPT}'")
    print(f"  Max Frames: {MAX_FRAMES if MAX_FRAMES else 'All'}")
    print(f"  Process Every N Frames: {PROCESS_EVERY_N_FRAMES}")
    print(f"  Resize Factor: {RESIZE_FACTOR}")
    print(f"  Output Directory: {OUTPUT_DIR}")
    print()
    
    # Run frame-by-frame inference
    results = process_video_frame_by_frame()
    
    if results is not None and len(results) > 0:
        print("\n" + "=" * 70)
        print("ALL DONE!")
        print("=" * 70)
        print(f"✓ Processed {len(results)} frames")
        print(f"✓ Annotated video created: {OUTPUT_DIR}/annotated_video.mp4")
        print(f"✓ Results saved: {OUTPUT_DIR}/segmentation_results.npz")
        print(f"✓ Summary saved: {OUTPUT_DIR}/summary.txt")
        print("=" * 70)
    else:
        print("\n✗ Inference failed or no results generated.")
