#!/usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch

try:
    # Try to import LOFTR, which requires pre-installation
    from kornia.feature import LoFTR
except ImportError:
    print("Warning: LOFTR library is not installed. Please install it with 'pip install kornia'.")
    print("Using fallback method for image fusion...")
    LoFTR = None

def prepare_image_for_loftr(img):
    """
    Prepare the image for LOFTR processing
    
    Parameters:
        img: Input image
    
    Returns:
        Processed image tensor
    """
    # Convert to grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    # Resize (optional)
    # gray = cv2.resize(gray, (640, 480))
    
    # Normalize and convert to tensor
    gray_tensor = torch.from_numpy(gray).float() / 255.0
    gray_tensor = gray_tensor.unsqueeze(0).unsqueeze(0)  # Add batch and channel dimensions
    
    return gray_tensor

def align_with_loftr(rgb_frame, lwir_frame, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Use LOFTR for high-precision geometric alignment of RGB and LWIR images
    
    Parameters:
        rgb_frame: RGB image
        lwir_frame: LWIR image
        device: The device to use ('cuda' or 'cpu')
    
    Returns:
        Aligned RGB image
    """
    # Ensure LOFTR is installed
    if LoFTR is None:
        return fallback_align(rgb_frame, lwir_frame)
    
    # Create LOFTR model
    matcher = LoFTR(pretrained='outdoor').to(device)
    
    # Prepare images
    rgb_tensor = prepare_image_for_loftr(rgb_frame)
    lwir_tensor = prepare_image_for_loftr(lwir_frame)
    
    # Move tensors to the specified device
    rgb_tensor = rgb_tensor.to(device)
    lwir_tensor = lwir_tensor.to(device)
    
    # Perform feature matching
    with torch.no_grad():
        matcher({'image0': rgb_tensor, 'image1': lwir_tensor})
        mkpts0 = matcher.mkpts0_f.cpu().numpy()
        mkpts1 = matcher.mkpts1_f.cpu().numpy()
    
    # If there are too few matching points, fall back to simple resizing
    if len(mkpts0) < 4 or len(mkpts1) < 4:
        print(f"Warning: Insufficient number of matching points found ({len(mkpts0)}), using simple resizing")
        return fallback_align(rgb_frame, lwir_frame)
    
    # Calculate homography matrix
    try:
        H, _ = cv2.findHomography(mkpts0, mkpts1, cv2.RANSAC, 5.0)
        if H is None:
            return fallback_align(rgb_frame, lwir_frame)
        
        # Apply transformation
        h, w = lwir_frame.shape[:2]
        aligned_rgb = cv2.warpPerspective(rgb_frame, H, (w, h))
        
        # Fuse the images
        return align_and_fuse(aligned_rgb, lwir_frame)
    except:
        print("Warning: Homography matrix calculation failed, using simple resizing")
        return fallback_align(rgb_frame, lwir_frame)

def fallback_align(rgb_frame, lwir_frame):
    """
    Fallback alignment method when LOFTR is unavailable
    
    Parameters:
        rgb_frame: RGB image
        lwir_frame: LWIR image
    
    Returns:
        Aligned RGB image and fused image
    """
    # Simple resizing
    h, w = lwir_frame.shape[:2]
    aligned_rgb = cv2.resize(rgb_frame, (w, h))
    
    # Fuse the images
    return align_and_fuse(aligned_rgb, lwir_frame)

def align_and_fuse(rgb_frame, lwir_frame, alpha=0.7):
    """
    Fuse the aligned RGB and LWIR images
    
    Parameters:
        rgb_frame: Aligned RGB image
        lwir_frame: LWIR image
        alpha: Fusion weight
    
    Returns:
        Fused image
    """
    # Ensure LWIR is 3-channel
    if len(lwir_frame.shape) == 2:
        lwir_colored = cv2.cvtColor(lwir_frame, cv2.COLOR_GRAY2BGR)
    else:
        lwir_colored = lwir_frame
    
    # Apply heatmap to LWIR image (ensure it's suitable for heatmap application)
    if lwir_colored.dtype != np.uint8:
        lwir_colored = (lwir_colored * 255).astype(np.uint8)
    lwir_heatmap = cv2.applyColorMap(lwir_colored, cv2.COLORMAP_JET)
    
    # Simple fusion
    fused = cv2.addWeighted(rgb_frame, alpha, lwir_heatmap, 1-alpha, 0)
    
    return fused

def process_video_with_loftr(rgb_path, lwir_path, output_path):
    """
    Process video streams with LOFTR and perform fusion
    
    Parameters:
        rgb_path: RGB video path
        lwir_path: LWIR video path
        output_path: Output video path
    """
    # Open the video
    rgb_cap = cv2.VideoCapture(rgb_path)
    lwir_cap = cv2.VideoCapture(lwir_path)
    
    # Check if the video was opened successfully
    if not rgb_cap.isOpened() or not lwir_cap.isOpened():
        print("Unable to open video files")
        return
    
    # Get the LWIR video’s frame rate and resolution
    fps = lwir_cap.get(cv2.CAP_PROP_FPS)
    width = int(lwir_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(lwir_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Get the total number of frames
    total_frames = int(min(rgb_cap.get(cv2.CAP_PROP_FRAME_COUNT), 
                           lwir_cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    
    # Process each frame
    with tqdm(total=total_frames, desc="Processing video") as pbar:
        while rgb_cap.isOpened() and lwir_cap.isOpened():
            # Read the frames
            ret1, rgb_frame = rgb_cap.read()
            ret2, lwir_frame = lwir_cap.read()
            
            # If reading failed, break the loop
            if not ret1 or not ret2:
                break
            
            # Use LOFTR for alignment and fusion
            fused_frame = align_with_loftr(rgb_frame, lwir_frame)
            
            # Write to output video
            out.write(fused_frame)
            
            # Update progress bar
            pbar.update(1)
    
    # Release resources
    rgb_cap.release()
    lwir_cap.release()
    out.release()
    print(f"Video processing complete, output saved to: {output_path}")

def main():
    """Main function"""
    rgb_path = "RGB.mp4"
    lwir_path = "LWIR.mp4"
    output_path = "loftr_fusion_output.avi"
    
    # Process the video
    process_video_with_loftr(rgb_path, lwir_path, output_path)

if __name__ == "__main__":
    main()
