#!/usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm import tqdm

def resize_rgb_to_lwir(rgb_frame, lwir_frame, method='sobel'):
    """
    Dynamically adjust the size of the RGB image based on the edge information of the LWIR image
    
    Parameters:
        rgb_frame: RGB image
        lwir_frame: LWIR image
        method: Edge detection method, can be 'sobel' or 'canny'
    
    Returns:
        Resized RGB image
    """
    # Ensure LWIR image is in grayscale
    if len(lwir_frame.shape) == 3:
        lwir_gray = cv2.cvtColor(lwir_frame, cv2.COLOR_BGR2GRAY)
    else:
        lwir_gray = lwir_frame
    
    # Convert RGB to grayscale for edge detection
    rgb_gray = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY)
    
    # Edge detection
    if method == 'sobel':
        # Sobel edge detection
        lwir_edges_x = cv2.Sobel(lwir_gray, cv2.CV_64F, 1, 0, ksize=3)
        lwir_edges_y = cv2.Sobel(lwir_gray, cv2.CV_64F, 0, 1, ksize=3)
        lwir_edges = cv2.magnitude(lwir_edges_x, lwir_edges_y)
        lwir_edges = cv2.normalize(lwir_edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        rgb_edges_x = cv2.Sobel(rgb_gray, cv2.CV_64F, 1, 0, ksize=3)
        rgb_edges_y = cv2.Sobel(rgb_gray, cv2.CV_64F, 0, 1, ksize=3)
        rgb_edges = cv2.magnitude(rgb_edges_x, rgb_edges_y)
        rgb_edges = cv2.normalize(rgb_edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    else:
        # Canny edge detection
        lwir_edges = cv2.Canny(lwir_gray, 50, 150)
        rgb_edges = cv2.Canny(rgb_gray, 50, 150)
    
    # Feature matching
    # Create an ORB feature detector
    orb = cv2.ORB_create()
    
    # Detect keypoints and descriptors
    kp1, des1 = orb.detectAndCompute(rgb_edges, None)
    kp2, des2 = orb.detectAndCompute(lwir_edges, None)
    
    # If not enough keypoints are detected, return simply resized image
    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return cv2.resize(rgb_frame, (lwir_gray.shape[1], lwir_gray.shape[0]))
    
    # Create BFMatcher
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    
    # Match descriptors
    matches = bf.match(des1, des2)
    
    # Sort by distance
    matches = sorted(matches, key=lambda x: x.distance)
    
    # Take the top 10 best matches
    good_matches = matches[:min(10, len(matches))]
    
    if len(good_matches) < 4:
        return cv2.resize(rgb_frame, (lwir_gray.shape[1], lwir_gray.shape[0]))
    
    # Extract matched points
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    
    # Compute homography matrix
    try:
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if M is None:
            return cv2.resize(rgb_frame, (lwir_gray.shape[1], lwir_gray.shape[0]))
        
        # Apply transformation
        aligned_rgb = cv2.warpPerspective(rgb_frame, M, (lwir_gray.shape[1], lwir_gray.shape[0]))
        return aligned_rgb
    except:
        # If transformation fails, return simply resized image
        return cv2.resize(rgb_frame, (lwir_gray.shape[1], lwir_gray.shape[0]))

def fusion_rgb_lwir(rgb_frame, lwir_frame, alpha=0.7):
    """
    Fuse RGB and LWIR images
    
    Parameters:
        rgb_frame: Resized RGB image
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
    
    # Apply heatmap to LWIR image
    lwir_heatmap = cv2.applyColorMap(lwir_colored, cv2.COLORMAP_JET)
    
    # Simple fusion
    fused = cv2.addWeighted(rgb_frame, alpha, lwir_heatmap, 1-alpha, 0)
    return fused

def enhance_edges(image, method='sobel'):
    """
    Enhance the edges of an image
    
    Parameters:
        image: Input image
        method: Edge detection method, can be 'sobel' or 'canny'
    
    Returns:
        Enhanced image
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    if method == 'sobel':
        # Sobel edge detection
        edges_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        edges_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edges = cv2.magnitude(edges_x, edges_y)
        edges = cv2.normalize(edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    else:
        # Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
    
    # Enhance the original image
    if len(image.shape) == 3:
        enhanced = image.copy()
        enhanced[edges > 50] = [0, 255, 0]  # Mark edges with green
    else:
        enhanced = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        enhanced[edges > 50] = [0, 255, 0]
    
    return enhanced

def process_video(rgb_path, lwir_path, output_path, edge_method='sobel', alpha=0.7):
    """
    Process video streams and perform fusion
    
    Parameters:
        rgb_path: Path to the RGB video
        lwir_path: Path to the LWIR video
        output_path: Path to save the output video
        edge_method: Edge detection method
        alpha: Fusion weight
    """
    # Open video
    rgb_cap = cv2.VideoCapture(rgb_path)
    lwir_cap = cv2.VideoCapture(lwir_path)
    
    # Check if video is opened successfully
    if not rgb_cap.isOpened() or not lwir_cap.isOpened():
        print("Unable to open video files")
        return
    
    # Get FPS and resolution of the LWIR video
    fps = lwir_cap.get(cv2.CAP_PROP_FPS)
    width = int(lwir_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(lwir_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Get total number of frames
    total_frames = int(min(rgb_cap.get(cv2.CAP_PROP_FRAME_COUNT), 
                           lwir_cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    
    # Process each frame
    with tqdm(total=total_frames, desc="Processing video") as pbar:
        while rgb_cap.isOpened() and lwir_cap.isOpened():
            # Read frames
            ret1, rgb_frame = rgb_cap.read()
            ret2, lwir_frame = lwir_cap.read()
            
            # If reading fails, exit the loop
            if not ret1 or not ret2:
                break
            
            # Resize RGB image
            aligned_rgb = resize_rgb_to_lwir(rgb_frame, lwir_frame, method=edge_method)
            
            # Fuse images
            fused_frame = fusion_rgb_lwir(aligned_rgb, lwir_frame, alpha=alpha)
            
            # Write output video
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
    output_path = "fused_output.avi"
    
   
