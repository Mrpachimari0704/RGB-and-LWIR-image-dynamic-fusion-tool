#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import os
import argparse
from tqdm import tqdm
import cv2

# Attempt to import various fusion modules
try:
    from fusion_align import process_video as process_basic
except ImportError:
    print("Warning: Failed to import basic fusion module")
    process_basic = None

try:
    from superfusion import process_video_with_superfusion as process_superfusion
except ImportError:
    print("Warning: Failed to import SuperFusion module")
    process_superfusion = None

try:
    from loftr_fusion import process_video_with_loftr as process_loftr
except ImportError:
    print("Warning: Failed to import LOFTR module")
    process_loftr = None

def parse_arguments():
    """
    Parse command line arguments
    
    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(description='Dynamic fusion tool for RGB and LWIR images')
    
    parser.add_argument('--rgb', type=str, default='RGB.mp4',
                        help='Path to RGB video (default: RGB.mp4)')
    
    parser.add_argument('--lwir', type=str, default='LWIR.mp4',
                        help='Path to LWIR video (default: LWIR.mp4)')
    
    parser.add_argument('--output', type=str, default='fusion_output.avi',
                        help='Output video path (default: fusion_output.avi)')
    
    parser.add_argument('--method', type=str, default='superfusion',
                        choices=['basic', 'superfusion', 'loftr'],
                        help='Fusion method (default: superfusion)')
    
    parser.add_argument('--edge', type=str, default='sobel',
                        choices=['sobel', 'canny'],
                        help='Edge detection method (default: sobel)')
    
    parser.add_argument('--alpha', type=float, default=0.7,
                        help='RGB image weight (default: 0.7)')
    
    return parser.parse_args()

def display_available_methods():
    """Display available fusion methods"""
    print("\nAvailable fusion methods:")
    
    if process_basic:
        print("- basic      : Basic edge detection and alignment method")
    
    if process_superfusion:
        print("- superfusion: Advanced alignment and fusion method using SuperFusion library")
    
    if process_loftr:
        print("- loftr      : High-precision geometric alignment using LOFTR")
    
    if not any([process_basic, process_superfusion, process_loftr]):
        print("No available fusion methods! Please check if the modules were imported correctly.")
    
    print("")

def main():
    """Main function"""
    # Parse command line arguments
    args = parse_arguments()
    
    # Check if input files exist
    if not os.path.exists(args.rgb):
        print(f"Error: RGB video file does not exist: {args.rgb}")
        return
    
    if not os.path.exists(args.lwir):
        print(f"Error: LWIR video file does not exist: {args.lwir}")
        return
    
    # Display available methods
    display_available_methods()
    
    # Process the video based on the selected method
    if args.method == 'basic' and process_basic:
        print(f"Using basic method for fusion...")
        process_basic(args.rgb, args.lwir, args.output, 
                      edge_method=args.edge, alpha=args.alpha)
    
    elif args.method == 'superfusion' and process_superfusion:
        print(f"Using SuperFusion for fusion...")
        process_superfusion(args.rgb, args.lwir, args.output)
    
    elif args.method == 'loftr' and process_loftr:
        print(f"Using LOFTR for fusion...")
        process_loftr(args.rgb, args.lwir, args.output)
    
    else:
        print(f"Error: The selected method '{args.method}' is not available")
        display_available_methods()

def process_single_frame_demo(rgb_path, lwir_path, output_dir='output'):
    """
    Process a single frame demo
    
    Parameters:
        rgb_path: Path to RGB image
        lwir_path: Path to LWIR image
        output_dir: Output directory
    """
    # Ensure output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Read the images
    rgb_frame = cv2.imread(rgb_path)
    lwir_frame = cv2.imread(lwir_path)
    
    if rgb_frame is None or lwir_frame is None:
        print("Unable to read input images")
        return
    
    # Process using different methods
    if process_basic:
        from fusion_align import resize_rgb_to_lwir, fusion_rgb_lwir, enhance_edges
        
        # Basic method
        aligned_rgb_basic = resize_rgb_to_lwir(rgb_frame, lwir_frame, method='sobel')
        fused_basic = fusion_rgb_lwir(aligned_rgb_basic, lwir_frame)
        cv2.imwrite(os.path.join(output_dir, 'fused_basic.jpg'), fused_basic)
        
        # Enhance edges
        enhanced_rgb = enhance_edges(rgb_frame, method='sobel')
        enhanced_lwir = enhance_edges(lwir_frame, method='sobel')
        cv2.imwrite(os.path.join(output_dir, 'enhanced_rgb.jpg'), enhanced_rgb)
        cv2.imwrite(os.path.join(output_dir, 'enhanced_lwir.jpg'), enhanced_lwir)
    
    if process_superfusion:
        from superfusion import dynamic_align_with_superfusion
        
        # SuperFusion method
        _, fused_superfusion = dynamic_align_with_superfusion(rgb_frame, lwir_frame)
        cv2.imwrite(os.path.join(output_dir, 'fused_superfusion.jpg'), fused_superfusion)
    
    if process_loftr:
        from loftr_fusion import align_with_loftr
        
        # LOFTR method
        fused_loftr = align_with_loftr(rgb_frame, lwir_frame)
        cv2.imwrite(os.path.join(output_dir, 'fused_loftr.jpg'), fused_loftr)
    
    print(f"Single frame processing completed, results saved in: {output_dir}")

if __name__ == "__main__":
    main()
