# Dynamic Fusion Tool for RGB and LWIR Images

A real-time image fusion tool designed for drones that combines RGB (visible light) and LWIR (Long Wave Infrared) images with dynamic alignment and multiple fusion algorithms during flight operations.

## 🎯 Applications & Use Cases

### 🚁 Drone Surveillance & Reconnaissance
- **Border Patrol**: Combine visual details with thermal target detection for comprehensive monitoring
- **Search and Rescue**: Rapidly locate people or vessels using thermal signatures on water surfaces
- **Wildfire Monitoring**: Real-time tracking of fire hotspots and smoke dispersion patterns
- **Wildlife Research**: Monitor animal behavior and population without disturbing natural habitats

### 🛡️ Security & Law Enforcement
- **Night Operations**: Identify intruders in complete darkness environments
- **Crowd Monitoring**: Simultaneously track crowd density and detect temperature anomalies
- **Counter-Terrorism**: Identify concealed targets in urban environments
- **Critical Infrastructure Protection**: Monitor facilities for unauthorized access and equipment overheating

### 🏭 Industrial Applications
- **Power Line Inspection**: Detect electrical faults and overheating components from aerial view
- **Solar Panel Maintenance**: Identify defective panels through thermal analysis
- **Oil & Gas Pipeline Monitoring**: Detect leaks and structural integrity issues
- **Building Inspection**: Assess energy efficiency and detect insulation problems

### 🌡️ Environmental Monitoring
- **Climate Research**: Study temperature variations and environmental changes
- **Agricultural Monitoring**: Assess crop health and irrigation efficiency
- **Urban Heat Island Analysis**: Monitor city temperature patterns for urban planning
- **Disaster Assessment**: Evaluate damage extent after natural disasters

## ✨ Key Features

- **Dynamic Image Alignment**: Automatically aligns RGB and LWIR images through advanced edge detection and feature matching
- **Multiple Fusion Methods**: Choose from Basic, SuperFusion, and LOFTR algorithms based on your needs
- **Edge Detection Options**: Supports both Sobel and Canny edge detectors
- **Automatic Size Adjustment**: Intelligently resizes RGB images to match LWIR dimensions
- **Distance-Adaptive Fusion**: Dynamically adjusts fusion parameters based on drone altitude changes
- **Real-Time Processing**: Optimized for live video processing during flight operations

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/yourusername/rgb-lwir-fusion
cd rgb-lwir-fusion
pip install -r requirements.txt
```

### Optional Dependencies

For enhanced functionality, install these optional packages:

```bash
# For SuperFusion method (recommended)
pip install superfusion

# For LOFTR method (requires PyTorch)
pip install torch kornia
```

### Basic Usage

```bash
# Using SuperFusion (recommended for best results)
python main.py --rgb RGB.mp4 --lwir LWIR.mp4 --method superfusion

# Using basic OpenCV method
python main.py --rgb RGB.mp4 --lwir LWIR.mp4 --method basic --edge sobel

# Using LOFTR for complex scenes
python main.py --rgb RGB.mp4 --lwir LWIR.mp4 --method loftr
```

## 📋 Command Line Parameters

| Parameter | Description | Default | Options |
|-----------|-------------|---------|---------|
| `--rgb` | Path to RGB video file | `RGB.mp4` | Any video file |
| `--lwir` | Path to LWIR video file | `LWIR.mp4` | Any video file |
| `--output` | Output video save path | `fusion_output.avi` | Any video path |
| `--method` | Fusion algorithm | `superfusion` | `basic`, `superfusion`, `loftr` |
| `--edge` | Edge detection method | `sobel` | `sobel`, `canny` |
| `--alpha` | RGB image weight (0.0-1.0) | `0.7` | Float value |

## 🔧 Fusion Methods Comparison

### Basic Method
- **Best for**: Simple scenes with clear features
- **Pros**: Fast processing, low resource requirements
- **Cons**: Limited accuracy in complex environments
- **Usage**: `--method basic --edge sobel`

### SuperFusion ⭐ (Recommended)
- **Best for**: Most general applications
- **Pros**: Excellent balance of speed and quality, built-in feature extraction
- **Cons**: Requires additional dependency
- **Usage**: `--method superfusion`

### LOFTR
- **Best for**: Complex scenes with challenging lighting conditions
- **Pros**: Highest precision geometric alignment
- **Cons**: Slower processing, requires PyTorch
- **Usage**: `--method loftr`

## 💻 Programmatic Usage

### Single Frame Processing

```python
from main import process_single_frame_demo

# Process individual images
process_single_frame_demo('rgb_sample.jpg', 'lwir_sample.jpg')
```

### Custom Integration

```python
import cv2
from fusion_align import BasicFusion
from superfusion import SuperFusion

# Initialize fusion processor
fusion = SuperFusion()

# Process frame pair
rgb_frame = cv2.imread('rgb.jpg')
lwir_frame = cv2.imread('lwir.jpg')
fused_result = fusion.process(rgb_frame, lwir_frame)
```

## 📁 Project Structure

```
├── main.py              # Main program and CLI interface
├── fusion_align.py      # Basic fusion implementation
├── superfusion.py       # SuperFusion library integration
├── loftr_fusion.py      # LOFTR implementation
├── requirements.txt     # Core dependencies
└── README.md           # This file
```

## ⚙️ Technical Specifications

- **RGB Input Resolution**: 1920×1080 pixels
- **LWIR Input Resolution**: 640×512 pixels
- **Output Format**: AVI video with customizable codec
- **Processing**: Real-time capability with GPU acceleration support
- **Alignment Accuracy**: Sub-pixel precision with LOFTR method

## 🔧 Troubleshooting

### Common Issues

**Video files not found**
```bash
# Check file paths and ensure videos exist
ls -la *.mp4
```

**Out of memory errors**
```bash
# Reduce processing resolution or use basic method
python main.py --method basic --alpha 0.5
```

**Slow processing**
```bash
# Use basic method for faster processing
python main.py --method basic --edge sobel
```

## 📈 Performance Benchmarks

| Method | Processing Speed | Alignment Accuracy | Resource Usage |
|--------|------------------|-------------------|----------------|
| Basic | ~30 FPS | Good | Low |
| SuperFusion | ~20 FPS | Excellent | Medium |
| LOFTR | ~10 FPS | Outstanding | High |

## 🤝 Contributing

We welcome contributions! Please feel free to:

- Report bugs through [GitHub Issues](https://github.com/yourusername/rgb-lwir-fusion/issues)
- Suggest features via [GitHub Discussions](https://github.com/yourusername/rgb-lwir-fusion/discussions)
- Submit pull requests for improvements

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- OpenCV community for computer vision algorithms
- SuperFusion library developers
- LOFTR research team for the transformer-based matching approach

## 📞 Support

- **Bug Reports**: [GitHub Issues](https://github.com/yourusername/rgb-lwir-fusion/issues)
- **Feature Requests**: [GitHub Discussions](https://github.com/yourusername/rgb-lwir-fusion/discussions)
- **Documentation**: [Project Wiki](https://github.com/yourusername/rgb-lwir-fusion/wiki)