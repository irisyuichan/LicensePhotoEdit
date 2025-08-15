#!/bin/bash
# Quick Photo Processing Script
# Simplifies photo processing for license/ID photos

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Default values
DEFAULT_WIDTH=240
DEFAULT_HEIGHT=320
DEFAULT_QUALITY=95
DEFAULT_HEAD_RATIO=0.7
DEFAULT_BG_COLOR="197 195 191"  # Light gray background (matches sample)

# Function to print colored output
print_color() {
    echo -e "${2}${1}${NC}"
}

# Function to check if Python dependencies are installed
check_dependencies() {
    python3 -c "import PIL" 2>/dev/null || {
        print_color "Warning: Pillow not installed" "$YELLOW"
        print_color "Installing required dependencies..." "$YELLOW"
        pip3 install Pillow opencv-python numpy
    }
    
    python3 -c "import cv2" 2>/dev/null || {
        print_color "Warning: OpenCV not installed" "$YELLOW"
        pip3 install opencv-python
    }
    
    # Check for optional rembg
    python3 -c "import rembg" 2>/dev/null || {
        print_color "Note: rembg not installed (optional but recommended for better background removal)" "$YELLOW"
        echo "To install: pip3 install rembg"
    }
    
    # Check for mediapipe
    python3 -c "import mediapipe" 2>/dev/null || {
        print_color "Note: mediapipe not installed (optional but recommended for better face detection)" "$YELLOW"
        echo "To install: pip3 install mediapipe"
    }
}

# Function to show usage
usage() {
    cat << EOF
Usage: $0 <input_image> [output_image] [options]

Process a photo for license/ID requirements with automatic:
- Background removal and color replacement
- Head size adjustment (face detection)
- Lighting adjustment  
- Beautification
- Resizing to 240x320px JPEG (portrait orientation)

Arguments:
    input_image     Path to the input image
    output_image    Path for output (optional, defaults to input_processed.jpg)

Options:
    -w, --width         Target width (default: $DEFAULT_WIDTH)
    -h, --height        Target height (default: $DEFAULT_HEIGHT)
    -q, --quality       JPEG quality 1-100 (default: $DEFAULT_QUALITY)
    --head-ratio        Head to image height ratio 0.5-0.9 (default: $DEFAULT_HEAD_RATIO)
    --bg-color R G B    Background color as RGB values (default: $DEFAULT_BG_COLOR)
    --no-bg             Skip background removal
    --no-head-adjust    Skip head size adjustment
    --no-light          Skip lighting adjustment
    --no-beauty         Skip beautification
    --help              Show this help message

Examples:
    # Basic usage (all features enabled, light gray background)
    $0 photo.jpg
    
    # Custom output path
    $0 photo.jpg id_photo.jpg
    
    # Custom size
    $0 photo.jpg -w 400 -h 300
    
    # Blue background for passport photos
    $0 photo.jpg --bg-color 135 206 235
    
    # White background
    $0 photo.jpg --bg-color 255 255 255
    
    # Adjust head size ratio
    $0 photo.jpg --head-ratio 0.75
    
    # Skip background removal
    $0 photo.jpg --no-bg

EOF
}

# Parse arguments
if [ $# -eq 0 ] || [ "$1" = "--help" ]; then
    usage
    exit 0
fi

INPUT_FILE="$1"
shift

# Check if input file exists
if [ ! -f "$INPUT_FILE" ]; then
    print_color "Error: Input file '$INPUT_FILE' not found" "$RED"
    exit 1
fi

# Determine output file
if [ $# -gt 0 ] && [[ ! "$1" =~ ^- ]]; then
    OUTPUT_FILE="$1"
    shift
else
    # Generate output filename
    DIR=$(dirname "$INPUT_FILE")
    BASENAME=$(basename "$INPUT_FILE" | sed 's/\.[^.]*$//')
    OUTPUT_FILE="${DIR}/${BASENAME}_processed.jpg"
fi

# Build Python command
PYTHON_ARGS="'$INPUT_FILE' '$OUTPUT_FILE'"

# Parse options
while [ $# -gt 0 ]; do
    case "$1" in
        -w|--width)
            PYTHON_ARGS="$PYTHON_ARGS --width $2"
            shift 2
            ;;
        -h|--height)
            PYTHON_ARGS="$PYTHON_ARGS --height $2"
            shift 2
            ;;
        -q|--quality)
            PYTHON_ARGS="$PYTHON_ARGS --quality $2"
            shift 2
            ;;
        --no-bg)
            PYTHON_ARGS="$PYTHON_ARGS --no-bg-removal"
            shift
            ;;
        --no-light)
            PYTHON_ARGS="$PYTHON_ARGS --no-lighting"
            shift
            ;;
        --no-beauty)
            PYTHON_ARGS="$PYTHON_ARGS --no-beauty"
            shift
            ;;
        --no-head-adjust)
            PYTHON_ARGS="$PYTHON_ARGS --no-head-adjust"
            shift
            ;;
        --head-ratio)
            PYTHON_ARGS="$PYTHON_ARGS --head-ratio $2"
            shift 2
            ;;
        --bg-color)
            PYTHON_ARGS="$PYTHON_ARGS --bg-color $2 $3 $4"
            shift 4
            ;;
        *)
            print_color "Unknown option: $1" "$RED"
            usage
            exit 1
            ;;
    esac
done

# Check dependencies
print_color "Checking dependencies..." "$GREEN"
check_dependencies

# Process the photo
print_color "\nProcessing photo..." "$GREEN"
print_color "Input: $INPUT_FILE" "$NC"
print_color "Output: $OUTPUT_FILE" "$NC"

# Find the script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PYTHON_SCRIPT="${SCRIPT_DIR}/process_photo.py"

# Check if Python script exists
if [ ! -f "$PYTHON_SCRIPT" ]; then
    print_color "Error: Python script not found at $PYTHON_SCRIPT" "$RED"
    exit 1
fi

# Run the Python script
eval python3 "$PYTHON_SCRIPT" $PYTHON_ARGS

# Check if output was created
if [ -f "$OUTPUT_FILE" ]; then
    print_color "\n✅ Photo processed successfully!" "$GREEN"
    print_color "Output saved to: $OUTPUT_FILE" "$NC"
    
    # Show file size comparison
    INPUT_SIZE=$(du -h "$INPUT_FILE" | cut -f1)
    OUTPUT_SIZE=$(du -h "$OUTPUT_FILE" | cut -f1)
    print_color "File sizes: $INPUT_SIZE → $OUTPUT_SIZE" "$NC"
else
    print_color "\n❌ Processing failed" "$RED"
    exit 1
fi