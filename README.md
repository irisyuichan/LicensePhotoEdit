# License Photo Processing Script

A Python script for processing license/passport photos with automatic face detection, background removal, and professional styling.

## Features

- Automatic face detection and centering
- Background removal and replacement with white background
- Professional photo styling (brightness, contrast, saturation adjustments)
- Maintains natural skin tones and hair details
- Batch processing support

## Requirements

Install the required Python packages:

```bash
pip install -r requirements-photo.txt
```

## Usage

### Command Line

Process a single photo:

```bash
python scripts/process_photo.py input_photo.jpg output_photo.jpg
```

### Quick Process Script

For easy processing with default settings:

```bash
./scripts/quick_photo_process.sh input_photo.jpg
```

This will create a processed version with "_processed" appended to the filename.

## Options

The script automatically:
- Detects and centers the face
- Removes the background
- Applies professional photo adjustments
- Outputs a high-quality JPEG

## License

MIT License