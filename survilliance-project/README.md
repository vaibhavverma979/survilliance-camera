# Face Recognition Surveillance System

A high-precision face recognition system for surveillance video feeds using SCRFD detection, ArcFace recognition, and Milvus vector database.

## Features

- **SCRFD Face Detection**: Optimized for detecting small faces in CCTV footage
- **ArcFace Recognition**: 512-D embeddings using ResNet100 backbone
- **Milvus Vector Database**: Sub-millisecond search across millions of records
- **ONNX Runtime GPU**: Hardware-accelerated inference
- **Frame Skipping Optimization**: Processes every 3rd frame for efficiency
- **Real-time Visualization**: Red boxes for threats, green for unknown persons

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Face Recognition Models

**CRITICAL STEP**: You must manually download the Buffalo_L model pack from InsightFace.

1. Download from: https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
2. Extract the ZIP file
3. Place the `buffalo_l` folder in the project root:

```
surveillance/
├── models/
│   └── buffalo_l/
│       ├── det_10g.onnx
│       ├── w600k_r50.onnx
│       └── ...
```

### 3. Start Milvus Database

Using Docker (recommended):

```bash
# Download docker-compose file
curl -L https://github.com/milvus-io/milvus/releases/download/v2.3.0/milvus-standalone-docker-compose.yml -o docker-compose.yml

# Start Milvus
docker-compose up -d
```

## Usage

### 1. Populate the Criminal Database

```bash
python setup_database.py
```

Enter criminal IDs, names, and image paths when prompted.

### 2. Run the Surveillance System

```bash
python main.py
```

Press 'q' to quit, 's' to save screenshot.

## Configuration

Edit `configs/config.py` to customize:

- **Similarity threshold**: Adjust matching sensitivity (default: 0.6)
- **Video source**: Webcam (0) or RTSP URL
- **Frame skip**: Process every Nth frame (default: 3)
- **Milvus settings**: Host, port, index type

## Project Structure

```
surveillance/
├── configs/
│   └── config.py           # All configuration settings
├── core/
│   └── face_engine.py      # SCRFD + ArcFace implementation
├── database/
│   └── milvus_client.py    # Vector database operations
├── utils/
│   └── visualizer.py       # Bounding boxes and labels
├── main.py                 # Entry point
├── setup_database.py       # Database population script
└── requirements.txt        # Python dependencies
```

## Why This Stack?

- **SCRFD**: Specifically designed for tiny faces in wide-angle CCTV footage
- **ArcFace (ResNet100)**: Angular Margin Loss provides superior face separation
- **Milvus**: Searches 1M+ records in <50ms vs 10+ seconds with SQL databases

## License

For educational and research purposes.
