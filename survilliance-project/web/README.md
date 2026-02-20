# Criminal Photo Upload Portal

A modern, premium web interface for uploading criminal photos to the Face Recognition Surveillance System.

## Features

✨ **Modern UI/UX**
- Beautiful gradient design with glassmorphism effects
- Smooth animations and micro-interactions
- Fully responsive layout

📸 **Photo Upload**
- Drag & drop file upload
- Click to browse files
- Image preview with file information
- Supported formats: JPG, JPEG, PNG (max 10MB)

📝 **Criminal Details Form**
- Criminal ID (required)
- Full Name (required)
- Age, Gender (optional)
- Crimes/Charges
- Additional notes

🔒 **Backend Integration**
- Automatic face detection
- Face embedding extraction using InsightFace
- Storage in Milvus vector database
- RESTful API with Flask

## Quick Start

### 1. Start the Backend Server

```bash
# Install dependencies (if not already installed)
pip install flask flask-cors

# Start the web server
python web_server.py
```

The API server will start on `http://localhost:5000`

### 2. Open the Frontend

Open the web interface in your browser:
```
file:///c:/Users/akash/OneDrive/Documents/Desktop/survilliance/web/index.html
```

Or use a local web server:
```bash
# Using Python's built-in server
cd web
python -m http.server 8080
```

Then visit: `http://localhost:8080`

### 3. Upload Criminal Photo

1. **Drop or select a photo** - Drag & drop or click to browse
2. **Preview the image** - Verify the photo is clear
3. **Fill in details** - Enter criminal information
4. **Submit** - Click "Submit to Database"

The system will:
- Detect the face in the photo
- Extract facial embeddings
- Store in the Milvus database
- Save photo and metadata to `database/criminals/`

## API Endpoints

### Health Check
```
GET /api/health
```

### Upload Criminal
```
POST /api/upload_criminal
Content-Type: multipart/form-data

Form fields:
- photo (file): Image file
- criminal_id (string): Unique criminal ID
- full_name (string): Full name
- age (string): Age (optional)
- gender (string): Gender (optional)
- crimes (string): Crimes/charges (optional)
- notes (string): Additional notes (optional)
```

### List Criminals
```
GET /api/criminals
```

## File Structure

```
web/
├── index.html      # Main HTML structure
├── styles.css      # Premium CSS styling
└── script.js       # Frontend logic

web_server.py       # Flask API server
```

## Requirements

- Python 3.8+
- Flask
- Flask-CORS
- OpenCV (cv2)
- InsightFace
- Milvus (running)

## Notes

- **Single Face Only**: Photos must contain exactly one face
- **Clear Images**: Use high-quality, well-lit photos for best results
- **Database Running**: Ensure Milvus database is running before uploading
- **CORS Enabled**: Frontend can communicate with backend via CORS

## Troubleshooting

**"No face detected"**
- Ensure the photo has a clear, visible face
- Try better lighting or angle
- Photo should show the full face

**"Multiple faces detected"**
- Upload a photo with only one person
- Crop the image to show only the criminal

**"Server error"**
- Check if `web_server.py` is running
- Verify Milvus database is active
- Check console logs for details

## Integration with Surveillance System

Once uploaded, criminal records will automatically be:
- Added to the Milvus vector database
- Available for real-time matching in `main.py`
- Searchable via face similarity

Run the surveillance system to detect uploaded criminals:
```bash
python main.py
```

---

Built with modern web technologies and premium design aesthetics.
