# 🌿 Plant Disease Detection

A web application that uses a **Vision Transformer (ViT-B/16)** deep learning model to classify plant leaf images as **Healthy**, **Rust**, or **Powdery** mildew.

## Tech Stack

- **Backend**: Python · FastAPI · PyTorch · TorchVision
- **Frontend**: Vanilla HTML / CSS / JavaScript
- **Model**: ViT-B/16 (fine-tuned on a custom 3-class dataset)

## Project Structure

```
├── backend/
│   ├── main.py              # FastAPI inference server
│   ├── train.py             # ViT training script
│   └── requirements.txt     # Python dependencies
├── frontend/
│   └── index.html           # Web UI
├── .gitignore
└── README.md
```

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r backend/requirements.txt
```

### 3. Prepare the dataset

Place your training images in a `dataset/` directory with the following structure:

```
dataset/
├── Healthy/
│   ├── img001.jpg
│   └── ...
├── Powdery/
│   ├── img001.jpg
│   └── ...
└── Rust/
    ├── img001.jpg
    └── ...
```

## Training

Run the training script from the **project root**:

```bash
python backend/train.py
```

This will:
- Fine-tune a ViT-B/16 model on your dataset
- Save `backend/model.pth` (model weights)
- Save `backend/classes.json` (class label order)

## Running the API Server

Start the FastAPI server from the `backend/` directory:

```bash
cd backend
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.  
Interactive docs are at `http://127.0.0.1:8000/docs`.

## Using the Frontend

Open `frontend/index.html` in your browser (or serve via VS Code Live Server on port 5500).

1. Click the file input to select a plant leaf image
2. Click **Predict**
3. View the disease prediction and confidence score

## API Endpoints

| Method | Path       | Description                     |
|--------|------------|---------------------------------|
| GET    | `/`        | Health check                    |
| POST   | `/predict` | Upload image → get prediction   |

## License

This project is for educational purposes.
