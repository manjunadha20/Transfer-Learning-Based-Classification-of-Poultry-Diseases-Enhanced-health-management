# PoultryDetect — Transfer Learning-Based Poultry Disease Classification

An upgraded, responsive Flask web application that uses Transfer Learning (**MobileNetV2**, `poultry_disease_model.h5`) to classify poultry and fecal sample images into four health categories for early detection and improved flock management.

## Supported Classifications
- **Coccidiosis** — Parasitic intestinal infection (Moderate–High severity)
- **Healthy** — No visible disease detected (Normal)
- **Newcastle** — Acute viral respiratory & neurological disease (Critical severity)
- **Salmonella** — Bacterial intestinal & systemic infection (High severity)

## Key Features
- **Modern Diagnostic Workspace**: Drag-and-drop image upload, live preview with zoom modal, animated scanning overlay, and one-click testing using existing sample images in `static/uploads/`.
- **Full Probability Breakdown**: Animated SVG confidence gauge and sorted probability bars across all four classes alongside inference timing.
- **Veterinary Reference & Guidance**: Immediate containment actions, symptoms, prevention checklists, and a searchable/filterable Disease Guide (`/diseases`).
- **Local Scan History**: Searchable, filterable, deletable prediction log persisted locally in `instance/scan_history.json` (no external database required).
- **Working Contact Page**: Client- and server-validated contact form storing submissions locally in `instance/contact_messages.json`.
- **Export & Print**: Download diagnostic results as JSON or print a clean report view (`@media print`).
- **Production Hardening**: Environment-driven configuration, file extension & Pillow integrity validation, 10 MB upload limit, security headers, custom 404/500 pages, thread-safe lazy model loading, and no leaked stack traces.

## Project Structure
```text
├── app.py                     # Upgraded Flask backend, routes & JSON REST APIs
├── disease_data.py            # Structured reference catalog for the 4 classes
├── model.py                   # Optional PyTorch ResNet-18 training script
├── poultry_disease_model.h5   # Pre-trained Keras MobileNetV2 model (preserved)
├── requirements.txt           # Python dependencies
├── .env.example               # Environment configuration template
├── .gitignore
├── static/
│   ├── assets/
│   │   ├── style.css          # Modern responsive design system & animations
│   │   └── app.js             # Drag-and-drop, async API, charts, filters & UX
│   └── uploads/               # Preserved sample images, logo & background
├── templates/
│   ├── base.html              # Shared navbar, mobile drawer, modal & footer
│   ├── index.html             # Hero, classifier workspace & scan history
│   ├── diseases.html          # Searchable Disease Guide
│   ├── about.html             # Architecture, pipeline & project team info
│   ├── contact.html           # Validated contact form
│   ├── 404.html               # Custom Not Found page
│   └── 500.html               # Custom Server Error page
├── tests/
│   └── test_app.py            # Automated unittest suite
├── documents/                 # Original project reports (preserved)
└── Video Demo/                # Original demo video archive (preserved)
```

## Installation & Setup
```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Optional: configure environment variables
cp .env.example .env
```

## Running the Application
```bash
# Development (safe defaults; set FLASK_DEBUG=true in .env if needed)
python app.py

# Production (Gunicorn)
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```
Open `http://127.0.0.1:5000` in your browser.

## REST API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Service status, model readiness, classes, and input specs |
| `GET` | `/api/diseases` | Structured reference catalog for all 4 classes |
| `GET` | `/api/samples` | Lists existing sample images in `static/uploads/` |
| `POST` | `/api/predict` | Run prediction on uploaded `file` or `sample_file` |
| `GET` | `/api/history` | Retrieve scan history (supports `?q=` and `?class=`) |
| `DELETE` | `/api/history/<id>` | Delete a single scan history entry |
| `POST` | `/api/history/clear` | Clear all scan history entries |
| `POST` | `/api/contact` | Submit and validate a contact message |

## Running Tests
```bash
python -m unittest discover -s tests -v
```

## Advisory Note
Predictions are intended for early screening and educational support only. Always confirm suspected infections with a qualified poultry veterinarian before starting treatment.
