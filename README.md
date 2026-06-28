# YOLOv12 for LLM-Assisted Robotic Feeding and Dietary Feedback

A real-time food detection and dietary feedback system developed as part of a Undergraduate Research Opportunities Programme (UROP) project at the National University of Singapore (NUS), College of Design and Engineering.

The system helps elderly users with upper-limb motor impairments eat more independently. A camera captures their meal tray, a YOLOv12s model identifies the food items in real time, a robotic arm is directed to the target food, and a RAG-powered chatbot provides personalised nutritional feedback — all running locally on edge hardware.

---

## Project Context

Singapore's rapidly ageing population creates growing demand for assistive technologies that preserve mealtime independence and dignity. This project integrates computer vision, a large language model, and robotic arm control into a single platform focused on the Caifan (Singaporean mixed-rice) meal format.

The system was developed and evaluated on an **NVIDIA Jetson Orin Nano Super** to demonstrate feasibility on affordable, low-power edge hardware.

---

## Repository Contents

| File | Description |
|------|-------------|
| `yolo_bot.py` | Main Streamlit application — camera input, YOLOv12s inference, arm targeting, and RAG chatbot UI |
| `rag_engine.py` | FAISS vector index builder and semantic retrieval engine |
| `nutrition_kb.json` | Nutrition knowledge base covering Caifan food items (calories, dietary notes, warnings) |
| `UROP_updated.ipynb` | Google Colab notebook for YOLOv12s training and evaluation on the Caifan dataset |

---

## System Architecture

```
Camera Input
     │
     ▼
YOLOv12s Inference (best.pt)
     │
     ├──► Centroid Extraction ──► arm_target.json ──► Robotic Arm (SO ARM 101x)
     │
     └──► Detected Food Labels
               │
               ▼
         RAG Pipeline
         ┌──────────────────────────────┐
         │ Query → FAISS (all-MiniLM)   │
         │ → Retrieved KB chunks        │
         │ → Prompt → Ollama gemma2:2b  │
         └──────────────────────────────┘
               │
               ▼
         Streamlit Chatbot UI
```

---

## Detection Model

- **Architecture:** YOLOv12s
- **Dataset:** Caifan (Singaporean mixed-rice) — 5 classes: `Egg`, `Meat`, `Rice`, `Tofu`, `Vegetable`
- **Training:** Google Colab (GPU), exported as `best.pt`
- **Confidence threshold:** 0.45 (applied at inference time in `yolo_bot.py`)
- **Deployment:** NVIDIA Jetson Orin Nano Super

---

## RAG Dietary Chatbot

The chatbot follows a two-stage RAG pipeline:

1. **Indexing** (`rag_engine.py`): Each entry in `nutrition_kb.json` is converted to a natural-language chunk and embedded with `all-MiniLM-L6-v2` (sentence-transformers). Embeddings are stored in a flat L2 FAISS index at startup.

2. **Retrieval & Generation** (`yolo_bot.py`): For both the initial meal evaluation and follow-up questions, the top-*k* most semantically relevant chunks are retrieved and injected into a prompt sent to **Ollama** running `gemma2:2b` locally. No data leaves the device.

Supported dietary profiles: General, Diabetic, High Protein, Low Sodium, Vegan.

---

## Setup & Running

### Prerequisites

- NVIDIA Jetson Orin Nano Super (or any Linux machine with Python 3.10+)
- [Ollama](https://ollama.com) installed and `gemma2:2b` pulled
- Docker (optional, recommended for deployment)

### Install dependencies

```bash
pip install ultralytics streamlit faiss-cpu sentence-transformers opencv-python-headless requests numpy
```

### Pull the LLM

```bash
ollama pull gemma2:2b
```

Ollama is configured to start automatically as a system service on the Jetson. Do **not** run `ollama serve` manually if it is already running as a service.

### Run the app

```bash
streamlit run yolo_bot.py
```

The app will be accessible at `http://localhost:8501`.

### Docker deployment (with host networking for Ollama access)

```bash
sudo docker run -it \
  --ipc=host \
  --runtime=nvidia \
  --privileged \
  --network=host \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$(pwd)/trained_model:/usr/src/app" \
  --device /dev/video0:/dev/video0 \
  -w /usr/src/app \
  caifan:v1 /bin/bash
```

The `--network=host` flag is required so the container can reach the Ollama service on the host at `http://localhost:11434`.

---

## Usage

1. Open the Streamlit UI in a browser.
2. Select your **dietary requirement** from the sidebar.
3. Use the **camera input** to photograph your meal tray.
4. The model will annotate detected food items and display bounding boxes.
5. Select a food item from the dropdown and click **"Point at food!"** to send the centroid coordinates to the robotic arm.
6. The **Nutri-Chat Assistant** will automatically generate a personalised meal evaluation. Ask follow-up questions in the chat input.

---

## Known Limitations

- Training curves were not saved due to Google Colab runtime disconnection during training.
- The robotic arm integration (`run_arm.py`) must be running separately on the Jetson host.
- The arm_target.json interface is a simple file-based IPC mechanism and is not thread-safe under concurrent writes.
- The system is scoped to the five Caifan food classes; generalisation to other cuisines requires retraining.

---

## Acknowledgements

Developed under the supervision of **Professor Lim Li Hong Idris**, NUS Department of Electrical Engineering. Robotic arm path planning and control (LeRobot SO ARM 101x) implemented by teammates Mei Ziyan and Zhang Yuke.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
