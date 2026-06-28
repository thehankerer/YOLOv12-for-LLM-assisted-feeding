import json
import requests
import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from rag_engine import NutritionRAG

# ── Ollama config ─────────────────────────────────────────────────────────────
# Ollama runs on the Jetson host; accessible via host network from inside Docker
OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma2:2b"

ARM_TARGET_FILE = "/usr/src/app/arm_target.json"


def ollama_generate(prompt: str) -> str:
    """Send a prompt to the Ollama server and return the response text."""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["response"]
    except requests.exceptions.ConnectionError:
        return (
            "⚠️ Could not reach Ollama. "
            "Make sure `ollama serve` is running on the Jetson host."
        )
    except Exception as e:
        return f"⚠️ Ollama error: {e}"


def write_arm_target(food_name, cx, cy):
    with open(ARM_TARGET_FILE, "w") as f:
        json.dump({"food": food_name, "cx": cx, "cy": cy, "done": False}, f)


@st.cache_resource
def load_rag():
    """Build the FAISS index once and cache it for the session."""
    return NutritionRAG()


@st.cache_resource
def load_model():
    return YOLO("best.pt")


def get_nutritional_advice(detected_items: list[str], user_diet: str, rag: NutritionRAG) -> str:
    """
    RAG pipeline for initial meal evaluation:
      1. Build a natural-language query from detected items and user diet.
      2. Retrieve the top-k most semantically relevant KB chunks via FAISS.
      3. Inject retrieved context into the Ollama prompt and generate advice.
    """
    query = (
        f"Nutritional evaluation of a {user_diet} meal containing: "
        f"{', '.join(set(detected_items))}."
    )
    retrieved = rag.retrieve(query, k=min(len(set(detected_items)), 5))

    context = "\n".join(
        f"- {chunk['food']}: {chunk['text']}"
        for chunk in retrieved
    )

    prompt = f"""You are an expert Singaporean Nutritionist.
The user has a '{user_diet}' dietary requirement.
The camera detected these items on their Cai Fan plate: {', '.join(detected_items)}.

Retrieved nutritional context (from knowledge base):
{context}

Based on the user's diet and the retrieved nutritional information, provide a concise,
3-sentence evaluation of this meal and one specific piece of advice for their next meal.
Keep your response friendly and practical."""

    return ollama_generate(prompt)


def get_followup_response(
    user_question: str,
    detected_items: list[str],
    user_diet: str,
    rag: NutritionRAG,
) -> str:
    """
    RAG pipeline for follow-up chat:
      Retrieves context relevant to the user's specific question rather than
      just their detected items, enabling semantic follow-up queries.
    """
    retrieved = rag.retrieve(user_question, k=3)

    context = "\n".join(
        f"- {chunk['food']}: {chunk['text']}"
        for chunk in retrieved
    )

    prompt = f"""You are an expert Singaporean Nutritionist in an ongoing conversation.
The user is eating: {', '.join(set(detected_items))} and follows a {user_diet} diet.

Retrieved nutritional context relevant to their question:
{context}

User question: {user_question}

Answer helpfully and conversationally in 2-3 sentences, grounding your response in the retrieved context."""

    return ollama_generate(prompt)


def get_target_info(results, target_class, model):
    boxes = results[0].boxes
    best_conf, best_cx, best_cy = -1, None, None
    for box, cls, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
        if model.names[int(cls)] == target_class and conf > best_conf:
            best_conf = conf
            x1, y1, x2, y2 = box.tolist()
            best_cx = int((x1 + x2) / 2)
            best_cy = int((y1 + y2) / 2)
    return best_cx, best_cy


# ── UI ────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Cai Fan Nutri-Bot", layout="wide")
st.title("🍱 Cai Fan Nutritional Assistant")

st.sidebar.header("User Settings")
diet = st.sidebar.selectbox(
    "Your Dietary Requirement",
    ["General", "Diabetic", "High Protein", "Low Sodium", "Vegan"]
)

model = load_model()
rag   = load_rag()

# ── Camera & detection ────────────────────────────────────────────────────────
img_file = st.camera_input("Snap your Cai Fan plate")

detections = []
results    = None

if img_file:
    file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
    frame      = cv2.imdecode(file_bytes, 1)
    frame      = cv2.rotate(frame, cv2.ROTATE_180)
    results    = model(frame)
    annotated_frame_rgb = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)
    st.image(annotated_frame_rgb, caption="Processed Image", use_container_width=True)

    confidences = results[0].boxes.conf.tolist()
    classes     = results[0].boxes.cls.tolist()
    detections  = [
        model.names[int(c)] for c, conf in zip(classes, confidences)
        if conf >= 0.45
    ]

    if detections:
        st.success(f"Detected: {', '.join(set(detections))}")
    else:
        st.warning("No food items detected. Try another angle!")

# ── Arm control ───────────────────────────────────────────────────────────────
if img_file and detections and results is not None:
    st.divider()
    st.subheader("🦾 Arm Control")
    st.caption("Make sure `run_arm.py` is running in a separate terminal on the Jetson.")

    target  = st.selectbox("Select food for arm to point at:", list(set(detections)))
    cx, cy  = get_target_info(results, target, model)

    if cx is not None:
        st.info(f"🎯 **{target}** detected at pixel ({cx}, {cy})")

        if st.button("🦾 Point at food!", use_container_width=True):
            write_arm_target(target, cx, cy)
            st.success(
                f"✅ Target sent to arm: **{target}** at ({cx}, {cy})\n\n"
                f"Watch the `run_arm.py` terminal. Press Ctrl+C there to return home."
            )

# ── RAG Chatbot ───────────────────────────────────────────────────────────────
st.divider()
st.subheader("💬 Nutri-Chat Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

if detections and not st.session_state.messages:
    with st.spinner("Generating nutritional feedback..."):
        initial_advice = get_nutritional_advice(detections, diet, rag)
        st.session_state.messages.append({"role": "assistant", "content": initial_advice})

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask about your meal..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response_text = get_followup_response(prompt, detections, diet, rag)
            st.markdown(response_text)
            st.session_state.messages.append({"role": "assistant", "content": response_text})
