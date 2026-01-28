import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
from qdrant_client import QdrantClient
import init_qdrant

MODEL_PATH = "/models/butterfly_model_finetuned.pth"
DATA_DIR = "/data"
QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
COLLECTION_NAME = "butterflies"

st.set_page_config(page_title="Butterfly", layout="wide")


@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)

    if os.path.exists(MODEL_PATH):
        state_dict = torch.load(MODEL_PATH, map_location="cpu")
        model.load_state_dict(state_dict)

    model.fc = nn.Identity()
    model.eval()
    return model


def get_client():
    return QdrantClient(host=QDRANT_HOST, port=6333)


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

try:
    model = load_model()
    client = get_client()
    st.sidebar.success("Model & DB Connected")
except Exception as e:
    st.error(f"System Error: {e}")
    st.stop()

st.title("Classifier")

if st.sidebar.button("Initialize Database"):
    with st.spinner("Indexing images..."):
        try:
            msg = init_qdrant.init_db()
            st.success(msg)
        except Exception as e:
            st.error(f"Failed: {e}")

uploaded = st.file_uploader("Upload Image", type=["jpg", "png"])

if uploaded:
    image = Image.open(uploaded).convert('RGB')

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Query", use_container_width=True)

    img_t = transform(image).unsqueeze(0)
    with torch.no_grad():
        vector = model(img_t).flatten().numpy().tolist()

    try:
        results = client.search(
            collection_name=COLLECTION_NAME,
            query_vector=vector,
            limit=5
        )

        with col2:
            st.subheader("Top-5:")
            cols = st.columns(5)
            for i, hit in enumerate(results):
                payload = hit.payload

                clean_path = payload["path"].replace("dataset/", "").replace("dataset\\", "").replace("dataset_final/",
                                                                                                      "")
                full_path = os.path.join(DATA_DIR, clean_path)

                with cols[i]:
                    try:
                        res_img = Image.open(full_path)
                        st.image(res_img, caption=f"{payload['class_name']}\n{hit.score:.2f}", use_container_width=True)
                    except Exception as e:

                        st.error(f"Не нашел: {full_path}")
    except Exception as e:
        st.error(f"Database Error: {e}")
