import torch
import os
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = os.getenv("QDRANT_PORT", 6333)
VECTORS_PATH = "/database/vectors_dataset.pt"
COLLECTION_NAME = "butterflies"


def init_db():

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


    if not os.path.exists(VECTORS_PATH):
        return "Error"

    db = torch.load(VECTORS_PATH, map_location="cpu")
    vectors = db["vectors"]
    paths = db["paths"]
    labels = db["labels"]
    class_names = db["class_names"]

    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=512, distance=Distance.COSINE),
    )

    points = []
    for i in range(len(vectors)):
        payload = {
            "path": paths[i],
            "class_name": class_names[labels[i]]
        }
        points.append(PointStruct(id=i, vector=vectors[i].tolist(), payload=payload))

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    return f"Success {len(points)}"


if __name__ == "__main__":
    print(init_db())