import os
import time
import uuid
from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from chunking import chunking

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_CLUSTER_URL = os.getenv("QDRANT_CLUSTER_URL")

COLLECTION_NAME = "pdf_chunks"

client = genai.Client(api_key=GEMINI_API_KEY)

qdrant_client = QdrantClient(
    url=QDRANT_CLUSTER_URL, 
    api_key=QDRANT_API_KEY,
    timeout=60
)

# Ensure the collection exists
print("Connecting to Qdrant cluster...")
collections = [c.name for c in qdrant_client.get_collections().collections]
if COLLECTION_NAME not in collections:
    print(f"Creating collection '{COLLECTION_NAME}' in Qdrant (dimension: 3072)...")
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=3072, distance=Distance.COSINE),
    )
else:
    print(f"Collection '{COLLECTION_NAME}' already exists.")

# =========================================
# Load, Embed and Save Data
# =========================================
print("Loading and chunking PDF data...")
chunks = chunking()

print(f"Starting embedding process for {len(chunks)} chunks...")
points = []

# Process chunks iteratively
for i, chunk in enumerate(chunks):
    if i % 10 == 0:
        print(f"Embedding chunk {i+1} / {len(chunks)}...")
    
    try:
        # Generate Embedding using Gemini
        result = client.models.embed_content(
            model="gemini-embedding-2",
            contents=chunk.page_content
        )
        
        # Build Point for Qdrant
        point_id = str(uuid.uuid4())
        point = PointStruct(
            id=point_id,
            vector=result.embeddings[0].values,
            payload={
                "text": chunk.page_content,
                "metadata": chunk.metadata
            }
        )
        points.append(point)
        # adding delay due to rate limiting 
        
        time.sleep(2.0)
        
    except Exception as e:
        print(f"Error at chunk {i+1}: {e}")
        print("Saving partial progress up to the point of failure...")
        break

print(f"Uploading {len(points)} points to Qdrant...")
if points:
    # Qdrant Upsert can upload multiple points dynamically
    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )
    print("Upload complete!")

print("\n--- Qdrant Collection Info ---")
collection_info = qdrant_client.get_collection(collection_name=COLLECTION_NAME)
print(f"Points count in collection: {collection_info.points_count}")
