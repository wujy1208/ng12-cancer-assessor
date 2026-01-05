import os

import vertexai
from dotenv import load_dotenv
from vertexai.language_models import TextEmbeddingModel

load_dotenv()

project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
location = os.getenv("VERTEX_AI_LOCATION", "us-central1")

print(f"Project ID: {project_id}")
print(f"Location: {location}")

try:
    vertexai.init(project=project_id, location=location)
    model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")
    print("✓ Authentication successful!")
    print("✓ Vertex AI connection established!")
except Exception as e:
    print(f"✗ Error: {e}")
