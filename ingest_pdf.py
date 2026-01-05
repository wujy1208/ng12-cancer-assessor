import os
import sys

import chromadb
import vertexai
from dotenv import load_dotenv
from pypdf import PdfReader
from vertexai.language_models import TextEmbeddingModel

load_dotenv()


class NG12Ingestion:
    def __init__(self, pdf_path: str, chroma_db_path: str = "./chroma_db"):
        self.pdf_path = pdf_path
        self.chroma_db_path = chroma_db_path
        self.project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
        self.location = os.getenv("VERTEX_AI_LOCATION", "us-central1")

        print(f"Initializing Vertex AI...")
        print(f"Project: {self.project_id}")
        print(f"Location: {self.location}")

        vertexai.init(project=self.project_id, location=self.location)

        try:
            self.embedding_model = TextEmbeddingModel.from_pretrained(
                "text-embedding-004"
            )
            print("✓ Using text-embedding-004 model")
        except Exception as e:
            print(
                f"Failed to load text-embedding-004, trying textembedding-gecko@latest: {e}"
            )
            try:
                self.embedding_model = TextEmbeddingModel.from_pretrained(
                    "textembedding-gecko@latest"
                )
                print("✓ Using textembedding-gecko@latest model")
            except Exception as e2:
                print(f"Failed to load textembedding-gecko@latest: {e2}")
                print("\nPlease ensure:")
                print("1. Vertex AI API is enabled in your GCP project")
                print("2. Your service account has 'Vertex AI User' role")
                print("3. Your project has access to embedding models")
                sys.exit(1)

        self.client = chromadb.PersistentClient(path=chroma_db_path)

    def extract_text_from_pdf(self):
        print(f"Extracting text from {self.pdf_path}...")
        reader = PdfReader(self.pdf_path)
        chunks = []

        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text.strip():
                paragraphs = text.split("\n\n")
                for para_idx, paragraph in enumerate(paragraphs):
                    if paragraph.strip() and len(paragraph.strip()) > 50:
                        chunk_id = f"ng12_{page_num:04d}_{para_idx:02d}"
                        chunks.append(
                            {
                                "id": chunk_id,
                                "text": paragraph.strip(),
                                "page": page_num,
                                "metadata": {
                                    "source": "NG12 PDF",
                                    "page": page_num,
                                    "chunk_id": chunk_id,
                                },
                            }
                        )

        print(f"Extracted {len(chunks)} chunks from {len(reader.pages)} pages")
        return chunks

    def get_embeddings(self, texts: list[str], batch_size: int = 5):
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                batch_embeddings = self.embedding_model.get_embeddings(batch)
                embeddings.extend([emb.values for emb in batch_embeddings])
                print(
                    f"Processed embeddings {i + 1}-{min(i + batch_size, len(texts))} of {len(texts)}"
                )
            except Exception as e:
                print(f"Error processing batch {i}: {e}")
                for text in batch:
                    try:
                        emb = self.embedding_model.get_embeddings([text])
                        embeddings.append(emb[0].values)
                    except Exception as e2:
                        print(f"Error processing single text: {e2}")
                        embeddings.append([0.0] * 768)
        return embeddings

    def create_vector_store(self, chunks: list[dict]):
        print("Creating vector store...")

        try:
            self.client.delete_collection("ng12_guidelines")
            print("Deleted existing collection")
        except Exception:
            pass

        collection = self.client.create_collection(
            name="ng12_guidelines", metadata={"description": "NG12 Cancer Guidelines"}
        )

        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.get_embeddings(texts)

        ids = [chunk["id"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

        collection.add(
            ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas
        )

        print(f"Successfully created vector store with {len(chunks)} chunks")
        return collection

    def run(self):
        if not os.path.exists(self.pdf_path):
            print(f"Error: PDF file not found at {self.pdf_path}")
            print("Please download the NG12 PDF from:")
            print(
                "https://www.nice.org.uk/guidance/ng12/resources/suspected-cancer-recognition-and-referral-pdf-1837268071621"
            )
            sys.exit(1)

        chunks = self.extract_text_from_pdf()
        self.create_vector_store(chunks)
        print("PDF ingestion complete!")


if __name__ == "__main__":
    pdf_path = "suspected-cancer-recognition-and-referral-pdf-1837268071621.pdf"

    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]

    ingestion = NG12Ingestion(pdf_path)
    ingestion.run()
