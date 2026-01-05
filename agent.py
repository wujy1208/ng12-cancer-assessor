import json
from typing import Dict, List, Optional

import chromadb
import vertexai
from vertexai.generative_models import FunctionDeclaration, GenerativeModel, Tool
from vertexai.language_models import TextEmbeddingModel

from config import settings
from models import AssessmentResponse, Citation, Patient


class CancerRiskAgent:
    def __init__(self):
        vertexai.init(
            project=settings.google_cloud_project, location=settings.vertex_ai_location
        )

        self.model = GenerativeModel("gemini-2.5-flash")

        try:
            self.embedding_model = TextEmbeddingModel.from_pretrained(
                "text-embedding-004"
            )
        except Exception:
            self.embedding_model = TextEmbeddingModel.from_pretrained(
                "textembedding-gecko@latest"
            )

        self.chroma_client = chromadb.PersistentClient(path=settings.chroma_db_path)
        self.collection = self.chroma_client.get_collection("ng12_guidelines")

        with open(settings.patients_json_path, "r") as f:
            self.patients_db = {p["patient_id"]: p for p in json.load(f)}

        self.get_patient_tool = Tool(
            function_declarations=[
                FunctionDeclaration(
                    name="get_patient_data",
                    description="Retrieves patient data from the database by patient ID",
                    parameters={
                        "type": "object",
                        "properties": {
                            "patient_id": {
                                "type": "string",
                                "description": "The patient ID to retrieve data for",
                            }
                        },
                        "required": ["patient_id"],
                    },
                )
            ]
        )

    def get_patient_data(self, patient_id: str) -> Optional[Patient]:
        patient_data = self.patients_db.get(patient_id)
        if patient_data:
            return Patient(**patient_data)
        return None

    def search_guidelines(self, query: str, top_k: int = 5) -> List[Dict]:
        query_embedding = self.embedding_model.get_embeddings([query])[0].values

        results = self.collection.query(
            query_embeddings=[query_embedding], n_results=top_k
        )

        citations = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                metadata = results["metadatas"][0][i]
                citations.append(
                    {
                        "source": metadata.get("source", "NG12 PDF"),
                        "page": metadata.get("page", 0),
                        "chunk_id": metadata.get("chunk_id", ""),
                        "excerpt": doc[:300] + "..." if len(doc) > 300 else doc,
                    }
                )

        return citations

    def assess_patient(self, patient_id: str) -> AssessmentResponse:
        patient = self.get_patient_data(patient_id)

        if not patient:
            raise ValueError(f"Patient {patient_id} not found")

        symptoms_query = f"cancer referral criteria for {', '.join(patient.symptoms)} age {patient.age} smoking history {patient.smoking_history}"
        guideline_citations = self.search_guidelines(symptoms_query, top_k=5)

        guideline_context = "\n\n".join(
            [
                f"[Page {c['page']}, {c['chunk_id']}]: {c['excerpt']}"
                for c in guideline_citations
            ]
        )

        system_prompt = """You are a clinical decision support agent specializing in cancer risk assessment using the NICE NG12 guidelines.

Your task is to:
1. Analyze the patient's symptoms, age, smoking history, and symptom duration
2. Compare these against the NG12 guideline criteria provided
3. Determine if the patient meets criteria for "Urgent Referral" or "Urgent Investigation"
4. Provide a clear risk assessment with specific guideline citations

Be precise and only make recommendations supported by the guideline text provided. If criteria are not clearly met, state that clearly.

Output your assessment in the following format:
RISK_LEVEL: [High/Medium/Low]
RECOMMENDATION: [Urgent Referral/Urgent Investigation/Routine Follow-up/No immediate action]
REASONING: [Your detailed clinical reasoning based on the guidelines]"""

        user_prompt = f"""Patient Information:
- Patient ID: {patient.patient_id}
- Name: {patient.name}
- Age: {patient.age}
- Gender: {patient.gender}
- Smoking History: {patient.smoking_history}
- Symptoms: {", ".join(patient.symptoms)}
- Symptom Duration: {patient.symptom_duration_days} days

Relevant NG12 Guideline Excerpts:
{guideline_context}

Based on the patient information and the NG12 guidelines provided, assess this patient's cancer risk and provide recommendations."""

        response = self.model.generate_content(
            [system_prompt, user_prompt],
            generation_config={
                "temperature": 0.2,
                "top_p": 0.8,
                "max_output_tokens": 2048,
            },
        )

        assessment_text = response.text

        risk_level = "Medium"
        recommendation = "Further evaluation recommended"

        if "RISK_LEVEL:" in assessment_text:
            risk_line = [
                line for line in assessment_text.split("\n") if "RISK_LEVEL:" in line
            ]
            if risk_line:
                risk_level = risk_line[0].split("RISK_LEVEL:")[1].strip()

        if "RECOMMENDATION:" in assessment_text:
            rec_line = [
                line
                for line in assessment_text.split("\n")
                if "RECOMMENDATION:" in line
            ]
            if rec_line:
                recommendation = rec_line[0].split("RECOMMENDATION:")[1].strip()

        return AssessmentResponse(
            patient_id=patient.patient_id,
            patient_name=patient.name,
            assessment=assessment_text,
            risk_level=risk_level,
            recommendation=recommendation,
            citations=[Citation(**c) for c in guideline_citations],
        )


class ChatAgent:
    def __init__(self):
        vertexai.init(
            project=settings.google_cloud_project, location=settings.vertex_ai_location
        )

        self.model = GenerativeModel("gemini-2.5-flash")

        try:
            self.embedding_model = TextEmbeddingModel.from_pretrained(
                "text-embedding-004"
            )
        except Exception:
            self.embedding_model = TextEmbeddingModel.from_pretrained(
                "textembedding-gecko@latest"
            )

        self.chroma_client = chromadb.PersistentClient(path=settings.chroma_db_path)
        self.collection = self.chroma_client.get_collection("ng12_guidelines")

        self.conversation_store: Dict[str, List[Dict]] = {}

    def search_guidelines(self, query: str, top_k: int = 5) -> List[Dict]:
        query_embedding = self.embedding_model.get_embeddings([query])[0].values

        results = self.collection.query(
            query_embeddings=[query_embedding], n_results=top_k
        )

        citations = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                metadata = results["metadatas"][0][i]
                citations.append(
                    {
                        "source": metadata.get("source", "NG12 PDF"),
                        "page": metadata.get("page", 0),
                        "chunk_id": metadata.get("chunk_id", ""),
                        "excerpt": doc[:400] + "..." if len(doc) > 400 else doc,
                    }
                )

        return citations

    def chat(
        self, session_id: str, message: str, top_k: int = 5
    ) -> tuple[str, List[Dict]]:
        if session_id not in self.conversation_store:
            self.conversation_store[session_id] = []

        guideline_citations = self.search_guidelines(message, top_k=top_k)

        guideline_context = "\n\n".join(
            [
                f"[Page {c['page']}, {c['chunk_id']}]: {c['excerpt']}"
                for c in guideline_citations
            ]
        )

        conversation_context = ""
        if self.conversation_store[session_id]:
            recent_messages = self.conversation_store[session_id][-4:]
            conversation_context = "\n".join(
                [
                    f"{'User' if msg['role'] == 'user' else 'Assistant'}: {msg['content']}"
                    for msg in recent_messages
                ]
            )

        system_prompt = """You are a clinical assistant specializing in the NICE NG12 cancer guidelines.

Your responsibilities:
1. Answer questions using ONLY the guideline excerpts provided
2. Always cite specific page numbers and sections when making clinical statements
3. If the retrieved guidelines don't contain sufficient information to answer, say: "I couldn't find sufficient support in the NG12 text for that specific question."
4. Never invent thresholds, criteria, or recommendations not present in the provided text
5. Use conversation context to handle follow-up questions appropriately

Be precise, cite sources, and acknowledge limitations when evidence is insufficient."""

        user_prompt = f"""Conversation History:
{conversation_context if conversation_context else "No previous conversation"}

Current Question: {message}

Relevant NG12 Guideline Excerpts:
{guideline_context}

Please answer the question based on the guideline excerpts provided. Include specific citations."""

        response = self.model.generate_content(
            [system_prompt, user_prompt],
            generation_config={
                "temperature": 0.3,
                "top_p": 0.8,
                "max_output_tokens": 1024,
            },
        )

        answer = response.text

        self.conversation_store[session_id].append({"role": "user", "content": message})
        self.conversation_store[session_id].append(
            {"role": "assistant", "content": answer}
        )

        return answer, guideline_citations

    def get_history(self, session_id: str) -> List[Dict]:
        return self.conversation_store.get(session_id, [])

    def clear_history(self, session_id: str):
        if session_id in self.conversation_store:
            del self.conversation_store[session_id]
