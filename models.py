from typing import List, Optional

from pydantic import BaseModel


class Patient(BaseModel):
    patient_id: str
    name: str
    age: int
    gender: str
    smoking_history: str
    symptoms: List[str]
    symptom_duration_days: int


class Citation(BaseModel):
    source: str
    page: int
    chunk_id: str
    excerpt: str


class AssessmentResponse(BaseModel):
    patient_id: str
    patient_name: str
    assessment: str
    risk_level: str
    recommendation: str
    citations: List[Citation]


class ChatRequest(BaseModel):
    session_id: str
    message: str
    top_k: Optional[int] = 5


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: List[Citation]


class ConversationHistory(BaseModel):
    session_id: str
    messages: List[dict]
