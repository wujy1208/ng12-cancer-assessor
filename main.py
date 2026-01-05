import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from agent import CancerRiskAgent, ChatAgent
from models import (
    AssessmentResponse,
    ChatRequest,
    ChatResponse,
    Citation,
    ConversationHistory,
)

load_dotenv()

app = FastAPI(
    title="NG12 Cancer Risk Assessor",
    description="Clinical Decision Support System using NICE NG12 Guidelines",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

risk_agent = None
chat_agent = None


def get_risk_agent():
    global risk_agent
    if risk_agent is None:
        risk_agent = CancerRiskAgent()
    return risk_agent


def get_chat_agent():
    global chat_agent
    if chat_agent is None:
        chat_agent = ChatAgent()
    return chat_agent


@app.get("/", response_class=HTMLResponse)
async def root():
    return FileResponse("static/index.html")


@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "service": "NG12 Cancer Risk Assessor"}


@app.get("/api/patients")
async def list_patients():
    agent = get_risk_agent()
    return {"patients": list(agent.patients_db.keys())}


@app.post("/api/assess/{patient_id}", response_model=AssessmentResponse)
async def assess_patient(patient_id: str):
    try:
        agent = get_risk_agent()
        assessment = agent.assess_patient(patient_id)
        return assessment
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Assessment failed: {str(e)}")


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        agent = get_chat_agent()
        answer, citations = agent.chat(
            session_id=request.session_id, message=request.message, top_k=request.top_k
        )

        return ChatResponse(
            session_id=request.session_id,
            answer=answer,
            citations=[Citation(**c) for c in citations],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")


@app.get("/api/chat/{session_id}/history", response_model=ConversationHistory)
async def get_chat_history(session_id: str):
    try:
        agent = get_chat_agent()
        history = agent.get_history(session_id)
        return ConversationHistory(session_id=session_id, messages=history)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve history: {str(e)}"
        )


@app.delete("/api/chat/{session_id}")
async def clear_chat_history(session_id: str):
    try:
        agent = get_chat_agent()
        agent.clear_history(session_id)
        return {"message": f"History cleared for session {session_id}"}
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to clear history: {str(e)}"
        )


if not os.path.exists("static"):
    os.makedirs("static")

app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
