# NG12 Cancer Risk Assessor

A Clinical Decision Support System using NICE NG12 Guidelines, powered by Google Vertex AI (Gemini 2.5 Flash) and RAG architecture.

## Features

### Part 1: Risk Assessment
- Patient-specific cancer risk assessment
- Automated guideline consultation via RAG
- Risk level determination (High/Medium/Low)
- Clinical recommendations with citations
- Support for 10 pre-loaded patient cases

### Part 2: Conversational Chat
- Natural language queries about NG12 guidelines
- Multi-turn conversation support
- Grounded responses with citations
- Session-based conversation history
- Guardrails against hallucination

## Architecture

```
User Request → FastAPI → Agent (Gemini 2.5 Flash) → Vector Store (ChromaDB)
                ↓                                      ↓
           Patient DB                          NG12 Guidelines
                ↓                                      ↓
           Response with Citations ← RAG Pipeline ←────┘
```

## Prerequisites

- Python 3.9+ (3.11+ recommended)
- Docker & Docker Compose (optional)
- Google Cloud Platform account
- Credit/debit card for GCP verification (free tier available)

## Setup Instructions

### 1. Clone and Navigate

```bash
cd T_A_2
```

### 2. Download NG12 PDF

Download the guideline PDF:

```
https://www.nice.org.uk/guidance/ng12/resources/suspected-cancer-recognition-and-referral-pdf-1837268071621
```

Save it in the project root as `suspected-cancer-recognition-and-referral-pdf-1837268071621.pdf`

### 3. Google Cloud Setup

**Create GCP Project:**
1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create new project (note the Project ID)
3. Enable billing (free $300 credits available)

**Enable APIs:**
1. Search for "Vertex AI API" and enable it
2. Go to https://console.cloud.google.com/vertex-ai/generative
3. Enable Generative AI features

**Create Service Account:**
1. Go to IAM & Admin → Service Accounts
2. Create service account with "Vertex AI User" role
3. Create and download JSON key
4. Save as `service-account-key.json` in project root

### 4. Configure Environment

Create a `.env` file:

```bash
cp .env.example .env
```

Edit `.env` with your values:

```
GOOGLE_CLOUD_PROJECT=your-project-id
GOOGLE_APPLICATION_CREDENTIALS=./service-account-key.json
VERTEX_AI_LOCATION=us-central1
```

Place your `service-account-key.json` in the project root.

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Ingest PDF and Build Vector Store

```bash
python ingest_pdf.py
```

Or specify a custom path:
```bash
python ingest_pdf.py path/to/your/pdf.pdf
```

This will:
- Extract text from the PDF
- Create embeddings using Vertex AI
- Store vectors in ChromaDB (./chroma_db/)

Expected output: `PDF ingestion complete!`

### 7. Run the Application

**Option A: Local Development**

```bash
python main.py
```

**Option B: Using Uvicorn**

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**Option C: Docker**

```bash
docker-compose up --build
```

### 8. Access the Application

Open your browser to: `http://localhost:8000`

## API Endpoints

### Risk Assessment

**POST** `/api/assess/{patient_id}`

Assess cancer risk for a specific patient.

Example:
```bash
curl -X POST http://localhost:8000/api/assess/PT-101
```

Response:
```json
{
  "patient_id": "PT-101",
  "patient_name": "John Doe",
  "assessment": "...",
  "risk_level": "High",
  "recommendation": "Urgent Referral",
  "citations": [...]
}
```

### Chat

**POST** `/api/chat`

Ask questions about NG12 guidelines.

Request:
```json
{
  "session_id": "session_123",
  "message": "What symptoms trigger urgent referral for lung cancer?",
  "top_k": 5
}
```

Response:
```json
{
  "session_id": "session_123",
  "answer": "...",
  "citations": [...]
}
```

**GET** `/api/chat/{session_id}/history`

Retrieve conversation history.

**DELETE** `/api/chat/{session_id}`

Clear conversation history.

### Utility

**GET** `/api/health`

Health check endpoint.

**GET** `/api/patients`

List available patient IDs.

## Project Structure

```
T_A_2/
├── main.py                 # FastAPI application
├── agent.py                # Agent logic (risk assessment & chat)
├── models.py               # Pydantic models
├── config.py               # Configuration management
├── ingest_pdf.py           # PDF ingestion pipeline
├── patients.json           # Patient database
├── requirements.txt        # Python dependencies
├── Dockerfile              # Docker configuration
├── docker-compose.yml      # Docker Compose setup
├── .env.example            # Environment template
├── PROMPTS.md              # Prompt engineering documentation
├── VERTEX_AI_SETUP.md      # Google Cloud setup guide
├── README.md               # This file
├── static/
│   └── index.html          # Web UI
└── chroma_db/              # Vector store (generated)
```

## Usage Examples

### Risk Assessment

1. Open the web UI at `http://localhost:8000`
2. Select the "Risk Assessment" tab
3. Choose a patient from the dropdown (e.g., PT-101)
4. Click "Assess Patient"
5. View risk level, recommendations, and guideline citations

### Chat Mode

1. Switch to the "Chat with Guidelines" tab
2. Ask questions like:
   - "What symptoms trigger an urgent referral for lung cancer?"
   - "Does persistent hoarseness require urgent referral?"
   - "What does NG12 say about dysphagia thresholds?"
3. Follow up with contextual questions
4. Citations are displayed with each response

## Docker Deployment

### Build and Run

```bash
docker-compose up --build
```

### Environment Variables

Ensure `.env` file contains:
- `GOOGLE_CLOUD_PROJECT`
- `VERTEX_AI_LOCATION`

Mount the service account key:
```yaml
volumes:
  - ./service-account-key.json:/app/service-account-key.json:ro
```

### Persistent Storage

The vector database persists in `./chroma_db/` via Docker volume.

## Testing

### Test Risk Assessment

```bash
curl -X POST http://localhost:8000/api/assess/PT-101
```

### Test Chat

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "test_session",
    "message": "What are the criteria for urgent lung cancer referral?",
    "top_k": 5
  }'
```

### Test Health

```bash
curl http://localhost:8000/api/health
```

## Troubleshooting

### PDF Ingestion Fails

**Error**: `PDF file not found`

**Solution**: Download the NG12 PDF and place it in the project root as `ng12-suspected-cancer.pdf`

### Authentication Error

**Error**: `Could not automatically determine credentials`

**Solution**: 
1. Verify `service-account-key.json` exists
2. Check `.env` file has correct `GOOGLE_CLOUD_PROJECT`
3. Ensure service account has Vertex AI User role

### ChromaDB Error

**Error**: `Collection not found`

**Solution**: Run the ingestion script first:
```bash
python ingest_pdf.py ng12-suspected-cancer.pdf
```

### Port Already in Use

**Error**: `Address already in use`

**Solution**: Change port in `main.py` or kill existing process:
```bash
# Windows
netstat -ano | findstr :8000
taskkill /PID <PID> /F

# Linux/Mac
lsof -ti:8000 | xargs kill -9
```

## Design Decisions

### RAG Pipeline
- **Chunking**: Paragraph-level chunks (min 50 chars) preserve context
- **Embeddings**: Vertex AI `textembedding-gecko@003` for consistency
- **Retrieval**: Top-5 chunks balance coverage and relevance
- **Storage**: ChromaDB for local persistence and fast queries

### Agent Architecture
- **Model**: Gemini 1.5 Pro for reasoning and tool use
- **Temperature**: 0.2 (assessment) / 0.3 (chat) for consistency
- **Grounding**: Strict requirement to cite sources
- **Guardrails**: Explicit refusal when evidence insufficient

### UI Design
- **Simplicity**: Functional interface without complex frameworks
- **Tabs**: Separate risk assessment and chat modes
- **Citations**: Always visible to maintain transparency
- **Responsive**: Works on desktop and mobile

## Limitations & Future Improvements

### Current Limitations
- In-memory conversation storage (not persistent across restarts)
- Single PDF support (NG12 only)
- No user authentication
- Limited to 10 pre-loaded patients

### Potential Enhancements
- PostgreSQL for persistent conversation history
- Multi-guideline support (NG12, NG63, etc.)
- User authentication and role-based access
- Integration with real EHR systems
- Confidence scoring for recommendations
- Audit logging for clinical decisions
- A/B testing framework for prompt optimization

## License

This is a technical assessment project for demonstration purposes.

## References

- [NICE NG12 Guidelines](https://www.nice.org.uk/guidance/ng12)
- [Google Vertex AI Documentation](https://cloud.google.com/vertex-ai/docs)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
