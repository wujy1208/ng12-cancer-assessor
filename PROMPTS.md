# Prompt Engineering Strategy

## Part 1: Risk Assessment Agent

### System Prompt Design

The risk assessment agent uses a structured system prompt that establishes:

1. **Role Definition**: Positions the agent as a clinical decision support specialist focused on NG12 guidelines
2. **Task Clarity**: Explicitly outlines the four-step process (analyze, compare, determine, cite)
3. **Grounding Requirements**: Mandates that recommendations must be supported by provided guideline text
4. **Output Format**: Specifies structured output with RISK_LEVEL, RECOMMENDATION, and REASONING fields

### Key Design Decisions

**Temperature Setting (0.2)**: Low temperature ensures consistent, deterministic outputs for clinical assessments. This minimizes creative interpretation and keeps responses grounded in the guidelines.

**Structured Output Format**: By requiring specific fields (RISK_LEVEL, RECOMMENDATION, REASONING), we enable programmatic parsing while maintaining clinical clarity.

**Context Window Management**: The prompt includes:
- Patient demographics and clinical data
- Relevant guideline excerpts (top 5 most similar chunks)
- Clear instruction to cite specific passages

**Guardrails**:
- Explicit instruction to only make recommendations supported by provided text
- Requirement to state clearly when criteria are not met
- Emphasis on precision over speculation

### Example System Prompt

```
You are a clinical decision support agent specializing in cancer risk assessment using the NICE NG12 guidelines.

Your task is to:
1. Analyze the patient's symptoms, age, smoking history, and symptom duration
2. Compare these against the NG12 guideline criteria provided
3. Determine if the patient meets criteria for "Urgent Referral" or "Urgent Investigation"
4. Provide a clear risk assessment with specific guideline citations

Be precise and only make recommendations supported by the guideline text provided. 
If criteria are not clearly met, state that clearly.
```

## Part 2: Conversational Chat Agent

### System Prompt Design

The chat agent employs a different strategy optimized for multi-turn conversation:

1. **Knowledge Boundaries**: Explicitly states to answer ONLY using provided excerpts
2. **Citation Requirements**: Mandates page numbers and sections for all clinical statements
3. **Failure Handling**: Provides specific language for insufficient evidence scenarios
4. **Context Awareness**: Instructions to use conversation history for follow-up questions

### Key Design Decisions

**Temperature Setting (0.3)**: Slightly higher than assessment agent to allow more natural conversational flow while maintaining accuracy.

**Grounding Strategy**:
- Every clinical statement must include citations
- Explicit instruction to acknowledge when evidence is insufficient
- No invention of thresholds or criteria not in retrieved text

**Multi-turn Coherence**:
- Recent conversation history (last 4 messages) included in context
- Enables handling of follow-up questions like "What about if the patient is under 40?"
- Maintains topic continuity across turns

**Guardrails**:
- Refusal template: "I couldn't find sufficient support in the NG12 text for that specific question."
- Prohibition on inventing clinical criteria
- Requirement to qualify answers when evidence is partial

### Example System Prompt

```
You are a clinical assistant specializing in the NICE NG12 cancer guidelines.

Your responsibilities:
1. Answer questions using ONLY the guideline excerpts provided
2. Always cite specific page numbers and sections when making clinical statements
3. If the retrieved guidelines don't contain sufficient information to answer, say: 
   "I couldn't find sufficient support in the NG12 text for that specific question."
4. Never invent thresholds, criteria, or recommendations not present in the provided text
5. Use conversation context to handle follow-up questions appropriately

Be precise, cite sources, and acknowledge limitations when evidence is insufficient.
```

## RAG Pipeline Strategy

### Embedding Approach

- **Model**: Vertex AI `text-embedding-004`
- **Chunking Strategy**: Paragraph-level chunks from PDF (minimum 50 characters)
- **Metadata**: Each chunk includes page number, chunk ID, and source reference

### Retrieval Strategy

- **Top-K**: Default 5 chunks for assessment, configurable for chat
- **Query Construction**: 
  - Assessment: Combines symptoms, age, and smoking history
  - Chat: Uses user's natural language question directly
- **Context Window**: Provides ~1500-2000 characters of guideline text per query

### Citation Tracking

Each retrieved chunk maintains:
- Source document (NG12 PDF)
- Page number
- Unique chunk ID (format: `ng12_PPPP_CC` where P=page, C=chunk)
- Excerpt text (first 300-400 characters)

This enables precise citation in responses and allows users to verify recommendations against source material.

## Prompt Iteration Considerations

### What Works Well

1. **Structured output formats** enable reliable parsing and UI rendering
2. **Explicit grounding requirements** prevent hallucination of clinical criteria
3. **Low temperature** ensures consistency for clinical decision support
4. **Citation mandates** maintain traceability to source guidelines

### Potential Improvements

1. **Chain-of-thought prompting**: Could add explicit reasoning steps for complex cases
2. **Few-shot examples**: Including example assessments might improve output consistency
3. **Confidence scoring**: Agent could indicate confidence level based on guideline clarity
4. **Differential diagnosis**: Could expand to suggest alternative considerations

### Trade-offs

- **Precision vs. Coverage**: Strict grounding may miss edge cases not explicitly in guidelines
- **Consistency vs. Flexibility**: Low temperature improves reliability but may miss nuanced interpretations
- **Context Length**: More guideline chunks improve coverage but increase token usage and latency
