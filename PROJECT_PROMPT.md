# MASTER PROJECT PROMPT: AI INCIDENT INTELLIGENCE & ROOT CAUSE ANALYSIS PLATFORM

## 1. Project Overview

Build an end-to-end Generative AI application called **AI Incident Intelligence & Root Cause Analysis Platform**.

The platform should help software engineering and DevOps teams investigate application failures by analyzing server logs, error reports, technical documentation, system architecture documents and historical incident reports.

The main objective is to build an intelligent incident investigation system using:

- Retrieval-Augmented Generation (RAG)
- Advanced information retrieval
- Large Language Models (LLMs)
- Agentic AI and LangGraph
- Vector databases
- Knowledge-based incident correlation
- Evidence-grounded root cause analysis

This must be a functional, end-to-end GenAI product, not just a chatbot interface or an API wrapper.

## 2. Problem Statement

When a software application experiences failures, developers often need to manually inspect thousands of log entries, error messages, service dependencies and technical documents to identify the root cause.

This process is time-consuming and requires considerable debugging experience.

The proposed platform automates significant parts of this investigation process.

Users should be able to upload application logs and technical documentation. The system should process the information, identify relevant events, retrieve supporting technical knowledge, correlate related errors and generate a structured incident investigation report.

The platform should identify probable root causes rather than claim certainty when evidence is insufficient.

## 3. Core Functionalities

### A. Log Ingestion and Processing

Allow users to upload:
- Application server logs
- Error logs
- System logs
- CSV files containing monitoring information
- JSON log files
- Technical documentation in PDF and TXT formats

Implement a log-processing pipeline using Python.

Requirements:
- Parse timestamps.
- Extract log levels such as INFO, WARNING, ERROR and CRITICAL.
- Extract service names and error messages.
- Identify stack traces.
- Normalize log formats.
- Remove unnecessary noise.
- Detect duplicate events.
- Preserve original log entries for evidence verification.

Store structured incident events in PostgreSQL.

### B. RAG-Based Knowledge Retrieval

Implement a complete Retrieval-Augmented Generation pipeline.

The knowledge base should contain:
- Technical documentation
- API documentation
- System architecture documents
- Troubleshooting guides
- Previous incident reports
- Database documentation

RAG pipeline:

1. Extract text from uploaded documents.
2. Clean and preprocess extracted text.
3. Split documents into meaningful chunks.
4. Preserve metadata such as document name, page number and section.
5. Generate embeddings using BGE or Sentence Transformers.
6. Store embeddings in Qdrant.
7. Retrieve relevant chunks using semantic search.
8. Implement keyword retrieval using BM25.
9. Combine semantic and keyword retrieval using hybrid search.
10. Apply reranking using a suitable cross-encoder model.
11. Pass the retrieved context to the LLM.
12. Generate evidence-grounded responses with source citations.

Use metadata filtering where appropriate.

Implement source attribution so users can trace generated explanations back to the original documents and log entries.

### C. Agentic Investigation Workflow

Use LangGraph to implement a structured AI investigation workflow.

Create the following logical stages:

1. Incident Classification Node
   - Identify the type and severity of the incident.
   - Extract important errors and affected services.

2. Log Analysis Node
   - Analyze the uploaded logs.
   - Identify unusual events and error patterns.
   - Establish a chronological sequence of events.

3. Knowledge Retrieval Node
   - Retrieve relevant documentation.
   - Search historical incident records.
   - Retrieve troubleshooting procedures.

4. Event Correlation Node
   - Connect related errors.
   - Identify possible relationships between service failures.
   - Investigate dependencies and temporal patterns.

5. Root Cause Analysis Node
   - Generate probable root causes.
   - Compare retrieved evidence.
   - Explain why a particular cause is suspected.
   - Identify alternative explanations.

6. Recommendation Node
   - Suggest possible troubleshooting and remediation steps.
   - Link recommendations to supporting documentation.
   - Require human approval before any operational action.

7. Report Generation Node
   - Generate a structured incident investigation report.

The workflow should maintain state using LangGraph.

Implement conditional transitions where additional retrieval or investigation is needed.

Do not create unnecessary autonomous agents. Prefer a well-structured LangGraph workflow with specialized nodes.

### D. Incident Correlation and Knowledge Graph

Implement an optional knowledge graph using Neo4j.

Represent relationships between:
- Microservices
- APIs
- Databases
- Error events
- Incidents
- Dependencies
- Historical failures

Example:

Checkout Service → depends on → Payment Service

Payment Service → depends on → Database Service

Database Service → experienced → Connection Timeout

Use these relationships to help investigate cascading failures.

Start with a simple graph schema and expand it only after the core RAG pipeline works.

### E. Root Cause Analysis

For every investigated incident, generate:

- Incident summary
- Incident severity
- Affected services
- Timeline of important events
- Probable root cause
- Supporting evidence
- Alternative possible causes
- Confidence assessment
- Recommended investigation steps
- Potential remediation actions

Every important conclusion must have supporting evidence.

Do not fabricate logs, citations or technical documentation.

Clearly distinguish observed facts, inferred relationships and hypotheses.

If insufficient evidence exists, communicate that the root cause cannot yet be determined.

### F. Incident History and Memory

Maintain a database of previous investigations.

Allow users to:
- View previous incidents.
- Search historical incidents.
- Compare current incidents with previous failures.
- Retrieve previously successful remediation procedures.
- Review previous AI investigation reports.

Use historical incident retrieval to improve future investigations.

### G. RAG Evaluation

Implement an evaluation module to measure the quality of the RAG system.

Evaluate:
- Context precision
- Context recall
- Faithfulness
- Answer relevancy
- Retrieval precision
- Retrieval recall
- Citation correctness

Use RAGAS where appropriate.

Additionally, create a controlled incident dataset with known root causes.

Measure:
- Root cause identification accuracy
- Incident classification accuracy
- Evidence retrieval quality
- Investigation latency

Generate evaluation reports and visualizations.

## 4. Technology Stack

Use the following technologies:

### Programming Language
Python

### LLM
Gemini API or OpenAI API.

Keep the LLM provider configurable using environment variables.

### RAG Framework
LangChain

### Agent Orchestration
LangGraph

### Embedding Models
BGE or Sentence Transformers.

Use an embedding model that can run locally when practical.

### Vector Database
Qdrant

### Retrieval
- Dense vector search
- BM25 keyword search
- Hybrid retrieval
- Cross-encoder reranking

### Backend
FastAPI

### Frontend
React with Vite and Tailwind CSS.

### Primary Database
PostgreSQL

### Knowledge Graph
Neo4j (optional advanced module)

### Evaluation
RAGAS

### Deployment
Docker and Docker Compose.

## 5. Frontend Requirements

Create a modern, professional SaaS-style dashboard.

The interface should include the following pages:

### Dashboard
- Total incidents investigated.
- Critical and high-severity incidents.
- Recent incidents.
- Incident status overview.
- Investigation performance metrics.

### Upload Center
- Upload log files.
- Upload technical documentation.
- Display ingestion progress.
- Show successfully processed files.
- Display processing errors.

### Incident Investigation
- Incident summary.
- Log timeline.
- Affected services.
- AI investigation status.
- Probable root cause.
- Evidence and citations.
- Recommended actions.

### AI Assistant
- Allow users to ask questions about incidents.
- Support follow-up questions.
- Display source citations.
- Maintain conversation context.

### Incident History
- Search previous incidents.
- View investigation reports.
- Compare similar incidents.

### Analytics
- Incident frequency.
- Most frequently affected services.
- Common error categories.
- Root cause distribution.
- RAG evaluation metrics.

Keep the interface clean, responsive and professional.

Do not prioritize fancy animations over usability.

## 6. Example User Workflow

The following workflow should work end to end:

1. A user uploads application logs containing database timeouts, payment failures and checkout errors.
2. The system parses and structures the logs.
3. The system identifies an unusual increase in database connection failures.
4. The RAG system retrieves relevant database documentation and historical incident reports.
5. The LangGraph workflow investigates the relationship between database failures and downstream service errors.
6. The LLM generates a probable root cause.
7. The system displays supporting log evidence and document citations.
8. The system suggests investigation and remediation steps.
9. The user can ask follow-up questions.
10. The complete investigation is saved in PostgreSQL.

Example output:

Incident: Checkout Service Failure

Probable Root Cause: Database connection pool exhaustion.

Supporting Evidence:
- Multiple database connection timeout errors.
- Checkout service request failures.
- Related payment service errors occurring downstream.

Recommended Investigation:
- Inspect database connection pool utilization.
- Check recent application deployments.
- Verify database connection timeout configurations.

This is an illustrative scenario. The application must derive conclusions from actual uploaded data rather than hardcode this output.

## 7. Engineering Requirements

Follow these development standards:

- Use modular, maintainable Python code.
- Follow clean architecture principles where practical.
- Separate frontend and backend.
- Create reusable components.
- Use Pydantic models for request validation.
- Implement proper exception handling.
- Add logging throughout the backend.
- Use environment variables for API keys and configuration.
- Never hardcode API credentials.
- Add API documentation using FastAPI Swagger.
- Implement asynchronous processing for long-running ingestion and investigation tasks where appropriate.
- Add unit tests for important modules.
- Add integration tests for the RAG pipeline.
- Use Docker Compose for local development.
- Provide a comprehensive README.

## 8. Data and Testing

Use public datasets and controlled simulated incidents.

Consider:
- LogHub for system log datasets.
- OpenTelemetry Demo for microservices and observability.
- Synthetic incident scenarios with predefined ground-truth root causes.
- Public technical documentation and troubleshooting guides.

Create at least 5 controlled incident scenarios to test the system.

Each scenario should have:
- Input logs
- Relevant technical documentation
- Expected root cause
- Supporting evidence
- Expected affected services

Do not claim real-world root cause accuracy without a proper evaluation dataset.

## 9. Development Strategy

Build the project incrementally.

Target development duration: approximately 3 weeks, assuming active development with AI coding assistance.

### Phase 1: Foundation
- Project structure.
- Environment configuration.
- FastAPI setup.
- React setup.
- PostgreSQL setup.
- Qdrant integration.

### Phase 2: Core RAG
- Document ingestion.
- Text extraction.
- Chunking.
- Embedding generation.
- Vector storage.
- Semantic retrieval.
- BM25 and hybrid search.
- Reranking.
- Citation generation.

### Phase 3: Incident Intelligence
- Log parsing.
- Incident classification.
- Event correlation.
- LangGraph investigation workflow.
- Root cause analysis.
- Recommendation generation.

### Phase 4: Full-Stack Integration
- Frontend dashboard.
- Backend APIs.
- Incident history.
- Investigation reports.
- Analytics.

### Phase 5: Evaluation and Deployment
- RAGAS integration.
- Controlled incident testing.
- Accuracy measurements.
- Dockerization.
- Deployment.
- README and documentation.

Treat these phases as milestones, not rigid deadlines.

## 10. Important Instructions for Claude Code

Before writing any code:

1. Analyze the complete project requirements.
2. Propose the system architecture.
3. Create a detailed folder structure.
4. Explain the data flow between components.
5. Identify external dependencies and API requirements.
6. Prepare a development checklist.

Then begin implementation phase by phase.

IMPORTANT DEVELOPMENT RULES:

- Do not attempt to generate the entire application in one step.
- Build and test each module independently.
- Make sure every module actually works before integrating it.
- Do not use mock responses as substitutes for actual RAG functionality.
- Do not hardcode example root causes.
- Do not claim that an LLM has verified something unless actual evidence was retrieved.
- Keep the implementation understandable and explain important technical decisions.
- Prefer reliable, lightweight libraries over unnecessary complexity.
- Avoid introducing unnecessary frameworks.
- Do not skip evaluation and testing.
- Keep the application runnable throughout development.
- Update the README as features are completed.
- Maintain a DEVELOPMENT.md file tracking implemented features, pending work, known bugs and next steps.

If API credentials are unavailable, provide a clearly documented configuration path and allow the user to run the non-LLM components independently.

Use sensible defaults and ask questions only when an important technical decision genuinely requires clarification.

## 11. Final Project Objective

Deliver a fully functional, deployed AI Incident Intelligence & Root Cause Analysis Platform demonstrating practical expertise in:

- Generative AI
- Retrieval-Augmented Generation
- Embeddings and vector databases
- Advanced information retrieval
- Hybrid search and reranking
- LangChain and LangGraph
- Agentic AI workflows
- Knowledge graphs
- LLM evaluation
- Python backend engineering
- React frontend development
- Docker and deployment

The final product should demonstrate that AI can do more than answer questions: it can retrieve evidence, investigate relationships, reason about possible failures and produce traceable technical analysis.
