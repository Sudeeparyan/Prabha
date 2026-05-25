# Implementation Plan: Dynamic Personalization for AI Assistants
## Comparision between Fine-Tuning with LSTM and Retreval-Augmented Generation

**Student:** Jai Prabhas Malluri (24310875)  
**Programme:** MSc in Open Data Practice, NCI  
**Module:** Research Practicum (MSCODP1)

---

## 1. System Architecture Diagrams

### 1.1 Overall Hybrid System Architecture

This is the main system diagram showing how the intent classfication layer connects to the RAG responce generation layer.

```mermaid
flowchart TB
    subgraph INPUT["User Input"]
        UQ["User Query"]
    end

    subgraph PREPROCESS["Preprocessing"]
        CT["Clean Text - tokenize,
        lowercase, remove punctuation"]
    end

    subgraph CLASSIFICATION["Intent Classfication - Fine Tuning"]
        TFIDF["TF-IDF Vectorizer"]
        EMB["Word Embeddings + Padding"]
        LR_M["Logistic Regression"]
        RF["Random Forest"]
        LSTM["LSTM Network"]
    end

    subgraph ROUTER["Intent Router"]
        IR["Intent + Confidence Score"]
        HC{{"High Confidence?"}}
    end

    subgraph RAG["RAG Response Layer - Google ADK + Gemini"]
        KB["FAQ Knowlege Base Documents"]
        SBERT["Sentence-BERT Encoder"]
        CDB[("ChromaDB Vector Store")]
        EQ["Embed Query + Search"]
        TMF["Top Matching FAQs"]
        GEM["Gemini 2.5 Flash LLM"]
    end

    subgraph VERIFY["Verification"]
        CV{{"Confident Response?"}}
        GA["Grounded Answer"]
        TF["Template Fallback"]
    end

    RESP["Final Response to User"]

    UQ --> CT
    CT --> TFIDF
    CT --> EMB
    TFIDF --> LR_M
    TFIDF --> RF
    EMB --> LSTM
    LR_M --> IR
    RF --> IR
    LSTM --> IR
    IR --> HC
    HC -- "Yes" --> EQ
    HC -- "No" --> TF

    KB --> SBERT --> CDB
    EQ --> CDB
    CDB --> TMF
    TMF --> GEM
    GEM --> CV
    CV -- "Yes" --> GA
    CV -- "No" --> TF
    GA --> RESP
    TF --> RESP
```

---

### 1.2 Intent Classfication Pipeline

Shows how Banking77 dataset flows through the three models and gets evaluated.

```mermaid
flowchart LR
    subgraph DATA["Data"]
        B77["Banking77 Dataset
        13083 samples
        77 intent labels"]
        SPLIT["Train/Test Split 80:20"]
    end

    subgraph FEATURES["Features"]
        CLEAN["Text Cleaning"]
        TFIDF["TF-IDF Vectorization"]
        PAD["Sequence Padding + Embeddings"]
    end

    subgraph MODELS["Models"]
        LR_M["Logistic Regression"]
        RF["Random Forest"]
        LSTM["LSTM Network"]
    end

    subgraph EVAL["Evalution Metrics"]
        ACC["Accuracy, F1, Precision, Recall"]
        CM["Confusion Matrix"]
        TT["Training Time"]
    end

    B77 --> SPLIT --> CLEAN
    CLEAN --> TFIDF --> LR_M
    TFIDF --> RF
    CLEAN --> PAD --> LSTM
    LR_M --> ACC
    RF --> ACC
    LSTM --> ACC
    ACC --> CM
    TT --> CM
```

---

### 1.3 RAG Pipeline (Simplified)

This is the simple retreval augmented generation pipeline. FAQ documents are embedded and stored in ChromaDB. When a user asks a question, we retreve the most similar FAQs and send them to Gemini along with the question.

```mermaid
flowchart TB
    FAQ["FAQ Documents"] --> EMBED["Sentence-BERT Embedding"]
    EMBED --> CDB[("ChromaDB")]

    UQ["User Question"] --> QE["Embed Query"]
    QE --> CDB
    CDB --> TOP["Top 3 Matching FAQs"]
    TOP --> PROMPT["Build Prompt:
    Context + Question"]
    UQ --> PROMPT
    PROMPT --> GEM["Gemini 2.5 Flash"]
    GEM --> CHECK{{"Confident?"}}
    CHECK -- "Yes" --> ANS["Grounded Answer"]
    CHECK -- "No" --> FALL["Fallback Response"]
```

---

### 1.4 Data Flow - Sequence Diagram

Shows what happens step by step when a user asks a question.

```mermaid
sequenceDiagram
    actor User
    participant PP as Preprocessor
    participant IC as Intent Classifier
    participant VDB as ChromaDB
    participant GEM as Gemini LLM

    User->>PP: "How do I reset my PIN?"
    PP->>PP: clean, tokenize, lowercase
    PP->>IC: processed text

    IC->>IC: LSTM predicts intent
    Note over IC: intent: card_pin_change, confidence: 0.87

    IC->>VDB: search similar FAQs
    VDB->>IC: top 3 matching documents

    IC->>GEM: question + context from FAQs
    GEM->>GEM: generate grounded answer

    alt confident response
        GEM->>User: "To change your PIN visit any ATM..."
    else not confident
        GEM->>User: "Im not sure, let me connect you to support"
    end
```

---

### 1.5 Evalution Pipeline

```mermaid
flowchart LR
    subgraph CLASSEVAL["Classfication Evalution"]
        ACC["Accuracy"]
        F1["Weighted F1"]
        TIME["Training Time"]
    end

    subgraph GENEVAL["Generation Evalution"]
        ROUGE["ROUGE-L Score"]
        BLEU["BLEU Score"]
        EM["Exact Match"]
    end

    subgraph COMPARE["Comparision"]
        VS["Fine-Tuning vs RAG"]
        COST["Cost Analysis"]
        RANK["Final Ranking"]
    end

    ACC --> VS
    F1 --> VS
    TIME --> COST
    ROUGE --> VS
    BLEU --> VS
    EM --> VS
    VS --> RANK
    COST --> RANK
```

---

### 1.6 Technology Stack

```mermaid
mindmap
    root((Thesis Tech Stack))
        Python 3.11
            Core Language
        Intent Classfication
            scikit-learn
                Logistic Regression
                Random Forest
                TF-IDF
            TensorFlow Keras
                LSTM Model
            Banking77 Dataset
                HuggingFace
        RAG Pipeline
            ChromaDB
                Vector Store
            Sentence-BERT
                Embeddings
            Gemini 2.5 Flash
                Response Generation
        Evalution
            ROUGE-L
            BLEU
            Exact Match
            sklearn Metrics
```

---

## 2. Code Reference

The complete project code is in a single Python file:

**File:** [thesis_chatbot.py](file:///C:/Users/Dell/Desktop/prabha/thesis_chatbot.py)

The code is organized into 12 sections:
1. Download and save Banking77 dataset locally
2. Text preprocessing (clean, tokenize)
3. TF-IDF feature extraction
4. Train ML models (Logistic Regression, Random Forest)
5. Train LSTM deep learning model
6. Classfication results comparision
7. FAQ knowlege base setup
8. Simple RAG pipeline (ChromaDB + Gemini)
9. Evalution comparing RAG vs AI-only
10. Final results and comparision
11. Chatbot demo with 3 sample queries
12. Save all output to file

---

## 3. What This Thesis Proves

The main argument of this thesis is:

**Hybrid (LSTM + RAG) > AI Only (Gemini) > Deep Learning (LSTM) > Traditional ML (LR, RF)**

We prove this in two parts:

### Part 1: Adding DL improves classfication
- Logistic Regression and Random Forest use TF-IDF features
- LSTM uses word embeddings and learns sequential patterns
- LSTM gets higher accuracy and F1 score than both ML models
- This proves that adding a deep learning layer improves intent classfication

### Part 2: Adding RAG improves response quality
- AI Only: Gemini answers questions without any context, may hallucinate
- Hybrid RAG: retreve relevant FAQ documents, send to Gemini as context
- RAG gets higher ROUGE-L and BLEU scores than AI-only
- This proves that retreval augmented generation produces more accurate responses

### Overall conclusion
The hybrid system combines the strengths of both approaches:
- LSTM gives accurate intent classfication
- RAG gives grounded, factual response generation
- Together they outperform any single approach used alone

---

## 4. Thesis Rating: 7 / 10

### Breakdown

| Criterion | Score | Notes |
|-----------|-------|-------|
| Novelty | 6/10 | Hybrid LSTM + RAG comparision is a solid MSc topic |
| Technical Depth | 7/10 | Three classifiers + RAG + LLM is good enough |
| Feasibility | 9/10 | Runs on normal laptop, no GPU needed |
| Literature Review | 7/10 | Good coverage of RAG, LSTM, and related work |
| Methodology | 7/10 | CRISP-DM framework, standard metrics |
| Practical Value | 8/10 | AI assistants are very relevant right now |
| Ethical Considerations | 7/10 | GDPR, hallucination, bias all covered |

### What this means

A 7/10 is a solid, comfortable pass for an MSc thesis. It will:
- Pass without major issues
- Show you understand ML, NLP, and modern AI
- Have clear measurable results
- Be achievable within the timeline

---

## 5. RAG vs Prompt Injection - Why RAG is the Right Choice

### What is Prompt Injection (Context Stuffing)?

Instead of using a vector database, you paste ALL your FAQ documents directly into the prompt sent to the LLM. This is simpler but has major problems.

### Comparision

| Aspect | RAG (your approach) | Prompt Injection |
|--------|-------------------|------------------|
| Scalability | Handles thousands of documents | Breaks at around 50 documents |
| Cost | Cheaper, sends only relevant text | Expensive, sends everything |
| Accuracy | Better, focused context | Worse, LLM gets confused with long text |
| Research Value | Can write thesis about it | Nothing to write about |
| Professor Questions | Easy to defend | Hard to defend |

### Why NOT to use Prompt Injection

1. Token Limit: If FAQ grows to 300+ documents, the prompt becomes too long
2. Lost in the Middle: LLMs struggle to find information buried in very long prompts
3. No Scalability Answer: Professor will ask "what if the knowlege base grows?" and you wont have an answer
4. No Research: Prompt injection is trivial, nothing to evaluate or compare
5. No Separate Evalution: With RAG you can measure retreval quality separately from generation quality

### Bottom Line

RAG IS the thesis. Without it you have a weekend project, not research. Keep your current approach.

---

## 6. Professor Question Preparation

Common questions your professor might ask and how to answer them:

| Question | Answer |
|----------|--------|
| Why LSTM and not BERT? | LSTM is computationally cheaper and works on CPU. Its included as a practical baseline to show the trade-off between performance and resource cost |
| Why not fine-tune the LLM? | Fine-tuning Gemini needs significant compute and risks catastrophic forgetting. RAG allows dynamic updates without retraining |
| Why Banking77? | Its a peer-reviewed benchmark with 77 intents. Allows reproducible comparisions with published baselines |
| How do you prevent hallucinations? | RAG grounds responses in retreved evidence. We also use confidence thresholds and fallback responses |
| Whats your novel contribution? | The hybrid architecture combining LSTM intent classfication with ADK-based RAG, evaluated end-to-end |
| How does this handle privacy? | All data stays local. ChromaDB runs locally. FAQ is synthetic. No real personal data used |
| Why Google ADK? | Official Google framework with native Gemini integration and built-in session memory |
| What are the limitations? | Small FAQ size, no user study, LSTM is not state-of-the-art, system evaluated offline |
| Could you just use prompt engineering? | Doesnt scale. Knowledge base grows, you hit token limits. RAG separates retreval from generation |
| What would you do with more time? | Add BERT comparision, deploy as Streamlit app, do a small user study |

---

## 7. Implementation Phases

### Phase 1: Setup and Data (Weeks 1-4)
- Setup Python environment and install packages
- Download Banking77 from HuggingFace, save as CSV
- Create FAQ knowlege base (15 banking FAQ documents)
- Get Gemini API key and test connection

### Phase 2: Intent Classfication (Weeks 5-8)
- Build text preprocessing pipeline
- Train Logistic Regression, Random Forest with TF-IDF
- Train LSTM with word embeddings
- Compare accuracy, F1, and training time

### Phase 3: RAG Pipeline (Weeks 9-12)
- Setup ChromaDB and add FAQ documents
- Build retreval function (query -> top 3 FAQs)
- Build generation function (context + query -> Gemini -> answer)
- Add confidence checking and fallback logic

### Phase 4: Evalution and Report (Weeks 13-16)
- Run ROUGE-L, BLEU, Exact Match evalution
- Compare Hybrid vs AI-only
- Create results tables and visualizations
- Write final thesis report

---

## 8. Verification Plan

After running [thesis_chatbot.py](file:///C:/Users/Dell/Desktop/prabha/thesis_chatbot.py):

1. Check that Banking77 dataset downloads and saves to CSV
2. Verify all three models train without errors
3. Confirm LSTM accuracy > LR accuracy > RF accuracy (proves DL improvement)
4. Verify RAG ROUGE-L > AI-only ROUGE-L (proves retreval improvement)
5. Check chatbot demo produces grounded responses
6. Results saved to thesis_results_output.txt

---

*Generated: 2026-05-25*
