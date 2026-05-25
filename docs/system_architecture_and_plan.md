# System Architecture and Implementation Plan
## Dynamic Personalization for AI Assistants
## Comparision between Fine-Tuning with LSTM and Retreval-Augmented Generation

**Student:** Jai Prabhas Malluri (24310875)  
**Programme:** MSc in Open Data Practice, NCI

---

## 1. Overall System Architecture

```mermaid
flowchart TB
    UQ["User Query"] --> CT["Clean Text - tokenize, lowercase"]

    CT --> TFIDF["TF-IDF Vectorizer"]
    CT --> EMB["Word Embeddings"]

    TFIDF --> LR["Logistic Regression"]
    TFIDF --> RF["Random Forest"]
    EMB --> LSTM["LSTM Network"]

    LR --> IR["Intent + Confidence Score"]
    RF --> IR
    LSTM --> IR

    IR --> HC{{"High Confidence?"}}
    HC -- "Yes" --> EQ["Search ChromaDB"]
    HC -- "No" --> TF["Fallback Response"]

    KB["FAQ Documents"] --> SBERT["Sentence-BERT"] --> CDB[("ChromaDB")]
    EQ --> CDB
    CDB --> TOP["Top Matching FAQs"]
    TOP --> GEM["Gemini 2.5 Flash"]
    GEM --> CV{{"Confident?"}}
    CV -- "Yes" --> GA["Grounded Answer"]
    CV -- "No" --> TF
    GA --> RESP["Final Response"]
    TF --> RESP
```

## 2. Simple RAG Pipeline

```mermaid
flowchart TB
    FAQ["FAQ Documents"] --> EMBED["Sentence-BERT Embedding"]
    EMBED --> CDB[("ChromaDB")]

    UQ["User Question"] --> QE["Embed Query"]
    QE --> CDB
    CDB --> TOP["Top 3 Matching FAQs"]
    TOP --> PROMPT["Build Prompt: Context + Question"]
    UQ --> PROMPT
    PROMPT --> GEM["Gemini 2.5 Flash"]
    GEM --> CHECK{{"Confident?"}}
    CHECK -- "Yes" --> ANS["Grounded Answer"]
    CHECK -- "No" --> FALL["Fallback Response"]
```

## 3. Data Flow

```mermaid
sequenceDiagram
    actor User
    participant PP as Preprocessor
    participant IC as Intent Classifier
    participant VDB as ChromaDB
    participant GEM as Gemini LLM

    User->>PP: "How do I reset my PIN?"
    PP->>IC: cleaned text
    IC->>IC: LSTM predicts intent
    IC->>VDB: search similar FAQs
    VDB->>IC: top 3 documents
    IC->>GEM: question + context
    GEM->>User: grounded answer
```

## 4. What This Proves

**Hybrid (LSTM + RAG) > AI Only > DL (LSTM) > Traditional ML**

1. LSTM gets higher accuracy than LR and RF on Banking77
2. RAG gets higher ROUGE-L than Gemini without context
3. Hybrid combines both for best overall performance

---

*Jai Prabhas Malluri - 24310875*
