# Thesis Explanation: Dynamic Personalization for AI Assistants

**Student:** Jai Prabhas Malluri (24310875)  
**Programme:** MSc in Open Data Practice, National College of Ireland  
**Module:** Research Practicum  

This document explains the core thesis problem, the hybrid solution, and the interactive comparison scenarios demonstrated in the Streamlit application. It is designed to help professors quickly understand the technical contributions and academic value of your product.

---

## 1. The Thesis Problem

Modern conversational assistants face a critical trade-off between **computational efficiency**, **factuality (grounding)**, and **personalization**. 

Traditional approaches fall into two extremes, both of which have severe limitations when deployed independently:

### Standalone Deep Learning / Machine Learning Models (e.g., LSTM/GRU Classifiers)
- **Mechanism**: Classify queries into intent categories and map them to static, predefined response templates.
- **Limitations**:
  - **No Personalization**: They cannot customize answers based on dynamic user attributes (e.g., user name, account status, location) because templates are hardcoded.
  - **Fails on Long Text (Vanishing Gradients)**: Recurrent networks like LSTMs suffer from memory limitations. When user queries are long, complex, or contain conversational noise, classification accuracy drops drastically.
  - **No Contextual Memory**: They analyze each query in isolation and cannot resolve conversational history or pronouns (e.g., "freeze *it* instead").
  - **Not Generative**: They cannot synthesize natural language; they only retrieve static text.

### Standalone Generative AI (e.g., Gemini LLM Only)
- **Mechanism**: Send queries directly to a large language model.
- **Limitations**:
  - **Hallucinations**: Standalone LLMs lack knowledge of the bank's internal, proprietary policies (e.g., exact ATM withdrawal limits, refund timelines). They will make up values or give generic, unhelpful advice.
  - **High Operational Costs**: Stuffer the context with all corporate documents on every query is expensive and does not scale as the database grows.

---

## 2. The Solution: The Hybrid Architecture

Our proposed architecture is a **Hybrid System (Classifier + Local Vector Retrieval + Generative Synthesis)**. It combines the strengths of classical ML/DL, semantic vector databases, and Large Language Models:

1. **Intent Routing**: An optimized, lightweight classifier (LSTM/GRU) routes standard queries. If a query is too complex or long, the system falls back to semantic vector search.
2. **Knowledge Retrieval**: We embed a proprietary FAQ knowledge base into a local vector database (**ChromaDB**). The system retrieves the exact factual policy corresponding to the query.
3. **Personalized Synthesis**: The retrieved policy context, user profile details (name, membership tier, location, currency), and conversation history are formatted into a structured prompt. **Gemini** then synthesizes a factual, personalized, and context-aware natural language response.

```
       [User Input Query]
               │
       ┌───────┴───────┐
       ▼               ▼
 [LSTM Classifier]  [Semantic Vector Search]
       │               │
       └───────┬───────┘
               ▼
   [Exact Policy Context] + [User Profile] + [Chat History]
               │
               ▼
       [Gemini Synthesis]
               │
               ▼
  [Personalized & Factual Response]
```

---

## 3. Interactive Comparison Scenarios

To prove that **Hybrid > Gemini-Only > ML/DL Alone**, the Streamlit application contains three interactive test scenarios. Below is the academic explanation for each:

### Scenario 1: Profile Personalization
- **User Profile**: Name: `Prabha`, Account Type: `Premium`, Currency: `GBP (£)`.
- **Query**: *"What is my daily ATM withdrawal limit?"*
- **System Comparison**:
  1. **System 1 (LSTM Only)**: Outputs the static template: *"The standard daily ATM withdrawal limit is 500 pounds. Premium account holders have a default limit of 1000 pounds per day."* (Fails to tell Prabha *his* specific limit).
  2. **System 2 (Gemini Only)**: Hallucinates! Outputs: *"Your limit is typically $500, but please contact your branch to confirm..."* (Has no access to the bank's actual policies).
  3. **System 3 (Hybrid)**: Outputs: *"Hi Prabha! Since you are a Premium account holder, your daily ATM withdrawal limit is £1,000. Let me know if you would like to adjust this."* (Perfect grounding + personalization).
- **Thesis Proof**: Only the Hybrid system achieves both factuality (correct limit) and personalization.

### Scenario 2: Robustness to Long Text (LSTM Fails)
- **Query**: *"Hi there, my name is Prabha. I'm packing my bags for a vacation to Paris tomorrow morning, and I realized I might need to withdraw some cash at the airport or when I arrive there. I wanted to verify, what is my daily ATM withdrawal limit? I don't want to get stuck without cash."*
- **System Comparison**:
  1. **System 1 (LSTM Only)**: The long, noisy text causes the LSTM classifier to fail. It misclassifies the query and retrieves an irrelevant template: *"New cards are typically delivered within 7 to 10 business days..."* (A critical failure).
  2. **System 2 (Gemini Only)**: Conversational but hallucinates: *"Have a great trip to Paris! Your international withdrawal limit is likely $500..."* (Incorrect policy).
  3. **System 3 (Hybrid)**: Resolves the intent, retrieves both the ATM withdrawal limit and foreign currency policy, and synthesizes: *"Hi Prabha! Enjoy your trip to Paris. Your Premium daily limit is £1,000. Note that withdrawals in Euros will carry a 2.5% foreign transaction fee."*
- **Thesis Proof**: Demonstrates LSTM's long-text limitation and shows how the Hybrid system's dual-routing (semantic fallback) makes it robust.

### Scenario 3: Context & Pronoun Resolution (Memory)
- **Chat History**: 
  - User: *"I lost my debit card, what should I do?"*
  - Assistant: *"Call our emergency line to block the card..."*
- **Follow-up Query**: *"Can you freeze it instead?"*
- **System Comparison**:
  1. **System 1 (LSTM Only)**: Sees only "Can you freeze it instead?". Without context, the LSTM cannot resolve the pronoun "it". It misclassifies the query and responds with: *"Ensure all pending transactions are completed before closing your account..."* (Complete context failure).
  2. **System 2 (Gemini Only)**: *"Yes, you can freeze your card in the app..."* (Conversational, but has no details on exact local card freezing procedures).
  3. **System 3 (Hybrid)**: Resolves "it" to the debit card from the chat history, retrieves the lost card policy ("freeze instantly in the app under Card Controls"), and synthesizes: *"Yes, Prabha, you can freeze your lost card instantly. Go to the app, tap Card Controls, and select Freeze."*
- **Thesis Proof**: Proves that the Hybrid system handles conversational flow and pronoun resolution, which are impossible for standalone recurrent models.

---

## 4. File Explanations: `.pt` and `.npy` Files

### What is the `saved_lstm.pt` file?
- **Purpose**: This is a PyTorch model file containing the trained weights and biases of your custom **IntentLSTM** neural network.
- **Why it is required**: To run the intent classifier in real-time, the Streamlit app loads these pre-trained weights. Training a neural network takes time; saving the weights allows the app to launch instantly without retraining.
- **Optimization**: We have optimized this file by scaling down the network's dimensions. It is now only **~1.1 MB** (down from 8.8 MB), making it fast to load and download.

### What about `.npy` files?
- **Purpose**: `.npy` files are NumPy binary arrays (often used for storing embeddings or raw vector arrays).
- **Why they are NOT needed**: Our RAG pipeline uses **ChromaDB**, which manages its own vector database storage directory. NumPy arrays are redundant, so we have eliminated them from the root codebase to keep the project clean.

---
*Created for MSc AI Thesis evaluation - National College of Ireland*
