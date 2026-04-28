# ollama_llm|
📄 AI Document Question Answering System (RAG + LLM)

An interactive **AI-powered Document Question Answering System** that allows users to query multiple PDF documents and receive **context-aware answers using a local LLM**.

This project implements a complete **RAG (Retrieval-Augmented Generation) pipeline** using semantic search, FAISS, and Ollama.

---

## 🚀 Features

- 📥 Load and process multiple PDF documents  
- ✂️ Sentence-level text extraction  
- 🧠 **Semantic chunking with overlap** for better context retention  
- 🧠 Generate embeddings using **Sentence Transformers**  
- ⚡ Fast retrieval using **FAISS vector database**  
- 🤖 Answer generation using **Local LLM (Ollama - LLaMA 3)**  
- 💬 Context-aware and human-like responses  
- 🌐 (Optional) Streamlit UI for interactive usage  

---

## 🛠️ Tech Stack

- Python  
- Sentence Transformers  
- FAISS  
- Ollama (LLaMA 3 / Mistral)  
- NumPy  
- NLTK  
- PyPDF2  
- Streamlit (for UI)  

---

## ⚙️ How It Works

1. Load PDF documents and extract text  
2. Split text into sentences  
3. Generate sentence embeddings  
4. Create **semantic chunks with overlap**:
   - Group similar sentences  
   - Preserve context using overlap  
5. Convert chunks into embeddings  
6. Store embeddings in **FAISS index**  
7. Convert user query into embedding  
8. Retrieve **Top-K relevant chunks**  
9. Pass retrieved context to **LLM (Ollama)**  
10. Generate final answer  

---

## ▶️ How to Run

### 1. Clone Repository
```bash
git clone https://github.com/Prem507/Advanced-NLP.git
cd Advanced-NLP
2. Install Dependencies
pip install nltk numpy faiss-cpu sentence-transformers PyPDF2 ollama scikit-learn streamlit
3. Install Ollama & Model

Download Ollama:
https://ollama.com

Then run:

ollama pull llama3
4. Run Application

CLI Version:

python main.py

Streamlit UI:

streamlit run app.py
💡 Example

Input:

What is leave policy?

Output:

Employees are entitled to leave as per company policy. 
Leave must be approved by the manager...
📂 Project Structure
Advanced-NLP/
│── data/ (PDF files)
│── app.py (Streamlit UI)
│── main.py (CLI RAG system)
│── README.md
📈 Key Improvements
Keyword search → Semantic search (embeddings)
Fixed chunking → Semantic chunking + overlap
Linear search → FAISS vector search
Extractive summary → LLM-based answer generation
CLI → Interactive UI (Streamlit)
📈 Future Improvements
Add source citation (file + page number)
Allow PDF upload via UI
Improve prompt engineering for better answers
Deploy on Streamlit Cloud / AWS
Add chat memory with context awareness
👨‍💻 Author

Prem Chandh
Aspiring Generative AI Engineer
GitHub: https://github.com/Prem507

⭐ Summary

This project demonstrates how to build a production-style RAG system using semantic search, FAISS, and a local LLM, forming the foundation for real-world Generative AI applications.
