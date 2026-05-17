# 📄 pdf-rag-pipeline

A **Retrieval-Augmented Generation (RAG)** system that lets you chat with any PDF document using **FAISS vector search** and **Groq LLM** — completely free to run.

---

## 🧠 How It Works

```
PDF File
   │
   ▼
Extract Text (PyPDF2)
   │
   ▼
Split into Chunks
   │
   ▼
TF-IDF Vectorization (scikit-learn)
   │
   ▼
Store in FAISS Index
   │
   ▼
User Question ──► Vectorize ──► Search FAISS ──► Top Chunks
                                                      │
                                                      ▼
                                              Groq LLM (LLaMA)
                                                      │
                                                      ▼
                                                   Answer ✅
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| PDF Parsing | `PyPDF2` |
| Text Vectorization | `scikit-learn` (TF-IDF) |
| Vector Database | `FAISS` (Facebook AI) |
| LLM / Answer Generation | `Groq API` (LLaMA 3.1) |
| Language | `Python 3.x` |

---

## 📁 Project Structure

```
pdf-rag-pipeline/
├── pdf-vector.py        # Step 1: Convert PDF to vector database
├── question-vector.py   # Step 2: Ask questions about the PDF
├── .env                 # API key (never commit this!)
├── .gitignore           # Ignores .env, vectors, chunks
├── requirements.txt     # All dependencies
└── README.md            # You are here
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/pdf-rag-pipeline.git
cd pdf-rag-pipeline
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Set Your Groq API Key
Create a `.env` file in the project root:
```
GROQ_API_KEY=gsk_your_key_here
```
Get your free API key at 👉 [console.groq.com](https://console.groq.com)

### 4. Add Your PDF
Place your PDF file in the project folder and update the filename in `pdf-vector.py`:
```python
pdf_file = "your_document.pdf"
```

---

## 🚀 Usage

### Step 1 — Build the Vector Database
```bash
python pdf-vector.py
```

Output:
```
⏳ Setting up TF-IDF vectorizer...
📄 Reading PDF: your_document.pdf
📊 Total pages: 136
✂️  Created 212 chunks
🗂️  Creating FAISS index...
✅ Vector database created successfully!
```

### Step 2 — Ask Questions
```bash
python question-vector.py
```

Output:
```
✅ Database loaded: 212 chunks from 136 pages
============================================================
🤖 RAG System Ready! Ask me questions about your PDF
❓ Your question: What is tokenization?
🤖 Answer: Tokenization is the process of...
```

---

## 📦 Requirements

```
faiss-cpu
PyPDF2
numpy
scikit-learn
groq
python-dotenv
```

Install all with:
```bash
pip install -r requirements.txt
```

---

## 🔒 Security

- Never commit your `.env` file
- The `.gitignore` is set up to protect your API key
- `vectors.index` and `chunks.pkl` are also ignored (large binary files)

---

## 💡 Key Concepts Demonstrated

- **RAG (Retrieval-Augmented Generation)** architecture
- **TF-IDF vectorization** for semantic text search
- **FAISS** for efficient similarity search
- **LLM integration** via Groq API
- **Chunking strategy** for large document processing
- **Cosine similarity** for vector matching

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first.

---

## 📄 License

MIT License — feel free to use this in your own projects.

---

