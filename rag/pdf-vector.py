import faiss
import PyPDF2
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

print("⏳ Setting up TF-IDF vectorizer (no download needed)...")
EMBEDDING_DIM = 1000  # TF-IDF dimension


def pdf_to_vectors(pdf_path):
    # Read PDF
    print(f"📄 Reading PDF: {pdf_path}")
    with open(pdf_path, 'rb') as f:
        pdf_reader = PyPDF2.PdfReader(f)
        total_pages = len(pdf_reader.pages)

        page_texts = []
        for page_num, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            page_texts.append({
                'text': page_text,
                'page_number': page_num + 1
            })

        text = ''.join([p['text'] for p in page_texts])

    print(f"📊 Total pages: {total_pages}")
    print(f"📊 Total text length: {len(text):,} characters")
    print(f"📊 Average characters per page: {len(text) // total_pages:,}")

    # Create chunks with page tracking
    chunks = []
    chunk_metadata = []

    for i in range(0, len(text), 400):
        chunk_text = text[i:i + 500]
        chunks.append(chunk_text)
        estimated_page = min((i // (len(text) // total_pages)) + 1, total_pages)
        chunk_metadata.append({
            'start_pos': i,
            'estimated_page': estimated_page
        })

    print(f"✂️  Created {len(chunks)} chunks")

    # Get embeddings using TF-IDF (FREE, no internet, no download!)
    print("🔄 Getting embeddings using TF-IDF (fast, local)...")
    vectorizer = TfidfVectorizer(max_features=EMBEDDING_DIM)
    embeddings = vectorizer.fit_transform(chunks).toarray()
    embeddings = embeddings.astype('float32')

    # Normalize for cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    embeddings = embeddings / norms

    # Create FAISS index
    print("🗂️  Creating FAISS index...")
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(embeddings)

    # Save to files
    print("💾 Saving to files...")
    faiss.write_index(index, "vectors.index")
    with open("chunks.pkl", "wb") as f:
        pickle.dump({
            'chunks': chunks,
            'metadata': chunk_metadata,
            'total_pages': total_pages,
            'vectorizer': vectorizer
        }, f)

    print("✅ Vector database created successfully!")
    print(f"📁 Files saved: vectors.index, chunks.pkl")
    print(f"📊 Vector shape: {embeddings.shape}")

    return embeddings, chunks


if __name__ == "__main__":
    pdf_file = "NLP_Book.pdf"
    embeddings, chunks = pdf_to_vectors(pdf_file)
    print("\n🎉 Setup complete! Now run 'question-vector.py' to chat with your PDF!")