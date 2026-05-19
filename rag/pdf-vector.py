import argparse
import faiss
import PyPDF2
import numpy as np
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

print("⏳ Setting up TF-IDF vectorizer (no download needed)...")
EMBEDDING_DIM = 1000  # TF-IDF dimension
INDEX_FILE = "vectors.index"
DB_FILE = "chunks.pkl"


def load_existing_database():
    if not os.path.exists(INDEX_FILE) or not os.path.exists(DB_FILE):
        return None

    try:
        with open(DB_FILE, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        print(f"❌ Failed to load existing database: {e}")
        return None


def save_database(chunks, metadata, total_pages, vectorizer):
    print("💾 Saving to files...")
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    embeddings = vectorizer.transform(chunks).toarray().astype('float32')

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    embeddings = embeddings / norms

    index.add(embeddings)
    faiss.write_index(index, INDEX_FILE)

    with open(DB_FILE, "wb") as f:
        pickle.dump({
            'chunks': chunks,
            'metadata': metadata,
            'total_pages': total_pages,
            'vectorizer': vectorizer
        }, f)

    return index, embeddings


def pdf_to_vectors(pdf_path, append=False):
    # Read PDF
    print(f"📄 Reading PDF: {pdf_path}")
    with open(pdf_path, 'rb') as f:
        pdf_reader = PyPDF2.PdfReader(f)
        pdf_total_pages = len(pdf_reader.pages)

        page_texts = []
        for page_num, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            page_texts.append({
                'text': page_text,
                'page_number': page_num + 1
            })

        text = ''.join([p['text'] for p in page_texts])

    print(f"📊 Total pages: {pdf_total_pages}")
    print(f"📊 Total text length: {len(text):,} characters")
    print(f"📊 Average characters per page: {len(text) // pdf_total_pages:,}")

    # Create chunks with page tracking
    chunks = []
    chunk_metadata = []
    document_name = os.path.basename(pdf_path)

    for i in range(0, len(text), 400):
        chunk_text = text[i:i + 500]
        chunks.append(chunk_text)
        estimated_page = min((i // (len(text) // pdf_total_pages)) + 1, pdf_total_pages)
        chunk_metadata.append({
            'start_pos': i,
            'estimated_page': estimated_page,
            'source': document_name
        })

    print(f"✂️  Created {len(chunks)} chunks")

    if append:
        existing_data = load_existing_database()
        if existing_data:
            print("🔁 Appending new PDF to existing vector database...")
            all_chunks = existing_data['chunks'] + chunks
            all_metadata = existing_data['metadata'] + chunk_metadata
            total_pages = existing_data.get('total_pages', 0) + pdf_total_pages
        else:
            print("⚠️ Existing database not found. Creating a new one.")
            all_chunks = chunks
            all_metadata = chunk_metadata
            total_pages = pdf_total_pages
    else:
        all_chunks = chunks
        all_metadata = chunk_metadata
        total_pages = pdf_total_pages

    print("🔄 Getting embeddings using TF-IDF (fast, local)...")
    vectorizer = TfidfVectorizer(max_features=EMBEDDING_DIM)
    vectorizer.fit(all_chunks)

    index, embeddings = save_database(all_chunks, all_metadata, total_pages, vectorizer)

    print("✅ Vector database created successfully!")
    print(f"📁 Files saved: {INDEX_FILE}, {DB_FILE}")
    print(f"📊 Vector shape: {embeddings.shape}")

    return embeddings, all_chunks


def main():
    parser = argparse.ArgumentParser(description="Create a PDF vector database from a PDF file.")
    parser.add_argument("--pdf", help="Path to the PDF file to vectorize.")
    parser.add_argument("--append", action="store_true", help="Append this PDF to the existing vector database.")
    args = parser.parse_args()

    if args.pdf:
        pdf_file = args.pdf
    else:
        pdf_file = input("📄 Please enter the PDF file path: ").strip()

    if not pdf_file:
        print("❌ No PDF file provided. Exiting.")
        return

    pdf_file = os.path.expanduser(pdf_file)
    if not os.path.isfile(pdf_file):
        print(f"❌ File not found: {pdf_file}")
        return

    embeddings, chunks = pdf_to_vectors(pdf_file, append=args.append)
    print("\n🎉 Setup complete! Now run 'question-vector.py' to chat with your PDF!")


if __name__ == "__main__":
    main()