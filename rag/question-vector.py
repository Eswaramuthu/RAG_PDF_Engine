import faiss
import numpy as np
import pickle
import os
from groq import Groq

# ✅ Set your Groq API key here
GROQ_API_KEY = YOUR_GROQ_API_KEY_HERE 

client = Groq(api_key=GROQ_API_KEY)


def ask_question(question, chunks, metadata, index, total_pages, vectorizer):
    try:
        # Get question embedding using same TF-IDF vectorizer
        query_vector = vectorizer.transform([question]).toarray().astype('float32')

        # Normalize
        norm = np.linalg.norm(query_vector)
        if norm > 0:
            query_vector = query_vector / norm

        # Search similar chunks
        scores, indices = index.search(query_vector, 3)

        # Show results
        print(f"🔍 Found {len(indices[0])} relevant chunks:")
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            page_num = metadata[idx]['estimated_page']
            source = metadata[idx].get('source', 'document')
            print(f"   Chunk {i + 1}: Score {score:.3f} ({source} Page {page_num})")

        # Build context
        context_parts = []
        for idx in indices[0]:
            chunk_text = chunks[idx]
            page_num = metadata[idx]['estimated_page']
            source = metadata[idx].get('source', 'document')
            context_parts.append(f"[{source} Page {page_num}]: {chunk_text}")

        context = '\n\n'.join(context_parts)

        # Get answer from Groq (LLaMA - FREE)
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": f"You are answering questions about a document collection of {total_pages} pages. Mention page numbers and source files when relevant."
                },
                {
                    "role": "user",
                    "content": f"Context: {context}\n\nQuestion: {question}\n\nAnswer based on the context:"
                }
            ]
        )
        return response.choices[0].message.content

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return None


def main():
    if not os.path.exists("vectors.index") or not os.path.exists("chunks.pkl"):
        print("❌ Vector database not found!")
        print("🔧 Please run 'pdf-vector.py' first.")
        return

    try:
        index = faiss.read_index("vectors.index")
        with open("chunks.pkl", "rb") as f:
            data = pickle.load(f)

        chunks = data['chunks']
        metadata = data['metadata']
        total_pages = data['total_pages']
        vectorizer = data['vectorizer']

        print(f"✅ Database loaded: {len(chunks)} chunks from {total_pages} pages")
    except Exception as e:
        print(f"❌ Error loading database: {str(e)}")
        return

    print("\n" + "=" * 60)
    print("🤖 RAG System Ready! Ask me questions about your PDF")
    print("💡 Type 'bye', 'quit', 'exit', or 'q' to exit")
    print("=" * 60)

    while True:
        question = input("\n❓ Your question: ").strip()

        if question.lower() in ['bye', 'quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break

        if not question:
            print("⚠️  Please enter a question!")
            continue

        print("🔍 Searching and generating answer...")
        answer = ask_question(question, chunks, metadata, index, total_pages, vectorizer)

        if answer:
            print(f"\n🤖 Answer: {answer}")
        else:
            print("❌ Couldn't generate an answer. Try a different question.")


if __name__ == "__main__":
    main()