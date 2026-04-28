import PyPDF2
import nltk
import numpy as np
import faiss
import ollama

from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


nltk.download('punkt')

model = SentenceTransformer('all-MiniLM-L6-v2')

files = [
    r"D:\Desktop\CSV\AnnualHealthCheck.pdf",
    r"D:\Desktop\CSV\LeavePolicy.pdf",
    r"D:\Desktop\CSV\NoticePeriod.pdf",
    r"D:\Desktop\CSV\OfficeTime.pdf",
    r"D:\Desktop\CSV\Separation.pdf",
    r"D:\Desktop\CSV\Travel.pdf",
    r"D:\Desktop\CSV\USA_Employee_Handbook-Freely_Available.pdf"
]


documents = []
for file in files:
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    documents.append(text)

print("Documents Loaded:", len(documents))


sentences = []
for doc in documents:
    sentences.extend(sent_tokenize(doc))

print("Total Sentences:", len(sentences))

# -----------------------------
# SEMANTIC CHUNKING + OVERLAP
# -----------------------------
sentence_embeddings = model.encode(sentences)

chunks = []
current_chunk = [sentences[0]]

similarity_threshold = 0.7
overlap_size = 1

for i in range(1, len(sentences)):
    sim = cosine_similarity(
        [sentence_embeddings[i - 1]],
        [sentence_embeddings[i]]
    )[0][0]

    if sim > similarity_threshold:
        current_chunk.append(sentences[i])
    else:
        chunks.append(" ".join(current_chunk))
        current_chunk = current_chunk[-overlap_size:] + [sentences[i]]

if current_chunk:
    chunks.append(" ".join(current_chunk))

print("Total Chunks:", len(chunks))


chunk_embeddings = model.encode(chunks)
embeddings = np.array(chunk_embeddings).astype("float32")

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("FAISS Index Ready")

def generate_answer(context, query):
    prompt = f"""
You are an AI assistant. Answer ONLY from the given context.

If the answer is not present, say "Not found".

Context:
{context}

Question:
{query}

Answer:
"""

    response = ollama.chat(
        model="llama3",   # or "mistral"
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]

while True:
    query = input("\nAsk Question (type 'exit' to quit): ")

    if query.lower() == "exit":
        break

    query_embedding = model.encode([query])
    query_vector = np.array(query_embedding).astype("float32")

    distances, indices = index.search(query_vector, 3)

    # Combine top chunks
    context = ""
    for idx in indices[0]:
        context += " " + chunks[idx]

    print("\n Context Retrieved\n")

    # Generate final answer
    answer = generate_answer(context, query)

    print("\n Final Answer:\n")
    print(answer)