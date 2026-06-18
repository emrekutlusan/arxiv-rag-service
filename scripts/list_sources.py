"""List unique paper sources stored in ChromaDB."""
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
col = client.get_or_create_collection("papers")

results = col.get(include=["metadatas"])
sources = sorted({m["source"] for m in results["metadatas"]})
print(f"{len(sources)} papers in collection:\n")
for s in sources:
    print(" ", s)
