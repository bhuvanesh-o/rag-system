# main.py
# Entry point - run this to use the RAG system

from src.pipeline import RAGPipeline

# Initialize with your PDF
rag = RAGPipeline("data/paper.pdf")

# Ask questions
rag.ask("What is the main contribution of this paper?")
rag.ask("What datasets were used in the experiments?")
rag.ask("What are the limitations of this approach?")

# Or interactive mode
print("\n=== Chat with your PDF ===")
print("Type 'quit' to exit\n")

while True:
    question = input("Your question: ").strip()
    if question.lower() in ["quit", "exit", "q"]:
        break
    if question:
        rag.ask(question)
