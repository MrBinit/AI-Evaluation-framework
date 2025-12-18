from pathlib import Path
from langchain_pymupdf4llm import PyMuPDF4LLMLoader

PDF_PATH = Path("/Users/mrbinit/Desktop/agents-as-evaluator/documents/Baneshwor.pdf")
OUTPUT_MD_PATH = Path("/Users/mrbinit/Desktop/agents-as-evaluator/documents/output.md")

loader = PyMuPDF4LLMLoader(
    str(PDF_PATH),
    mode="single",  # single text flow (recommended for Markdown)
)

docs = loader.load()

if not docs:
    raise RuntimeError("No content extracted from PDF.")
markdown_text = docs[0].page_content

OUTPUT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_MD_PATH.write_text(markdown_text, encoding="utf-8")

print(f"✅ PDF extracted to Markdown successfully:")
print(f"📄 Output file: {OUTPUT_MD_PATH}")
print(f"📑 Total pages: {docs[0].metadata.get('total_pages')}")
