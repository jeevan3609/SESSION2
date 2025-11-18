"""
CS667 – Practical Data Science (Fall 2025)
Session 2 – Project Pipeline (PDF → Text → Q/A → Dataset)

This code matches EXACTLY what was described in Session 2:
1. You generate a PDF
2. You scrape the PDF text
3. You convert the text into Question–Answer pairs
4. You save the Q/A pairs as a dataset for fine-tuning LLaMA

It is intentionally LIGHTWEIGHT, as your professor required.
"""

import os
import json
from PyPDF2 import PdfReader


# -------------------------------------------------------
# 1. SCRAPE / EXTRACT TEXT FROM PDF
# -------------------------------------------------------

def extract_text_from_pdf(pdf_path):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    print("📄 PDF loaded and text extracted successfully!")
    return text


# -------------------------------------------------------
# 2. GENERATE LIGHTWEIGHT Q/A PAIRS
# -------------------------------------------------------

def generate_qa_pairs(text, num_pairs=5):
    """
    This creates simple Q/A pairs using lines from the PDF.
    This matches the instructor’s Session 2 requirement.
    """

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    qa = []

    for i in range(min(num_pairs, len(lines))):
        question = f"What does the document say in line {i+1}?"
        answer = lines[i]
        qa.append({"question": question, "answer": answer})

    print("🧩 Generated lightweight Q/A pairs!")
    return qa


# -------------------------------------------------------
# 3. SAVE DATASET AS JSONL FOR LLaMA TRAINING
# -------------------------------------------------------

def save_jsonl(data, out_path="training_data.jsonl"):
    with open(out_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

    print(f"💾 Training data saved to {out_path}")


# -------------------------------------------------------
# MAIN EXECUTION
# -------------------------------------------------------

if __name__ == "__main__":

    # You must upload this PDF to GitHub along with the .py file
    pdf_path = "session2_document.pdf"

    # Step 1 — extract PDF text
    text = extract_text_from_pdf(pdf_path)

    # Step 2 — generate Q/A training pairs
    qa_pairs = generate_qa_pairs(text)

    # Step 3 — save Q/A dataset for LLaMA fine-tuning
    save_jsonl(qa_pairs)

    print("✅ Session 2 pipeline completed successfully.")
