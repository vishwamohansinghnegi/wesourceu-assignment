# WESOURCEU_ASSIGNMENT - Legal Document RAG Analyzer

## Overview
This project implements a Retrieval-Augmented Generation (RAG) system to analyze the *Universal Credit Act 2025*. Built with **LangChain**, **ChromaDB**, and **Groq (Llama 3.3)**, the tool automates the extraction of legal insights. It ingests PDF documents to perform summarization, section extraction, and compliance rule validation, exporting the results into a structured JSON report.

## Features
* **PDF Ingestion:** efficient loading and chunking of legal text.
* **Vector Search:** Semantic retrieval using HuggingFace embeddings and ChromaDB.
* **Structured Output:** Uses Pydantic models to enforce valid JSON schema for:
  * **Task 2:** Key point summarization (Purpose, Eligibility, Obligations).
  * **Task 3:** Extraction of specific sections (Definitions, Penalties, etc.).
  * **Task 4:** Automated rule compliance checking with confidence scores.

## Project Structure
```text
WESOURCEU_ASSIGNMENT/
├── main.py                    # Core RAG pipeline script
├── requirements.txt           # Python dependencies
├── ukpga_20250022_en.pdf      # Source PDF document
├── final_report.json          # Generated JSON output
├── .env                       # Environment variables (Excluded from version control)
└── README.md                  # Project documentation
````

## Setup Instructions

### 1\. Clone & Environment Setup

Ensure you have Python 3.10+ installed.

```bash
# Create a virtual environment
python -m venv myenv

# Activate the environment
# Windows:
myenv\Scripts\activate
# Mac/Linux:
source myenv/bin/activate
```

### 2\. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3\. Configuration

Create a `.env` file in the root directory and add your Groq API key and HuggingFace Token:

```ini
GROQ_API_KEY=your_api_key_here
HUGGINGFACEHUB_API_TOKEN=your_token_here
```

## Usage

Run the main script to process the PDF and generate the report:

```bash
python main.py
```

## Output

The script generates `final_report.json` containing:

  * **Summary:** High-level bullet points of the Act.
  * **Extracted Sections:** Detailed text for defined categories (e.g., Payments, Record Keeping).
  * **Rule Checks:** Validation results for specific compliance rules.

## Dependencies

  * `langchain` & `langchain-community`
  * `langchain-huggingface`
  * `langchain-chroma`
  * `langchain-groq`
  * `pypdf`
  * `python-dotenv`
  * `sentence-transformers`
