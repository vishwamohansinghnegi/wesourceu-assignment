# Imports: PDF loader, text splitter, embeddings, vectorstore, LLM, prompts, structured outputs, etc.
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from pydantic import BaseModel, Field
from typing import List, Union
import json

# Load environment variables (API keys)
load_dotenv()

# Load PDF
loader = PyPDFLoader("ukpga_20250022_en.pdf")
docs = loader.load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n"], chunk_size=500, chunk_overlap=50
)
chunks = splitter.split_documents(docs)

# Create embeddings and vectorstore
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma(embedding_function=embeddings)
vectorstore.add_documents(chunks)

# Retriever for RAG
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# LLM (Groq Llama 3.3 model)
llm = init_chat_model(model="llama-3.3-70b-versatile", model_provider="groq")

# Structured output models
class SummaryOutput(BaseModel):
    summary: List[str]

class SectionsOutput(BaseModel):
    definitions: str
    obligations: str
    responsibilities: str
    eligibility: str
    payments: str
    penalties: str
    record_keeping: str

class RuleCheckOutput(BaseModel):
    rule: str
    status: str
    evidence: str
    confidence: Union[int, str]

# Structured LLMs
summary_llm = llm.with_structured_output(SummaryOutput)
sections_llm = llm.with_structured_output(SectionsOutput)
rules_llm = llm.with_structured_output(RuleCheckOutput)

# Prompts
summary_prompt = PromptTemplate(
    input_variables=["context"],
    template="""
Summarize the Universal Credit Act 2025 in 5–10 bullet points focusing on:
Purpose, Key definitions, Eligibility, Obligations, Enforcement elements.

Return only the bullet points.

CONTEXT:
{context}
"""
)

sections_prompt = PromptTemplate(
    input_variables=["context"],
    template="""
Extract the following fields from the Act:
definitions, obligations, responsibilities, eligibility, payments, penalties, record_keeping.

Return a paragraph for each.

CONTEXT:
{context}
"""
)

rule_prompt = PromptTemplate(
    input_variables=["context", "rule"],
    template="""
Check if this rule is satisfied by the Universal Credit Act 2025:

{rule}

Return fields:
rule, status (pass/fail), evidence, confidence (0–100, number only).

CONTEXT:
{context}
"""
)

# Helper to merge retrieved documents
def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

# RAG chains
summary_chain = retriever | format_docs | summary_prompt | summary_llm
sections_chain = retriever | format_docs | sections_prompt | sections_llm
rule_chain = (
    {"context": retriever | format_docs, "rule": RunnablePassthrough()}
    | rule_prompt
    | rules_llm
)

# Run Task 2
summary_output = summary_chain.invoke("Summarize Act")

# Run Task 3
sections_output = sections_chain.invoke("Extract sections")

# Rules for Task 4
rules = [
    "Act must define key terms",
    "Act must specify eligibility criteria",
    "Act must specify responsibilities of the administering authority",
    "Act must include enforcement or penalties",
    "Act must include payment calculation or entitlement structure",
    "Act must include record-keeping or reporting requirements"
]

# Run Task 4
rule_outputs = [rule_chain.invoke(r) for r in rules]

# Build final report
final_report = {
    "task_2_summary": summary_output.summary,
    "task_3_extracted_sections": sections_output.model_dump(),
    "task_4_rule_checks": [r.model_dump() for r in rule_outputs]
}

# Save
with open("final_report.json", "w") as f:
    json.dump(final_report, f, indent=2)

print("Final report saved as final_report.json")
print(json.dumps(final_report, indent=2))