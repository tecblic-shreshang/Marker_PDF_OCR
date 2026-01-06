#!/usr/bin/env python3
import json
import sys
import subprocess
import requests
import logging
import re
from pathlib import Path

 
# Configuration
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3-vl:235b-cloud"
FALLBACK_MODELS = ["gemma3:4b", "llama3.2:1b"]
GENERATE_TIMEOUT = 1100
OUTPUT_DIR = r"C:/Marker_PDF"

 
# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("document_scraper")

 
# Ollama Check
def check_ollama():
    logger.info("Checking Ollama availability")
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        r.raise_for_status()
        logger.info("Ollama is reachable")
        return True
    except Exception as e:
        logger.error("Ollama not reachable: %s", e)
        return False

 
# Marker to Markdown
def run_marker(pdf_path):
    logger.info("Step 1: Converting PDF to Markdown using Marker")

    cmd = [
        "marker_single",
        pdf_path,
        "--force_ocr",
        "--use_llm",
        "--llm_service", "marker.services.ollama.OllamaService",
        "--ollama_base_url", OLLAMA_BASE_URL,
        "--ollama_model", OLLAMA_MODEL,
        "--output_dir", OUTPUT_DIR
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error("Marker failed\n%s", result.stderr)
        sys.exit(1)

    pdf_name = Path(pdf_path).stem
    md_direct = Path(OUTPUT_DIR) / f"{pdf_name}.md"
    md_nested = Path(OUTPUT_DIR) / pdf_name / f"{pdf_name}.md"
    md_file = md_nested if md_nested.exists() else md_direct

    if not md_file.exists():
        logger.error("Markdown file not found")
        sys.exit(1)

    logger.info("Markdown created: %s", md_file)
    return md_file

 
# LLM Structuring (Schema Embedded in Prompt)
def structure_with_ollama(markdown_file, model):
    logger.info("Step 2: Extracting structured data (model=%s)", model)

    markdown_content = markdown_file.read_text(encoding="utf-8")

    prompt = f"""
Understand the document content carefully, including tables, section headers, and grouped rows.

IMPORTANT TABLE HANDLING RULE:
If a table contains a section or group header (for example: "Research & Analysis") that applies to multiple rows beneath it, treat that header as the business activity name and PROPAGATE it into every corresponding business_activity object until a new section header appears.

Do NOT fabricate information. However, include best-effort extracted text exactly as it appears in the document, even if it is partially uncertain or appears as a header rather than a row value.

Extract all business activities and key dates and return them strictly in the following Pydantic-based JSON schema.

Each business_activity item MUST represent one row of the table and SHOULD include:
- the business activity name (e.g., "Research & Analysis") if present as a section or row-group header
- asset details
- site information (Single/Multi Site)
- number of instruments
- years of history

Strictly follow the schema for JSON generation. 
Return ONLY valid JSON that exactly matches the schema.
Do not include explanations, markdown, or extra text.



JSON Schema:
{{
    "type": "object",
    "properties": {{
        "document_name": {{ "type": "string" }},
        "contract_start": {{ "type": ["string", "null"] }},
        "contract_end": {{ "type": ["string", "null"] }},
        "business_activity": {{
            "type": "array",
            "items": {{
                "type": "object",
                "additionalProperties": {{
                    "type": ["string", "number", "boolean", "null"]
                }}
            }}
        }},
        "key_dates": {{
            "type": "array",
            "items": {{
                "type": "object",
                "properties": {{
                    "title": {{ "type": "string" }},
                    "date": {{ "type": "string" }}
                }},
                "required": ["title", "date"]
            }}
        }}
    }},
    "required": ["document_name", "contract_start", "contract_end", "business_activity", "key_dates"]
}}

Document Content:
{markdown_content}
"""

    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 4096
            }
        },
        timeout=GENERATE_TIMEOUT
    )

    response.raise_for_status()
    raw = response.json().get("response", "")

    # cleanup
    raw = re.sub(r"```(?:json)?|```", "", raw).strip()

    logger.info("LLM response received, parsing JSON")
    return json.loads(raw)
 
# Validation (Fixed to handle null values properly)
def validate(data):
    logger.info("Validating output against required fields")

    required = [
        "document_name",
        "contract_start",
        "contract_end",
        "business_activity",
        "key_dates"
    ]

    for field in required:
        if field not in data:
            raise ValueError(f"Missing required field: {field}")
    
    # Validate business_activity structure if present and not null
    if data.get("business_activity") is not None:
        for idx, activity in enumerate(data["business_activity"]):
            required_activity_fields = [
                "business_activity_category",
                "asset",
                "site_type",
                "number_of_instruments",
                "years_of_history",
                "activity_type"
            ]
            for field in required_activity_fields:
                if field not in activity:
                    raise ValueError(f"Missing field '{field}' in business_activity[{idx}]")
    
    logger.info("Validation passed")

 
# Main
def main():
    if len(sys.argv) < 2:
        logger.error("Usage: python pipeline_pdf_to_json.py <pdf_file>")
        sys.exit(1)

    pdf_path = sys.argv[1]

    if not Path(pdf_path).exists():
        logger.error("File not found: %s", pdf_path)
        sys.exit(1)

    logger.info("Document Scraper Pipeline Started")

    if not check_ollama():
        sys.exit(1)

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    md_file = run_marker(pdf_path)

    for model in [OLLAMA_MODEL] + FALLBACK_MODELS:
        try:
            structured = structure_with_ollama(md_file, model)
            break
        except requests.exceptions.ReadTimeout:
            logger.warning("Model timeout: %s", model)
    else:
        logger.error("All models failed")
        sys.exit(1)

    # validate(structured)

    json_file = md_file.with_suffix(".json")
    json_file.write_text(
        json.dumps(structured, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    logger.info("Pipeline complete")
    logger.info("Output JSON: %s", json_file)

if __name__ == "__main__":
    main()