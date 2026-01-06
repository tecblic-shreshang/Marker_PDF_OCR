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
OLLAMA_MODEL = "gemma3:4b"
FALLBACK_MODELS = ["llama3.2:1b"]
GENERATE_TIMEOUT = 1100
OUTPUT_DIR = r"C:/Marker_PDF"

 
# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("document_scraper")


def extract_json_from_text(text):
    """
    Extract JSON from text that might contain markdown, explanations, or other text.
    Tries multiple strategies to find valid JSON.
    """
    # Strategy 1: Remove markdown code fences
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    
    # Strategy 2: Try to find JSON object boundaries
    # Look for the first { and last }
    start_idx = cleaned.find('{')
    end_idx = cleaned.rfind('}')
    
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        json_str = cleaned[start_idx:end_idx + 1]
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass
    
    # Strategy 3: Try the whole cleaned text
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    
    # Strategy 4: Remove common prefix/suffix text
    lines = cleaned.split('\n')
    json_lines = []
    in_json = False
    
    for line in lines:
        if line.strip().startswith('{'):
            in_json = True
        if in_json:
            json_lines.append(line)
        if line.strip().endswith('}') and in_json:
            break
    
    if json_lines:
        try:
            return json.loads('\n'.join(json_lines))
        except json.JSONDecodeError:
            pass
    
    # If all strategies fail, raise an error with the cleaned text
    raise json.JSONDecodeError(
        f"Could not extract valid JSON. Cleaned text:\n{cleaned[:500]}...",
        cleaned,
        0
    )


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

 
# LLM Structuring (Enhanced with better JSON extraction)
def structure_with_ollama(markdown_file, model):
    logger.info("Step 2: Extracting structured data (model=%s)", model)

    markdown_content = markdown_file.read_text(encoding="utf-8")

    prompt = f"""
    
You are a precise document data extractor. Extract structured data following these critical rules:
 
## MERGED CELL DETECTION (CRITICAL):
- When extracting tables, LOOK at the image to detect cells that SPAN multiple rows
- A cell spanning multiple rows = PARENT element (appears ONCE)
- Rows under that spanning cell = CHILD elements (nested under parent)
- **VISUAL COUNT RULE**: Count how many times a value appears visually in the image. Output that EXACT count - no more, no less.
- If a value appears ONCE visually but spans N rows → output it ONCE containing N nested children
- NEVER repeat a parent value for each child row
 
## STRUCTURE ADAPTATION:
For tables with merged/spanning cells, use nested structure:
{{
  "parent_field_value": "value appearing once",
  "items": [ {{child1}}, {{child2}}, ... ]
}}
 
For flat tables without merged cells, use flat structure:
[ {{row1}}, {{row2}}, ... ]
 
## OUTPUT SCHEMA:
{{
    "document_name": "string",
    "contract_start": "DD/MM/YYYY or null",
    "contract_end": "DD/MM/YYYY or null",
    "business_activity": "array - structure adapts based on table layout detected in image",
    "key_dates": [{{ "title": "string", "date": "DD/MM/YYYY" }}]
}}
 
## VERIFICATION:
Before outputting, verify each table element:
1. How many times does this value VISUALLY appear in the image?
2. Does my output match that count exactly?
3. Are parent-child relationships from merged cells preserved?
 
## Document Content:
{markdown_content}
 
Use markdown for text values, images for structure/layout verification.
Return ONLY valid JSON - no explanations or code fences.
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

    # Save raw response for debugging
    debug_file = markdown_file.with_suffix('.llm_response.txt')
    debug_file.write_text(raw, encoding='utf-8')
    logger.info("Raw LLM response saved to: %s", debug_file)

    logger.info("Parsing JSON from LLM response")
    
    try:
        structured_data = extract_json_from_text(raw)
        logger.info("Successfully extracted JSON")
        return structured_data
    except json.JSONDecodeError as e:
        logger.error("Failed to parse JSON: %s", e)
        logger.error("First 500 chars of response: %s", raw[:500])
        raise
 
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
                    logger.warning(f"Missing field '{field}' in business_activity[{idx}]")
    
    logger.info("Validation passed")

 
# Main
def main():
    if len(sys.argv) < 2:
        logger.error("Usage: python normalized_pdf_to_json.py <pdf_file>")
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
    logger.info("Step 1 completed: PDF successfully converted to Markdown at %s", md_file)

    structured = None
    for model in [OLLAMA_MODEL] + FALLBACK_MODELS:
        try:
            logger.info("Attempting extraction with model: %s", model)
            structured = structure_with_ollama(md_file, model)
            logger.info("Successfully extracted with model: %s", model)
            break
        except requests.exceptions.ReadTimeout:
            logger.warning("Model timeout: %s", model)
        except json.JSONDecodeError as e:
            logger.warning("JSON parsing failed with model %s: %s", model, e)
        except Exception as e:
            logger.warning("Unexpected error with model %s: %s", model, e)
    
    if structured is None:
        logger.error("All models failed to extract valid JSON")
        sys.exit(1)

    try:
        validate(structured)
    except Exception as e:
        logger.warning("Validation issues: %s", e)

    json_file = md_file.with_suffix(".json")
    json_file.write_text(
        json.dumps(structured, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    logger.info("Pipeline complete")
    logger.info("Output JSON: %s", json_file)
    logger.info("Document: %s", structured.get("document_name", "Unknown"))

if __name__ == "__main__":
    main()