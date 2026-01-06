#!/usr/bin/env python3
import json
import sys
import subprocess
import requests
import logging
import re
from pathlib import Path

OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3-vl:235b-cloud"
FALLBACK_MODELS = ["gemma3:4b", "llama3.2:1b"]
GENERATE_TIMEOUT = 1100
OUTPUT_DIR = r"C:/Marker_PDF"
 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("document_scraper")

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

 
# LLM Structuring 
def structure_with_ollama(markdown_file, model):
    logger.info("Step 2: Extracting structured data (model=%s)", model)

    markdown_content = markdown_file.read_text(encoding="utf-8")

    prompt = f"""
Understand the context of the data passed well here and then respond accordingly. Here as per table structure maintain uniformity over the cols and fields of data in this.
 
Give me all the business activities and the key dates in this pydantic form in json form output class:
 
DocumentScraper(BaseModel):
    Scraps Crucial Information from the Business Documents
    - document_name: str = Field(description="Name of the Document")
    - contract_start: str|None = Field(description="Start date of the contract in DD/MM/YYYY format only.")
    - contract_end: str|None = Field(description="End date of the contract in DD/MM/YYYY format only.")
    - business_activity: list[dict]|None = Field(description="Business activity described in the document. Contains assets, yes/no, sites info, Single/Multi Site and others as well. So Do not Guess anything in this, So Sensitive information.")
    - key_dates: Optional[list[dict]] = Field(default=None, description="Any other key dates mentioned in the document in DD/MM/YYYY format Strictly with title of date.")
 
Strictly follow the above pydantic schema for output JSON generation itself. Extract the required fields and return ONLY valid JSON that exactly matches the schema. Do not add explanations, code fences, or extra text.
 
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
 
, Use the above data and schema actual text based groudning , but u have to consdier the images too , wchih i am passing to you for better understnding the complex patterns of tables.
 
- which might not be efficiently handled by OCR text , so u learn text from markdown passed above and for ensuring the correct json output with all the field , use images as grouding truth of layout only .
 
Verify each and every text line with image's pixel data and based on that only you give the answers back to me , as your small mistake can cost me a lot .
 
 
After checking both of them u revert me back with a proper json itself only ."""

    try:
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
        
        # Logging the raw response for debugging
        logger.info("Raw LLM response length: %d characters", len(raw))
        if len(raw) < 200:
            logger.warning("Response seems too short: %s", raw[:200])
        
        # Saving the raw response for debugging
        debug_file = markdown_file.with_suffix(".debug.txt")
        debug_file.write_text(raw, encoding="utf-8")
        logger.info("Raw response saved to: %s", debug_file)

        # cleanup - removing the markdown code blocks
        raw = re.sub(r"```(?:json)?", "", raw).strip()
        raw = re.sub(r"```", "", raw).strip()
        
        #  finding the JSON object in the response
        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if json_match:
            raw = json_match.group(0)
            logger.info("Extracted JSON from response")
        else:
            logger.error("No JSON object found in response")
            raise ValueError("No valid JSON found in LLM response")

        logger.info("Parsing JSON response")
        return json.loads(raw)
        
    except json.JSONDecodeError as e:
        logger.error("JSON parsing failed: %s", e)
        logger.error("Problematic content (first 500 chars): %s", raw[:500])
        raise
    except Exception as e:
        logger.error("Error during LLM call: %s", e)
        raise

 
# Validation - Fixed to handle null values properly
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
    
    # Validating business_activity structure if present and not null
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

    structured = None
    for model in [OLLAMA_MODEL] + FALLBACK_MODELS:
        try:
            logger.info("Attempting with model: %s", model)
            structured = structure_with_ollama(md_file, model)
            logger.info("Successfully extracted data with model: %s", model)
            break
        except requests.exceptions.ReadTimeout:
            logger.warning("Model timeout: %s", model)
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning("Model failed to produce valid JSON: %s - %s", model, e)
        except Exception as e:
            logger.warning("Model failed: %s - %s", model, e)
    
    if structured is None:
        logger.error("All models failed to produce valid output")
        sys.exit(1)

    # Optionally validating the structured data

    json_file = md_file.with_suffix(".json")
    json_file.write_text(
        json.dumps(structured, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    logger.info("Pipeline complete")
    logger.info("Output JSON: %s", json_file)

if __name__ == "__main__":
    main()