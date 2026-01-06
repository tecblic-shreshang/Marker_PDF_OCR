#!/usr/bin/env python3
import json
import sys
import subprocess
import requests
import logging
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from datetime import datetime
import time

 
# Configuration
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "gemma3:4b"
FALLBACK_MODELS = ["llama3.2:1b"]
GENERATE_TIMEOUT = 1100
OUTPUT_DIR = r"C:/Marker_PDF"
MAX_WORKERS = 4  # Adjust based on your CPU cores

 
# Enhanced Logging with thread info
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(threadName)-15s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("document_scraper")

# Thread-safe counter for progress tracking
class ProgressTracker:
    def __init__(self):
        self.lock = threading.Lock()
        self.current_step = ""
        self.step_start_time = None
        
    def start_step(self, step_name):
        with self.lock:
            self.current_step = step_name
            self.step_start_time = time.time()
            logger.info("="*80)
            logger.info("STARTING: %s", step_name)
            logger.info("="*80)
    
    def end_step(self, step_name, success=True):
        with self.lock:
            elapsed = time.time() - self.step_start_time if self.step_start_time else 0
            status = "✓ COMPLETED" if success else "✗ FAILED"
            logger.info("="*80)
            logger.info("%s: %s (%.2f seconds)", status, step_name, elapsed)
            logger.info("="*80)

progress = ProgressTracker()


def extract_json_from_text(text):
    """
    Extract JSON from text that might contain markdown, explanations, or other text.
    Tries multiple strategies to find valid JSON.
    """
    logger.debug("Attempting JSON extraction from text (length: %d chars)", len(text))
    
    # Strategy 1: Remove markdown code fences
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    logger.debug("Strategy 1: Removed markdown fences")
    
    # Strategy 2: Try to find JSON object boundaries
    start_idx = cleaned.find('{')
    end_idx = cleaned.rfind('}')
    
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        json_str = cleaned[start_idx:end_idx + 1]
        try:
            result = json.loads(json_str)
            logger.debug("Strategy 2: Successfully extracted JSON using boundary detection")
            return result
        except json.JSONDecodeError as e:
            logger.debug("Strategy 2 failed: %s", e)
    
    # Strategy 3: Try the whole cleaned text
    try:
        result = json.loads(cleaned)
        logger.debug("Strategy 3: Successfully parsed entire cleaned text as JSON")
        return result
    except json.JSONDecodeError as e:
        logger.debug("Strategy 3 failed: %s", e)
    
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
            result = json.loads('\n'.join(json_lines))
            logger.debug("Strategy 4: Successfully extracted JSON line by line")
            return result
        except json.JSONDecodeError as e:
            logger.debug("Strategy 4 failed: %s", e)
    
    # If all strategies fail, raise an error with the cleaned text
    logger.error("All JSON extraction strategies failed")
    raise json.JSONDecodeError(
        f"Could not extract valid JSON. Cleaned text:\n{cleaned[:500]}...",
        cleaned,
        0
    )


def check_ollama():
    """Check if Ollama service is available and log available models"""
    progress.start_step("Checking Ollama Service")
    logger.info("Connecting to Ollama at: %s", OLLAMA_BASE_URL)
    
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        r.raise_for_status()
        
        models_data = r.json()
        available_models = [m['name'] for m in models_data.get('models', [])]
        
        logger.info("✓ Ollama service is reachable")
        logger.info("Available models: %s", ', '.join(available_models))
        
        # Check if our configured models are available
        all_models = [OLLAMA_MODEL] + FALLBACK_MODELS
        for model in all_models:
            if model in available_models:
                logger.info("  ✓ Model '%s' is available", model)
            else:
                logger.warning("  ✗ Model '%s' is NOT available", model)
        
        progress.end_step("Checking Ollama Service", success=True)
        return True
        
    except Exception as e:
        logger.error("✗ Ollama service is not reachable: %s", e)
        logger.error("Please ensure Ollama is running: ollama serve")
        progress.end_step("Checking Ollama Service", success=False)
        return False


def check_model_loaded(model_name):
    """Check if a specific model is loaded and ready"""
    logger.info("Verifying model '%s' is loaded...", model_name)
    try:
        # Try a simple generation to ensure model is loaded
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": model_name,
                "prompt": "test",
                "stream": False,
                "options": {"num_predict": 1}
            },
            timeout=30
        )
        response.raise_for_status()
        logger.info("✓ Model '%s' is loaded and responding", model_name)
        return True
    except Exception as e:
        logger.warning("✗ Model '%s' failed to respond: %s", model_name, e)
        return False

 
def run_marker(pdf_path):
    """Convert PDF to Markdown using Marker"""
    progress.start_step("PDF to Markdown Conversion (Marker)")
    
    logger.info("Input PDF: %s", pdf_path)
    logger.info("Output directory: %s", OUTPUT_DIR)
    logger.info("Using Marker with Ollama service")
    logger.info("  - Base URL: %s", OLLAMA_BASE_URL)
    logger.info("  - Model: %s", OLLAMA_MODEL)
    logger.info("  - OCR: Forced")
    logger.info("  - LLM: Enabled")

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

    logger.info("Executing Marker command...")
    logger.debug("Command: %s", ' '.join(cmd))
    
    start_time = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - start_time

    if result.returncode != 0:
        logger.error("✗ Marker conversion failed (exit code: %d)", result.returncode)
        logger.error("STDERR:\n%s", result.stderr)
        logger.error("STDOUT:\n%s", result.stdout)
        progress.end_step("PDF to Markdown Conversion (Marker)", success=False)
        sys.exit(1)

    logger.info("✓ Marker completed successfully in %.2f seconds", elapsed)

    # Locate the generated markdown file
    pdf_name = Path(pdf_path).stem
    md_direct = Path(OUTPUT_DIR) / f"{pdf_name}.md"
    md_nested = Path(OUTPUT_DIR) / pdf_name / f"{pdf_name}.md"
    md_file = md_nested if md_nested.exists() else md_direct

    if not md_file.exists():
        logger.error("✗ Markdown file not found at expected locations:")
        logger.error("  - %s", md_direct)
        logger.error("  - %s", md_nested)
        progress.end_step("PDF to Markdown Conversion (Marker)", success=False)
        sys.exit(1)

    md_size = md_file.stat().st_size
    logger.info("✓ Markdown file created: %s", md_file)
    logger.info("  File size: %.2f KB", md_size / 1024)
    
    # Log content preview
    content_preview = md_file.read_text(encoding="utf-8")[:500]
    logger.info("  Content preview (first 500 chars):\n%s...", content_preview)
    
    progress.end_step("PDF to Markdown Conversion (Marker)", success=True)
    return md_file

 
def structure_with_ollama(markdown_file, model):
    """Extract structured data from markdown using LLM"""
    logger.info("Starting structured extraction with model: %s", model)
    
    # Check if model is loaded
    if not check_model_loaded(model):
        logger.warning("Model may need to be pulled. Attempting anyway...")
    
    markdown_content = markdown_file.read_text(encoding="utf-8")
    content_length = len(markdown_content)
    logger.info("Markdown content length: %d characters", content_length)
    logger.info("Estimated tokens: ~%d", content_length // 4)  # Rough estimate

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

    logger.info("Sending request to Ollama API...")
    logger.info("  Temperature: 0.1")
    logger.info("  Max tokens: 4096")
    logger.info("  Timeout: %d seconds", GENERATE_TIMEOUT)
    
    request_start = time.time()
    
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
        
        request_elapsed = time.time() - request_start
        logger.info("✓ API request completed in %.2f seconds", request_elapsed)
        
        response.raise_for_status()
        raw = response.json().get("response", "")
        
        logger.info("Response received:")
        logger.info("  Length: %d characters", len(raw))
        logger.info("  Preview (first 200 chars): %s...", raw[:200])

        # Save raw response for debugging
        debug_file = markdown_file.with_suffix('.llm_response.txt')
        debug_file.write_text(raw, encoding='utf-8')
        logger.info("  Raw response saved to: %s", debug_file)

        logger.info("Parsing JSON from LLM response...")
        
        try:
            structured_data = extract_json_from_text(raw)
            logger.info("✓ Successfully extracted and parsed JSON")
            logger.info("  Extracted fields: %s", list(structured_data.keys()))
            return structured_data
            
        except json.JSONDecodeError as e:
            logger.error("✗ Failed to parse JSON from response")
            logger.error("  Error: %s", e)
            logger.error("  First 500 chars of response: %s", raw[:500])
            raise
            
    except requests.exceptions.ReadTimeout:
        logger.error("✗ Request timed out after %d seconds", GENERATE_TIMEOUT)
        raise
    except requests.exceptions.RequestException as e:
        logger.error("✗ Request failed: %s", e)
        raise

 
def validate(data):
    """Validate extracted data against schema"""
    progress.start_step("Data Validation")
    logger.info("Validating extracted data structure...")

    required = [
        "document_name",
        "contract_start",
        "contract_end",
        "business_activity",
        "key_dates"
    ]

    validation_passed = True
    
    for field in required:
        if field not in data:
            logger.error("✗ Missing required field: %s", field)
            validation_passed = False
        else:
            value = data[field]
            logger.info("✓ Field '%s': %s", field, 
                       f"present ({type(value).__name__})" if value is not None else "null")
    
    # Validate business_activity structure if present and not null
    if data.get("business_activity") is not None:
        logger.info("Validating business_activity array...")
        activities = data["business_activity"]
        logger.info("  Number of activities: %d", len(activities))
        
        required_activity_fields = [
            "business_activity_category",
            "asset",
            "site_type",
            "number_of_instruments",
            "years_of_history",
            "activity_type"
        ]
        
        for idx, activity in enumerate(activities):
            logger.debug("  Validating activity[%d]...", idx)
            for field in required_activity_fields:
                if field not in activity:
                    logger.warning("    ✗ Missing field '%s' in business_activity[%d]", field, idx)
                    validation_passed = False
    
    if not validation_passed:
        logger.warning("Validation completed with warnings")
        progress.end_step("Data Validation", success=False)
        raise ValueError("Validation failed - see logs for details")
    
    logger.info("✓ All validation checks passed")
    progress.end_step("Data Validation", success=True)


def process_single_pdf(pdf_path):
    """Process a single PDF file through the pipeline"""
    logger.info("Processing PDF: %s", pdf_path)
    
    # Step 1: Convert PDF to Markdown
    md_file = run_marker(pdf_path)
    
    # Step 2: Extract structured data with fallback models
    progress.start_step("Structured Data Extraction")
    
    structured = None
    all_models = [OLLAMA_MODEL] + FALLBACK_MODELS
    
    for idx, model in enumerate(all_models, 1):
        logger.info("Attempt %d/%d: Using model '%s'", idx, len(all_models), model)
        
        try:
            structured = structure_with_ollama(md_file, model)
            logger.info("✓ Successfully extracted with model: %s", model)
            break
            
        except requests.exceptions.ReadTimeout:
            logger.warning("✗ Model '%s' timed out", model)
            if idx < len(all_models):
                logger.info("Trying next model...")
                
        except json.JSONDecodeError as e:
            logger.warning("✗ JSON parsing failed with model '%s': %s", model, e)
            if idx < len(all_models):
                logger.info("Trying next model...")
                
        except Exception as e:
            logger.warning("✗ Unexpected error with model '%s': %s", model, e)
            if idx < len(all_models):
                logger.info("Trying next model...")
    
    if structured is None:
        logger.error("✗ All models failed to extract valid JSON")
        progress.end_step("Structured Data Extraction", success=False)
        return None
    
    progress.end_step("Structured Data Extraction", success=True)
    
    # Step 3: Validate
    try:
        validate(structured)
    except Exception as e:
        logger.warning("Validation issues: %s", e)
    
    # Step 4: Save JSON
    progress.start_step("Saving Output")
    json_file = md_file.with_suffix(".json")
    json_file.write_text(
        json.dumps(structured, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    
    json_size = json_file.stat().st_size
    logger.info("✓ JSON saved: %s", json_file)
    logger.info("  File size: %.2f KB", json_size / 1024)
    logger.info("  Document name: %s", structured.get("document_name", "Unknown"))
    progress.end_step("Saving Output", success=True)
    
    return {
        "pdf": pdf_path,
        "markdown": str(md_file),
        "json": str(json_file),
        "document_name": structured.get("document_name", "Unknown"),
        "success": True
    }


def process_multiple_pdfs(pdf_paths):
    """Process multiple PDFs using threading"""
    logger.info("Processing %d PDF files using %d workers", len(pdf_paths), MAX_WORKERS)
    
    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all tasks
        future_to_pdf = {
            executor.submit(process_single_pdf, pdf): pdf 
            for pdf in pdf_paths
        }
        
        # Process completed tasks
        for future in as_completed(future_to_pdf):
            pdf = future_to_pdf[future]
            try:
                result = future.result()
                if result:
                    results.append(result)
                    logger.info("✓ Completed: %s", pdf)
                else:
                    logger.error("✗ Failed: %s", pdf)
            except Exception as e:
                logger.error("✗ Exception processing %s: %s", pdf, e)
    
    return results

 
def main():
    start_time = time.time()
    logger.info("="*80)
    logger.info("DOCUMENT SCRAPER PIPELINE STARTED")
    logger.info("="*80)
    logger.info("Configuration:")
    logger.info("  Ollama URL: %s", OLLAMA_BASE_URL)
    logger.info("  Primary model: %s", OLLAMA_MODEL)
    logger.info("  Fallback models: %s", FALLBACK_MODELS)
    logger.info("  Output directory: %s", OUTPUT_DIR)
    logger.info("  Max workers: %d", MAX_WORKERS)
    logger.info("  Timeout: %d seconds", GENERATE_TIMEOUT)
    
    if len(sys.argv) < 2:
        logger.error("Usage: python pipeline_pdf_to_json.py <pdf_file> [pdf_file2 ...]")
        sys.exit(1)

    pdf_paths = sys.argv[1:]
    
    # Validate all PDF files exist
    valid_pdfs = []
    for pdf_path in pdf_paths:
        if not Path(pdf_path).exists():
            logger.error("File not found: %s", pdf_path)
        else:
            valid_pdfs.append(pdf_path)
    
    if not valid_pdfs:
        logger.error("No valid PDF files provided")
        sys.exit(1)
    
    logger.info("Valid PDF files to process: %d", len(valid_pdfs))

    # Check Ollama availability
    if not check_ollama():
        sys.exit(1)

    # Ensure output directory exists
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # Process PDFs
    if len(valid_pdfs) == 1:
        logger.info("Processing single PDF (no threading)")
        result = process_single_pdf(valid_pdfs[0])
        results = [result] if result else []
    else:
        logger.info("Processing multiple PDFs with threading")
        results = process_multiple_pdfs(valid_pdfs)
    
    # Summary
    total_time = time.time() - start_time
    logger.info("="*80)
    logger.info("PIPELINE COMPLETED")
    logger.info("="*80)
    logger.info("Total execution time: %.2f seconds", total_time)
    logger.info("Successful: %d/%d", len(results), len(valid_pdfs))
    
    if results:
        logger.info("\nProcessed files:")
        for result in results:
            logger.info("  ✓ %s → %s", result['document_name'], result['json'])

if __name__ == "__main__":
    main()