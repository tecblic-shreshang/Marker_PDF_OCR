import os
from ollama import Client
 
client = Client(
    host='http://127.0.0.1:11434',
)
markdown_content=""
with open("C:\Marker_PDF\ISAM\ISAM.md") as f:
  markdown_content=f.read()
 
messages = [
  {
    'role': 'user',
    'content': f"""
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
""",
    'images': ["C:\Marker_PDF\pages\page_2.png", "C:\Marker_PDF\pages\page_1.png"],
  },
]
 
for part in client.chat('qwen3-vl:2b', messages=messages, stream=True):
  print(part.message.content, end='', flush=True)