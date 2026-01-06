from marker.converters.table import TableConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered
import marker.services.ollama

converter = TableConverter(
    artifact_dict=create_model_dict(),
    llm_service="marker.services.ollama.OllamaService()",
    config={
        "use_llm": True,
        "ollama_base_url": "http://127.0.0.1:11434",
        "ollama_model":"gemma3:4b",
        "output_dir": "C:/Marker_PDF",
        
    },
)

rendered = converter("FILEPATH")
text, _, images = text_from_rendered(rendered)
print(text)