from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered
import sys

converter = PdfConverter(
    artifact_dict=create_model_dict(),
)

rendered = converter(sys.argv[1])
text, _, images = text_from_rendered(rendered)
print(text)