import fitz  # PyMuPDF
import os

def extract_pdf_pages_as_images(pdf_path, output_dir="pages", dpi=200):
    os.makedirs(output_dir, exist_ok=True)

    doc = fitz.open(pdf_path)

    zoom = dpi / 72  # PDF default DPI is 72
    matrix = fitz.Matrix(zoom, zoom)

    for page_number in range(len(doc)):
        page = doc[page_number]
        pix = page.get_pixmap(matrix=matrix)

        image_path = os.path.join(
            output_dir,
            f"page_{page_number + 1}.png"
        )
        pix.save(image_path)

    print(f"Extracted {len(doc)} pages as images into '{output_dir}'")




if __name__ == "__main__":
    pdf_file = "C:/Users/avina/Downloads/ISAM - Tick History Order Form V4.pdf"
    extract_pdf_pages_as_images(pdf_file)
