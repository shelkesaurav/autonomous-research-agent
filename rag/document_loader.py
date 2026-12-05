
from pathlib import Path

import pymupdf
from langchain_core.documents import Document

from config.settings import DOCUMENTS_DIR


def load_pdf(file_path: Path) -> list[Document]:
    """
    Extract text from each page of a PDF.
    """

    documents = []

    with pymupdf.open(file_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text(sort=True)

            if text.strip():

                document = Document(
                    page_content=text,
                    metadata={
                        "source": file_path.name,
                        "file_type": "pdf",
                        "page": page_number
                    }
                )

                documents.append(document)

    return documents


def load_txt(file_path: Path) -> list[Document]:
    """
    Extract text from a TXT file.
    """

    try:
        text = file_path.read_text(encoding="utf-8")

    except UnicodeDecodeError:
        text = file_path.read_text(encoding="latin-1")

    if not text.strip():
        return []

    return [
        Document(
            page_content=text,
            metadata={
                "source": file_path.name,
                "file_type": "txt"
            }
        )
    ]


def load_documents(
    directory=DOCUMENTS_DIR
) -> list[Document]:
    """
    Load all supported documents from a directory.
    """

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    all_documents = []

    for file_path in sorted(directory.iterdir()):

        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()

        if extension == ".pdf":

            documents = load_pdf(file_path)

        elif extension == ".txt":

            documents = load_txt(file_path)

        else:
            continue

        if not documents:
            print(
                f"Warning: No text extracted from "
                f"{file_path.name}"
            )

        all_documents.extend(documents)

        print(f"Loaded: {file_path.name}")

    return all_documents
