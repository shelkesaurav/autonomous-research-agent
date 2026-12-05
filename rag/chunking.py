
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_core.documents import Document

from config.settings import (
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


def chunk_documents(
    documents: list[Document]
) -> list[Document]:
    """
    Split documents into smaller overlapping chunks.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            " ",
            ""
        ],
        add_start_index=True
    )

    chunks = text_splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):

        chunk.metadata["chunk_id"] = index

    return chunks
