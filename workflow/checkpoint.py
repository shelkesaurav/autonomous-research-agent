
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from langgraph.checkpoint.sqlite import SqliteSaver

from config.settings import CHECKPOINT_DB_PATH


def get_checkpoint_db_path(
    db_path: str | Path | None = None
) -> Path:
    """
    Resolve the SQLite checkpoint database path.
    """

    if db_path is None:

        db_path = CHECKPOINT_DB_PATH

    if isinstance(db_path, str):

        if not db_path.strip():

            raise ValueError(
                "Checkpoint database path cannot be empty."
            )

        if db_path.strip() == ":memory:":

            raise ValueError(
                "Persistent checkpoint storage requires "
                "a database file."
            )

    path = Path(db_path).expanduser().resolve()

    if path.exists() and path.is_dir():

        raise ValueError(
            "Checkpoint database path must point to a file."
        )

    return path


def prepare_checkpoint_directory(
    db_path: str | Path | None = None
) -> Path:
    """
    Create the parent directory for the checkpoint database.
    """

    path = get_checkpoint_db_path(db_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    return path


@contextmanager
def open_checkpointer(
    db_path: str | Path | None = None
) -> Iterator[SqliteSaver]:
    """
    Open a persistent SQLite checkpointer.

    Initialize checkpoint tables and close the database
    connection automatically when execution finishes.
    """

    path = prepare_checkpoint_directory(
        db_path
    )

    with SqliteSaver.from_conn_string(
        str(path)
    ) as saver:

        saver.setup()

        yield saver


def initialize_checkpoint_database(
    db_path: str | Path | None = None
) -> Path:
    """
    Initialize the persistent checkpoint database.
    """

    path = get_checkpoint_db_path(
        db_path
    )

    with open_checkpointer(path):

        print(
            "[CHECKPOINT] Database initialized successfully."
        )

        print(
            f"[CHECKPOINT] Database path: {path}"
        )

    return path
