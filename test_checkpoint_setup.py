
import sqlite3
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

from config.settings import CHECKPOINT_DB_PATH

from workflow.session import (
    generate_thread_id,
    build_session_config
)

from workflow.checkpoint import (
    get_checkpoint_db_path,
    prepare_checkpoint_directory,
    open_checkpointer,
    initialize_checkpoint_database
)


class CounterState(TypedDict):

    counter: int


def increment_counter(state: CounterState) -> dict:

    return {
        "counter": state["counter"] + 1
    }


def build_test_graph(checkpointer):

    workflow = StateGraph(CounterState)

    workflow.add_node(
        "increment",
        increment_counter
    )

    workflow.add_edge(
        START,
        "increment"
    )

    workflow.add_edge(
        "increment",
        END
    )

    return workflow.compile(
        checkpointer=checkpointer
    )


class CheckpointTests(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.addCleanup(
            self.temp_dir.cleanup
        )

        self.db_path = (
            Path(self.temp_dir.name)
            / "checkpoints"
            / "test_checkpoints.db"
        )

    def test_01_default_database_path(self):

        path = get_checkpoint_db_path()

        self.assertEqual(
            path,
            CHECKPOINT_DB_PATH.resolve()
        )

        self.assertTrue(
            path.is_absolute()
        )

    def test_02_custom_database_path(self):

        path = get_checkpoint_db_path(
            self.db_path
        )

        self.assertEqual(
            path,
            self.db_path.resolve()
        )

    def test_03_invalid_database_path(self):

        for path in ("", " ", ":memory:"):

            with self.subTest(path=path):

                with self.assertRaises(ValueError):

                    get_checkpoint_db_path(path)

    def test_04_directory_path_rejected(self):

        with self.assertRaises(ValueError):

            get_checkpoint_db_path(
                self.temp_dir.name
            )

    def test_05_directory_creation(self):

        self.assertFalse(
            self.db_path.parent.exists()
        )

        path = prepare_checkpoint_directory(
            self.db_path
        )

        self.assertTrue(
            path.parent.exists()
        )

    def test_06_database_initialization(self):

        path = initialize_checkpoint_database(
            self.db_path
        )

        self.assertTrue(
            path.is_file()
        )

        self.assertGreater(
            path.stat().st_size,
            0
        )

    def test_07_checkpoint_tables_created(self):

        initialize_checkpoint_database(
            self.db_path
        )

        connection = sqlite3.connect(
            self.db_path
        )

        try:

            tables = connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table'"
            ).fetchall()

            table_names = {
                row[0] for row in tables
            }

            self.assertIn(
                "checkpoints",
                table_names
            )

            self.assertIn(
                "writes",
                table_names
            )

        finally:

            connection.close()

    def test_08_checkpointer_type(self):

        with open_checkpointer(
            self.db_path
        ) as saver:

            self.assertIsInstance(
                saver,
                SqliteSaver
            )

    def test_09_connection_closed(self):

        with open_checkpointer(
            self.db_path
        ) as saver:

            connection = saver.conn

        with self.assertRaises(
            sqlite3.ProgrammingError
        ):

            connection.execute("SELECT 1")

    def test_10_connection_closed_on_error(self):

        with self.assertRaises(RuntimeError):

            with open_checkpointer(
                self.db_path
            ) as saver:

                connection = saver.conn

                raise RuntimeError(
                    "Simulated execution failure"
                )

        with self.assertRaises(
            sqlite3.ProgrammingError
        ):

            connection.execute("SELECT 1")

    def test_11_graph_checkpoint_creation(self):

        config = build_session_config(
            generate_thread_id()
        )

        with open_checkpointer(
            self.db_path
        ) as saver:

            graph = build_test_graph(saver)

            result = graph.invoke(
                {"counter": 0},
                config=config
            )

            self.assertEqual(
                result["counter"],
                1
            )

            snapshot = graph.get_state(config)

            self.assertEqual(
                snapshot.values["counter"],
                1
            )

    def test_12_persistence_after_reopening(self):

        config = build_session_config(
            generate_thread_id()
        )

        with open_checkpointer(
            self.db_path
        ) as saver:

            graph = build_test_graph(saver)

            graph.invoke(
                {"counter": 10},
                config=config
            )

        # Open a new database connection and graph.

        with open_checkpointer(
            self.db_path
        ) as saver:

            recovered_graph = build_test_graph(
                saver
            )

            snapshot = recovered_graph.get_state(
                config
            )

            self.assertEqual(
                snapshot.values["counter"],
                11
            )

    def test_13_session_isolation(self):

        config_one = build_session_config(
            generate_thread_id()
        )

        config_two = build_session_config(
            generate_thread_id()
        )

        with open_checkpointer(
            self.db_path
        ) as saver:

            graph = build_test_graph(saver)

            graph.invoke(
                {"counter": 10},
                config=config_one
            )

            graph.invoke(
                {"counter": 100},
                config=config_two
            )

            state_one = graph.get_state(
                config_one
            )

            state_two = graph.get_state(
                config_two
            )

            self.assertEqual(
                state_one.values["counter"],
                11
            )

            self.assertEqual(
                state_two.values["counter"],
                101
            )

    def test_14_checkpoint_history(self):

        config = build_session_config(
            generate_thread_id()
        )

        with open_checkpointer(
            self.db_path
        ) as saver:

            graph = build_test_graph(saver)

            graph.invoke(
                {"counter": 0},
                config=config
            )

            history = list(
                graph.get_state_history(config)
            )

            self.assertGreaterEqual(
                len(history),
                2
            )

            self.assertEqual(
                history[0].values["counter"],
                1
            )

    def test_15_reinitialization_preserves_data(self):

        config = build_session_config(
            generate_thread_id()
        )

        with open_checkpointer(
            self.db_path
        ) as saver:

            graph = build_test_graph(saver)

            graph.invoke(
                {"counter": 50},
                config=config
            )

        initialize_checkpoint_database(
            self.db_path
        )

        with open_checkpointer(
            self.db_path
        ) as saver:

            graph = build_test_graph(saver)

            snapshot = graph.get_state(config)

            self.assertEqual(
                snapshot.values["counter"],
                51
            )

    def test_16_unknown_session(self):

        config = build_session_config(
            generate_thread_id()
        )

        with open_checkpointer(
            self.db_path
        ) as saver:

            graph = build_test_graph(saver)

            snapshot = graph.get_state(config)

            self.assertFalse(
                snapshot.values
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
