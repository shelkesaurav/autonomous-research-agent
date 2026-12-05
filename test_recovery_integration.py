
import unittest

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import workflow.graph as graph_module

from workflow.persistent_runner import (
    run_persistent_research
)

from workflow.recovery import (
    recover_research_state,
    get_research_history,
    get_research_failure,
    find_recovery_checkpoint
)

from utils.exceptions import (
    APIServiceUnavailableError,
    APIPermanentError
)


class RecoveryIntegrationTests(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = (
            Path(self.temp_dir.name)
            / "recovery_integration.db"
        )

        self.execution_history = []

        self.force_insufficient = False

        self.plan = [
            {
                "task_id": "T1",
                "question": "Explain ReAct and Reflexion.",
                "search_query": "ReAct Reflexion architecture"
            }
        ]

        self.agents = {
            "planner": Mock(
                side_effect=self.simulate_planner
            ),
            "researcher": Mock(
                side_effect=self.simulate_researcher
            ),
            "evaluator": Mock(
                side_effect=self.simulate_evaluator
            ),
            "refiner": Mock(
                side_effect=self.simulate_refiner
            ),
            "writer": Mock(
                side_effect=self.simulate_writer
            )
        }

        for name, agent in self.agents.items():

            patcher = patch.object(
                graph_module,
                f"{name}_agent",
                agent
            )

            patcher.start()

            self.addCleanup(patcher.stop)

    def simulate_planner(self, state):

        self.execution_history.append("planner")

        return {
            "research_plan": deepcopy(self.plan),
            "original_research_plan": deepcopy(self.plan),
            "query_history": [
                task["search_query"]
                for task in self.plan
            ],
            "status": "planned"
        }

    def simulate_researcher(self, state):

        self.execution_history.append("researcher")

        evidence = deepcopy(state["evidence"])

        evidence.append({
            "source_id": f"S{len(evidence) + 1}",
            "task_id": state["research_plan"][0]["task_id"],
            "source_type": "document",
            "title": "Research Paper",
            "content": (
                "ReAct combines reasoning and acting. "
                "Reflexion uses verbal feedback."
            ),
            "source": "research.pdf",
            "url": None,
            "page": 1,
            "chunk_id": len(evidence)
        })

        return {
            "evidence": evidence,
            "iteration": state["iteration"] + 1,
            "status": "researched"
        }

    def simulate_evaluator(self, state):

        self.execution_history.append("evaluator")

        sufficient = not self.force_insufficient

        return {
            "evaluation_score": (
                0.95 if sufficient else 0.50
            ),
            "is_sufficient": sufficient,
            "feedback": (
                "Evidence is sufficient."
                if sufficient
                else "More research is required."
            ),
            "missing_information": (
                []
                if sufficient
                else ["Additional architecture details."]
            ),
            "useful_source_ids": [
                item["source_id"]
                for item in state["evidence"]
            ],
            "weak_source_ids": [],
            "evaluated_iteration": state["iteration"],
            "status": "evaluated"
        }

    def simulate_refiner(self, state):

        self.execution_history.append("refiner")

        query = (
            f"Additional architecture details "
            f"iteration {state['iteration']}"
        )

        return {
            "research_plan": [
                {
                    "task_id": (
                        f"R{state['iteration'] + 1}_T1"
                    ),
                    "question": (
                        "Find additional architecture details."
                    ),
                    "search_query": query
                }
            ],
            "original_research_plan": deepcopy(
                state["original_research_plan"]
            ),
            "query_history": (
                state["query_history"] + [query]
            ),
            "status": "refined"
        }

    def simulate_writer(self, state):

        self.execution_history.append("writer")

        return {
            "final_report": (
                "# Research Report\n\n"
                "ReAct combines reasoning and acting [S1]."
            ),
            "citations": ["S1"],
            "status": (
                "completed"
                if state["is_sufficient"]
                else "completed_with_limitations"
            )
        }

    def inject_failure(
        self,
        node,
        permanent=False
    ):

        agent_name = f"{node.title()} Agent"

        def fail(state):

            self.execution_history.append(node)

            if permanent:

                raise APIPermanentError(
                    operation_name=agent_name,
                    status_code=401
                )

            raise APIServiceUnavailableError(
                operation_name=agent_name,
                status_code=503
            )

        self.agents[node].side_effect = fail

    def execute_research(self, **kwargs):

        parameters = {
            "question": "Compare ReAct and Reflexion.",
            "research_mode": "document",
            "max_iterations": 3,
            "db_path": self.db_path
        }

        parameters.update(kwargs)

        return run_persistent_research(**parameters)

    def execute_failed_research(
        self,
        node,
        permanent=False,
        **kwargs
    ):

        if node == "refiner":

            self.force_insufficient = True

        self.inject_failure(
            node,
            permanent=permanent
        )

        result = self.execute_research(**kwargs)

        self.assertEqual(
            result["status"],
            "api_failed"
        )

        return result

    def select_checkpoint(self, result):

        return find_recovery_checkpoint(
            thread_id=result["thread_id"],
            db_path=self.db_path
        )

    def assert_valid_selection(
        self,
        result,
        selection,
        node
    ):

        self.assertEqual(
            selection["thread_id"],
            result["thread_id"]
        )

        self.assertEqual(
            selection["recovery_node"],
            node
        )

        self.assertEqual(
            selection["iteration"],
            result["iteration"]
        )

        self.assertEqual(
            selection["state"]["evidence"],
            result["evidence"]
        )

        self.assertIsNone(
            selection["state"]["failure"]
        )

        self.assertNotEqual(
            selection["failed_checkpoint_id"],
            selection["recovery_checkpoint_id"]
        )

    def test_01_planner_recovery_checkpoint(self):

        result = self.execute_failed_research("planner")

        selection = self.select_checkpoint(result)

        self.assert_valid_selection(
            result, selection, "planner"
        )

        self.assertEqual(selection["iteration"], 0)

        self.assertEqual(
            selection["state"]["status"],
            "initialized"
        )

    def test_02_researcher_recovery_checkpoint(self):

        result = self.execute_failed_research(
            "researcher"
        )

        selection = self.select_checkpoint(result)

        self.assert_valid_selection(
            result, selection, "researcher"
        )

        self.assertEqual(
            selection["state"]["status"],
            "planned"
        )

        self.assertTrue(
            selection["state"]["research_plan"]
        )

    def test_03_evaluator_recovery_checkpoint(self):

        result = self.execute_failed_research(
            "evaluator"
        )

        selection = self.select_checkpoint(result)

        self.assert_valid_selection(
            result, selection, "evaluator"
        )

        self.assertEqual(selection["iteration"], 1)

        self.assertEqual(selection["evidence_count"], 1)

        self.assertEqual(
            selection["state"]["status"],
            "researched"
        )

    def test_04_refiner_recovery_checkpoint(self):

        result = self.execute_failed_research(
            "refiner"
        )

        selection = self.select_checkpoint(result)

        self.assert_valid_selection(
            result, selection, "refiner"
        )

        self.assertEqual(
            selection["state"]["status"],
            "evaluated"
        )

        self.assertEqual(
            selection["state"]["evaluation_score"],
            0.50
        )

    def test_05_writer_recovery_checkpoint(self):

        result = self.execute_failed_research(
            "writer"
        )

        selection = self.select_checkpoint(result)

        self.assert_valid_selection(
            result, selection, "writer"
        )

        self.assertEqual(
            selection["state"]["stop_reason"],
            "evidence_sufficient"
        )

        self.assertEqual(
            selection["state"]["evaluation_score"],
            0.95
        )

    def test_06_permanent_failure_rejected(self):

        result = self.execute_failed_research(
            "planner",
            permanent=True
        )

        failure = get_research_failure(
            result["thread_id"],
            self.db_path
        )

        self.assertFalse(
            failure["eligible_for_recovery"]
        )

        with self.assertRaises(ValueError):

            self.select_checkpoint(result)

    def test_07_completed_session_rejected(self):

        result = self.execute_research()

        self.assertEqual(
            result["status"],
            "completed"
        )

        with self.assertRaises(ValueError):

            self.select_checkpoint(result)

    def test_08_actual_parent_checkpoint(self):

        result = self.execute_failed_research(
            "evaluator"
        )

        history = get_research_history(
            result["thread_id"],
            self.db_path
        )

        selection = self.select_checkpoint(result)

        self.assertEqual(
            history[0]["parent_checkpoint_id"],
            selection["recovery_checkpoint_id"]
        )

    def test_09_recovery_configuration(self):

        result = self.execute_failed_research(
            "evaluator",
            max_iterations=5
        )

        selection = self.select_checkpoint(result)

        config = selection["config"]

        self.assertEqual(
            config["configurable"]["thread_id"],
            result["thread_id"]
        )

        self.assertEqual(
            config["configurable"]["checkpoint_id"],
            selection["recovery_checkpoint_id"]
        )

        self.assertEqual(
            config["recursion_limit"],
            25
        )

    def test_10_recovery_does_not_execute_agents(self):

        result = self.execute_failed_research(
            "evaluator"
        )

        calls_before = {
            name: agent.call_count
            for name, agent in self.agents.items()
        }

        self.select_checkpoint(result)

        calls_after = {
            name: agent.call_count
            for name, agent in self.agents.items()
        }

        self.assertEqual(
            calls_before,
            calls_after
        )

    def test_11_failed_state_remains_unchanged(self):

        result = self.execute_failed_research(
            "evaluator"
        )

        selection = self.select_checkpoint(result)

        selection["state"]["evidence"].clear()

        saved = recover_research_state(
            result["thread_id"],
            self.db_path
        )

        self.assertEqual(saved, result)

    def test_12_independent_research_sessions(self):

        first = self.execute_failed_research(
            "evaluator",
            question="Explain ReAct."
        )

        second = self.execute_research(
            question="Explain Reflexion."
        )

        first_selection = self.select_checkpoint(first)

        second_selection = self.select_checkpoint(second)

        self.assertNotEqual(
            first_selection["thread_id"],
            second_selection["thread_id"]
        )

        self.assertEqual(
            first_selection["state"]["question"],
            "Explain ReAct."
        )

        self.assertEqual(
            second_selection["state"]["question"],
            "Explain Reflexion."
        )

    def test_13_final_iteration_evaluator_recovery(self):

        self.force_insufficient = True

        def evaluate(state):

            if state["iteration"] == 2:

                raise APIServiceUnavailableError(
                    operation_name="Evaluator Agent",
                    status_code=503
                )

            return self.simulate_evaluator(state)

        self.agents["evaluator"].side_effect = evaluate

        result = self.execute_research(
            max_iterations=2
        )

        self.assertEqual(
            result["status"],
            "api_failed"
        )

        selection = self.select_checkpoint(result)

        self.assert_valid_selection(
            result, selection, "evaluator"
        )

        self.assertEqual(selection["iteration"], 2)

        self.assertEqual(selection["evidence_count"], 2)

    def test_14_iteration_limit_writer_recovery(self):

        self.force_insufficient = True

        result = self.execute_failed_research(
            "writer",
            max_iterations=2
        )

        selection = self.select_checkpoint(result)

        self.assert_valid_selection(
            result, selection, "writer"
        )

        self.assertEqual(
            selection["state"]["stop_reason"],
            "max_iterations_reached"
        )

        self.assertEqual(selection["iteration"], 2)

        self.assertEqual(selection["evidence_count"], 2)

    def test_15_second_iteration_researcher_recovery(self):

        self.force_insufficient = True

        def research(state):

            if state["iteration"] == 1:

                raise APIServiceUnavailableError(
                    operation_name="Researcher Agent",
                    status_code=503
                )

            return self.simulate_researcher(state)

        self.agents["researcher"].side_effect = research

        result = self.execute_research()

        self.assertEqual(
            result["status"],
            "api_failed"
        )

        selection = self.select_checkpoint(result)

        self.assert_valid_selection(
            result, selection, "researcher"
        )

        self.assertEqual(
            selection["state"]["status"],
            "refined"
        )

        self.assertEqual(selection["iteration"], 1)

        self.assertEqual(selection["evidence_count"], 1)

    def test_16_refinement_stalled_writer_recovery(self):

        self.force_insufficient = True

        self.agents["refiner"].side_effect = (
            lambda state: {
                "status": "refinement_stalled"
            }
        )

        result = self.execute_failed_research(
            "writer"
        )

        selection = self.select_checkpoint(result)

        self.assert_valid_selection(
            result, selection, "writer"
        )

        self.assertEqual(
            selection["state"]["stop_reason"],
            "refinement_stalled"
        )

        self.assertEqual(
            selection["state"]["status"],
            "refinement_stalled"
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
