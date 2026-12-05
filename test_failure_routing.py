
import unittest

from workflow.state import create_initial_state

from workflow.routing import (
    has_api_failure,
    route_after_planning,
    route_after_evaluation,
    route_after_refinement,
    determine_stop_reason,
    record_stop_reason
)

from utils.exceptions import (
    APIServiceUnavailableError
)

from utils.failure_handler import (
    handle_api_failure
)


class FailureRoutingTests(unittest.TestCase):

    def setUp(self):

        self.state = create_initial_state(
            question="Explain the ReAct framework",
            research_mode="document",
            max_iterations=3
        )

        self.state["research_plan"] = [
            {
                "task_id": "T1",
                "question": "What is ReAct?",
                "search_query": "ReAct framework"
            }
        ]

    def simulate_failure(self, agent):

        error = APIServiceUnavailableError(
            operation_name=agent,
            status_code=503
        )

        self.state.update(
            handle_api_failure(
                self.state,
                error
            )
        )

    def test_01_normal_state(self):

        self.assertFalse(
            has_api_failure(self.state)
        )

    def test_02_failure_detection(self):

        self.simulate_failure("Evaluator Agent")

        self.assertTrue(
            has_api_failure(self.state)
        )

    def test_03_successful_planning(self):

        self.state["status"] = "planned"

        self.assertEqual(
            route_after_planning(self.state),
            "researcher"
        )

    def test_04_planner_failure(self):

        self.simulate_failure("Planner Agent")

        self.assertEqual(
            route_after_planning(self.state),
            "end"
        )

    def test_05_evaluator_failure(self):

        self.state["iteration"] = 1

        self.simulate_failure("Evaluator Agent")

        self.assertEqual(
            route_after_evaluation(self.state),
            "end"
        )

    def test_06_refiner_failure(self):

        self.state["iteration"] = 1

        self.simulate_failure("Refiner Agent")

        self.assertEqual(
            route_after_refinement(self.state),
            "end"
        )

    def test_07_failure_over_sufficient_evidence(self):

        self.state["iteration"] = 1
        self.state["evaluated_iteration"] = 1
        self.state["is_sufficient"] = True

        self.simulate_failure("Writer Agent")

        self.assertTrue(
            self.state["is_sufficient"]
        )

        self.assertEqual(
            determine_stop_reason(self.state),
            "api_failure"
        )

        self.assertEqual(
            route_after_evaluation(self.state),
            "end"
        )

    def test_08_failure_over_iteration_limit(self):

        self.state["iteration"] = 3

        self.simulate_failure("Evaluator Agent")

        self.assertEqual(
            determine_stop_reason(self.state),
            "api_failure"
        )

        self.assertEqual(
            route_after_evaluation(self.state),
            "end"
        )

    def test_09_failure_over_stalled_refinement(self):

        self.simulate_failure("Refiner Agent")

        self.state["status"] = "refinement_stalled"

        self.assertEqual(
            determine_stop_reason(self.state),
            "api_failure"
        )

        self.assertEqual(
            route_after_refinement(self.state),
            "end"
        )

    def test_10_normal_evaluation_routing(self):

        self.state["iteration"] = 1
        self.state["status"] = "evaluated"

        self.assertEqual(
            route_after_evaluation(self.state),
            "refine"
        )

        self.state["is_sufficient"] = True

        self.assertEqual(
            route_after_evaluation(self.state),
            "writer"
        )

    def test_11_normal_refinement_routing(self):

        self.state["iteration"] = 1
        self.state["status"] = "refined"

        self.assertEqual(
            route_after_refinement(self.state),
            "researcher"
        )

        self.state["status"] = "refinement_stalled"

        self.assertEqual(
            route_after_refinement(self.state),
            "writer"
        )

    def test_12_record_api_stop_reason(self):

        self.simulate_failure("Evaluator Agent")

        result = record_stop_reason(self.state)

        self.assertEqual(
            result["stop_reason"],
            "api_failure"
        )

    def test_13_empty_planner_protection(self):

        self.state["status"] = "planned"
        self.state["research_plan"] = []

        with self.assertRaises(ValueError):

            route_after_planning(self.state)

    def test_14_invalid_planner_status(self):

        self.state["status"] = "initialized"

        with self.assertRaises(ValueError):

            route_after_planning(self.state)

    def test_15_normal_stop_reasons(self):

        self.assertEqual(
            determine_stop_reason(self.state),
            "not_stopped"
        )

        self.state["is_sufficient"] = True

        self.assertEqual(
            determine_stop_reason(self.state),
            "evidence_sufficient"
        )

        self.state["is_sufficient"] = False
        self.state["iteration"] = 3

        self.assertEqual(
            determine_stop_reason(self.state),
            "max_iterations_reached"
        )

        self.state["iteration"] = 1
        self.state["status"] = "refinement_stalled"

        self.assertEqual(
            determine_stop_reason(self.state),
            "refinement_stalled"
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
