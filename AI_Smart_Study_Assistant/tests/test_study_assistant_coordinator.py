"""Tests for routing and handoffs between the study assistant agents."""

import json
import unittest
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import agents.study_assistant_coordinator as coordinator
from utils.llm_utils import CloudLLMConfigurationError


class StudyAssistantCoordinatorTests(unittest.TestCase):
    """Keep coordinator tests offline by mocking every cloud-model call."""

    def run_with_route(self, route: dict, **request_inputs):
        """Run the coordinator with a fixed route and no real CrewAI LLM."""
        class FakeRouteCrew:
            def __init__(self, **kwargs):
                pass

            def kickoff(self, inputs):
                return SimpleNamespace(raw=json.dumps(route))

        with (
            patch.object(coordinator, "create_cloud_llm", return_value=object()),
            patch.object(
                coordinator,
                "Agent",
                side_effect=lambda **kwargs: object(),
            ),
            patch.object(
                coordinator,
                "Task",
                side_effect=lambda **kwargs: object(),
            ),
            patch.object(
                coordinator,
                "Crew",
                side_effect=lambda **kwargs: FakeRouteCrew(),
            ),
        ):
            return coordinator.coordinate_study_request(
                student_request="Help me study photosynthesis.",
                **request_inputs,
            )

    def test_complete_cycle_passes_explanation_and_weak_areas_forward(self):
        route = {
            "agents": ["explanation", "quiz", "evaluation", "planner"],
            "focus_topic": "Photosynthesis",
            "clarification": "",
        }
        quiz = [
            {
                "prompt": "What is photosynthesis?",
                "options": ["A", "B", "C", "D"],
                "correct_option": 0,
                "reference_answer": None,
                "explanation": "Supported by the notes.",
            }
        ]
        evaluation = {
            "answer_type": "5 marks",
            "score": 3,
            "maximum_score": 5,
            "criteria": [],
            "correct_concepts": ["Identified the main process"],
            "missing_points": ["Explain the stages"],
            "incorrect_explanations": [],
            "overall_feedback": "Add the missing stages.",
            "improvements": ["Revise the stages in order."],
        }
        plan = {
            "title": "Photosynthesis revision",
            "tasks": [{"task_date": date.today().isoformat()}],
        }
        exam_date = (date.today() + timedelta(days=30)).isoformat()
        progress = []

        with (
            patch.object(
                coordinator,
                "explain_topic",
                return_value="A simple explanation.",
            ) as explain,
            patch.object(coordinator, "generate_quiz", return_value=quiz) as make_quiz,
            patch.object(
                coordinator,
                "evaluate_answer",
                return_value=evaluation,
            ) as evaluate,
            patch.object(coordinator, "save_evaluation_result"),
            patch.object(
                coordinator,
                "generate_study_plan",
                return_value=plan,
            ) as make_plan,
            patch.object(
                coordinator,
                "save_study_plan",
                return_value="saved-plan-id",
            ),
        ):
            result = self.run_with_route(
                route,
                study_material="Uploaded photosynthesis notes.",
                evaluation_question="Explain photosynthesis.",
                student_answer="It is a process.",
                subjects_text="Biology",
                topics_text="Biology | Photosynthesis | Hard",
                exam_dates_text=f"Biology | {exam_date}",
                progress_callback=progress.append,
            )

        self.assertEqual(
            result["agents"],
            ["explanation", "quiz", "evaluation", "planner"],
        )
        self.assertEqual(result["study_plan_id"], "saved-plan-id")
        self.assertIn("A simple explanation.", make_quiz.call_args.kwargs["focus"])
        self.assertIn(
            "Missing point: Explain the stages",
            make_plan.call_args.kwargs["focus_areas"],
        )
        self.assertEqual(
            [explain.call_count, make_quiz.call_count, evaluate.call_count, make_plan.call_count],
            [1, 1, 1, 1],
        )
        self.assertIn("not an official university mark", result["final_response"])
        self.assertEqual(len(progress), 4)

    def test_missing_notes_prevents_note_based_agents_from_running(self):
        route = {
            "agents": ["explanation", "quiz", "evaluation"],
            "focus_topic": "Photosynthesis",
            "clarification": "",
        }
        with (
            patch.object(coordinator, "explain_topic") as explain,
            patch.object(coordinator, "generate_quiz") as make_quiz,
            patch.object(coordinator, "evaluate_answer") as evaluate,
        ):
            result = self.run_with_route(route)

        self.assertEqual(result["agents"], [])
        self.assertIn("Upload and select study notes", result["clarification"])
        explain.assert_not_called()
        make_quiz.assert_not_called()
        evaluate.assert_not_called()

    def test_missing_cloud_configuration_is_reported_without_creating_a_crew(self):
        with (
            patch.object(
                coordinator,
                "create_cloud_llm",
                side_effect=CloudLLMConfigurationError(
                    "Add cloud model settings to .env."
                ),
            ),
            patch.object(coordinator, "Crew") as create_crew,
        ):
            with self.assertRaisesRegex(
                coordinator.StudyAssistantCoordinatorError,
                "Add cloud model settings to .env.",
            ):
                coordinator._route_student_request(
                    student_request="Explain photosynthesis.",
                    has_study_material=True,
                    has_written_answer=False,
                    has_planning_inputs=False,
                )

        create_crew.assert_not_called()


if __name__ == "__main__":
    unittest.main()
