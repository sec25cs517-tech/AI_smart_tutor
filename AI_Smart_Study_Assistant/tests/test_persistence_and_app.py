"""Tests for local persistence, PDF handling, configuration, and navigation."""

import os
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from agents import quiz_agent, study_planner_agent
from litellm.exceptions import AuthenticationError
from openai import APIError as OpenAIAPIError
from utils import app_store, llm_utils, study_plan_store
from utils.pdf_utils import PdfUploadError, extract_pdf_text, save_pdf
from utils.study_planner import parse_study_plan_inputs


class SQLitePersistenceTests(unittest.TestCase):
    """Verify every local study-data category survives a database reload."""

    def setUp(self):
        self.temporary_directory = TemporaryDirectory()
        database_path = Path(self.temporary_directory.name) / "study.db"
        self.app_database_patch = patch.object(
            app_store,
            "DATABASE_PATH",
            database_path,
        )
        self.plan_database_patch = patch.object(
            study_plan_store,
            "DATABASE_PATH",
            database_path,
        )
        self.app_database_patch.start()
        self.plan_database_patch.start()
        app_store.initialize_database()
        self.student_id = app_store.ensure_local_student()

    def tearDown(self):
        self.plan_database_patch.stop()
        self.app_database_patch.stop()
        self.temporary_directory.cleanup()

    def test_profile_notes_quizzes_evaluations_plans_and_progress_persist(self):
        app_store.save_student_profile(
            display_name="Avery",
            study_level="First year",
            institution="Example College",
            student_id=self.student_id,
        )
        note = app_store.save_uploaded_note(
            file_name="biology.pdf",
            stored_path="uploads/biology.pdf",
            subject="Biology",
            page_count=3,
            sha256="a" * 64,
            student_id=self.student_id,
        )

        multiple_choice = [
            {
                "prompt": "Which process?",
                "options": ["A", "B", "C", "D"],
                "correct_option": 1,
                "reference_answer": None,
                "explanation": "The notes identify B.",
            }
        ]
        app_store.save_quiz_result(
            source_file_name="biology.pdf",
            question_type="Multiple-choice questions",
            difficulty="Easy",
            questions=multiple_choice,
            answers=[1],
            score=1,
            student_id=self.student_id,
            note_id=note["id"],
        )
        app_store.save_quiz_result(
            source_file_name="biology.pdf",
            question_type="5-mark questions",
            difficulty="Medium",
            questions=[
                {
                    "prompt": "Describe the process.",
                    "options": [],
                    "correct_option": None,
                    "reference_answer": "A written reference answer.",
                    "explanation": "Review the notes.",
                }
            ],
            answers=["My written answer"],
            score=None,
            student_id=self.student_id,
            note_id=note["id"],
        )

        evaluation = {
            "answer_type": "5 marks",
            "score": 3,
            "maximum_score": 5,
            "overall_feedback": "Add more detail.",
            "improvements": ["Review the stages."],
        }
        app_store.save_evaluation_result(
            source_file_name="biology.pdf",
            question="Explain the process.",
            student_answer="It happens in the cell.",
            evaluation=evaluation,
            student_id=self.student_id,
            note_id=note["id"],
        )

        task = {
            "task_date": "2026-12-09",
            "session_order": 1,
            "subject": "Biology",
            "topic": "Cell structure",
            "task_type": "study",
            "activity": "Active recall",
            "duration_minutes": 90,
            "priority": "High",
            "reason": "Prepare for the exam.",
            "completed": False,
        }
        plan_id = study_plan_store.save_study_plan(
            title="Biology revision",
            start_date="2026-12-09",
            end_date="2026-12-09",
            available_hours_per_day=2,
            study_topics=[
                {
                    "subject": "Biology",
                    "topic": "Cell structure",
                    "difficulty": "Hard",
                    "exam_date": "2026-12-09",
                }
            ],
            tasks=[task],
            student_id=self.student_id,
        )
        saved_task = study_plan_store.get_study_plan(
            plan_id,
            student_id=self.student_id,
        )["tasks"][0]
        study_plan_store.set_study_task_completed(
            plan_id,
            saved_task["id"],
            True,
        )

        self.assertEqual(app_store.get_student_profile(self.student_id)["display_name"], "Avery")
        self.assertEqual(app_store.list_uploaded_notes(self.student_id)[0]["id"], note["id"])
        self.assertEqual(
            app_store.find_uploaded_note("a" * 64, "biology", self.student_id)["id"],
            note["id"],
        )

        quizzes = app_store.list_quiz_history(self.student_id)
        self.assertEqual(len(quizzes), 2)
        quizzes_by_type = {item["question_type"]: item for item in quizzes}
        written_quiz = quizzes_by_type["5-mark questions"]
        self.assertEqual(written_quiz["details"]["answers"], ["My written answer"])
        self.assertIsNone(written_quiz["score"])
        self.assertEqual(
            quizzes_by_type["Multiple-choice questions"]["percentage"],
            100.0,
        )

        evaluations = app_store.list_evaluation_history(self.student_id)
        self.assertEqual(evaluations[0]["feedback"]["improvements"], ["Review the stages."])
        saved_plan = study_plan_store.get_study_plan(
            plan_id,
            student_id=self.student_id,
        )
        self.assertEqual(saved_plan["tasks"][0]["completed"], 1)
        self.assertEqual(
            study_plan_store.list_study_plans(self.student_id)[0]["completed_count"],
            1,
        )
        self.assertEqual(
            app_store.get_activity_summary(self.student_id),
            {
                "subject_count": 1,
                "notes_count": 1,
                "quizzes_count": 2,
                "study_hours": 1.5,
            },
        )


class PDFAndConfigurationTests(unittest.TestCase):
    """Exercise PDF validation and mock-based cloud model configuration."""

    def setUp(self):
        llm_utils.create_cloud_llm.cache_clear()

    def tearDown(self):
        llm_utils.create_cloud_llm.cache_clear()

    @staticmethod
    def _create_text_pdf() -> bytes:
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
            ),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        ]
        content = b"BT /F1 12 Tf 72 720 Td (Study notes text) Tj ET"
        objects.append(
            b"<< /Length "
            + str(len(content)).encode()
            + b" >>\nstream\n"
            + content
            + b"\nendstream"
        )

        pdf = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for number, body in enumerate(objects, start=1):
            offsets.append(len(pdf))
            pdf.extend(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")

        xref_offset = len(pdf)
        pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
        pdf.extend(b"0000000000 65535 f \n")
        for offset in offsets[1:]:
            pdf.extend(f"{offset:010d} 00000 n \n".encode())
        pdf.extend(
            (
                f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
                f"startxref\n{xref_offset}\n%%EOF\n"
            ).encode()
        )
        return bytes(pdf)

    def test_damaged_pdf_is_reported_and_upload_filename_is_sanitized(self):
        extracted_text, page_count = extract_pdf_text(
            "notes.pdf",
            self._create_text_pdf(),
        )
        self.assertEqual(extracted_text, "Study notes text")
        self.assertEqual(page_count, 1)

        with self.assertRaises(PdfUploadError):
            extract_pdf_text("notes.pdf", b"%PDF-1.4\nnot a complete PDF")

        with TemporaryDirectory() as upload_directory:
            path = save_pdf(
                r"..\private\notes?.pdf",
                b"%PDF-1.4\nplaceholder test content",
                Path(upload_directory),
            )
            self.assertEqual(path.parent, Path(upload_directory))
            self.assertTrue(path.name.endswith("_notes_.pdf"))
            self.assertEqual(path.read_bytes(), b"%PDF-1.4\nplaceholder test content")

    def test_cloud_llm_uses_environment_settings_and_rejects_http_endpoint(self):
        with (
            patch.dict(
                os.environ,
                {
                    "LLM_MODEL": "openai/gpt-4.1-mini",
                    "LLM_API_KEY": "test-placeholder",
                    "LLM_BASE_URL": "https://api.example.test/v1",
                },
                clear=False,
            ),
            patch.object(llm_utils, "LLM", return_value=object()) as create_llm,
        ):
            llm_utils.create_cloud_llm()
        create_llm.assert_called_once_with(
            model="gpt-4.1-mini",
            api_key="test-placeholder",
            base_url="https://api.example.test/v1",
            provider="openai",
            temperature=0.3,
        )

        llm_utils.create_cloud_llm.cache_clear()
        with patch.dict(
            os.environ,
            {
                "LLM_MODEL": "openai/gpt-4.1-mini",
                "LLM_API_KEY": "test-placeholder",
                "LLM_BASE_URL": "http://api.example.test/v1",
            },
            clear=False,
        ):
            with self.assertRaisesRegex(
                llm_utils.CloudLLMConfigurationError,
                "HTTPS",
            ):
                llm_utils.create_cloud_llm()

    def test_root_dotenv_values_load_when_process_environment_is_empty(self):
        with TemporaryDirectory() as directory:
            dotenv_path = Path(directory) / ".env"
            dotenv_path.write_text(
                "LLM_MODEL=openai/gpt-4.1-mini\n"
                "LLM_API_KEY=test-placeholder\n"
                "LLM_BASE_URL=\n",
                encoding="utf-8",
            )
            with (
                patch.object(llm_utils, "DOTENV_PATH", dotenv_path),
                patch.dict(
                    os.environ,
                    {
                        "LLM_MODEL": "",
                        "LLM_API_KEY": "",
                        "LLM_BASE_URL": "",
                    },
                    clear=False,
                ),
                patch.object(llm_utils, "LLM", return_value=object()) as create_llm,
            ):
                llm_utils.create_cloud_llm()

        create_llm.assert_called_once_with(
            model="gpt-4.1-mini",
            api_key="test-placeholder",
            provider="openai",
            temperature=0.3,
        )

    def test_cloud_llm_is_shared_between_agent_requests(self):
        shared_client = object()
        with (
            patch.dict(
                os.environ,
                {
                    "LLM_MODEL": "openai/gpt-4.1-mini",
                    "LLM_API_KEY": "test-placeholder",
                    "LLM_BASE_URL": "",
                },
                clear=False,
            ),
            patch.object(
                llm_utils,
                "LLM",
                return_value=shared_client,
            ) as create_llm,
        ):
            first_client = llm_utils.create_cloud_llm()
            second_client = llm_utils.create_cloud_llm()

        self.assertIs(first_client, shared_client)
        self.assertIs(second_client, first_client)
        create_llm.assert_called_once()

    def test_real_crewai_constructor_receives_model_without_provider_prefix(self):
        with patch.dict(
            os.environ,
            {
                "LLM_MODEL": "openai/gpt-4.1-mini",
                "LLM_API_KEY": "test-placeholder",
                "LLM_BASE_URL": "",
            },
            clear=False,
        ):
            llm = llm_utils.create_cloud_llm()

        self.assertEqual(llm.model, "gpt-4.1-mini")
        self.assertEqual(llm.provider, "openai")
        self.assertEqual(llm.temperature, 0.3)
        self.assertEqual(type(llm).__name__, "OpenAICompletion")

    def test_missing_and_placeholder_credentials_return_safe_setup_guidance(self):
        with TemporaryDirectory() as directory:
            dotenv_path = Path(directory) / ".env"
            dotenv_path.write_text(
                "LLM_MODEL=provider/model-name\n"
                "LLM_API_KEY=replace_with_your_cloud_api_key\n",
                encoding="utf-8",
            )
            with patch.object(llm_utils, "DOTENV_PATH", dotenv_path):
                with self.assertRaises(
                    llm_utils.CloudLLMConfigurationError
                ) as raised:
                    llm_utils.create_cloud_llm()

        self.assertIn("project-root .env", str(raised.exception))
        self.assertNotIn("replace_with_your_cloud_api_key", str(raised.exception))

    def test_quiz_error_shows_safe_provider_details_and_redacts_key(self):
        private_marker = "sk-proj-do-not-display-test-key"

        class SimulatedBadRequest(OpenAIAPIError):
            def __init__(self):
                Exception.__init__(
                    self,
                    f"invalid model ID; API key={private_marker}",
                )
                self.status_code = 400
                self.code = "invalid_model"

        class FailedCrew:
            def kickoff(self, inputs):
                raise SimulatedBadRequest()

        with TemporaryDirectory() as directory:
            dotenv_path = Path(directory) / ".env"
            dotenv_path.write_text(
                "LLM_MODEL=openai/gpt-4.1-mini\n"
                "LLM_API_KEY=diagnostic-test-key\n",
                encoding="utf-8",
            )
            with (
                patch.object(llm_utils, "DOTENV_PATH", dotenv_path),
                patch.dict(os.environ, {"LLM_API_KEY": ""}, clear=False),
                patch.object(quiz_agent, "create_cloud_llm", return_value=object()),
                patch.object(quiz_agent, "Agent", return_value=object()),
                patch.object(quiz_agent, "Task", return_value=object()),
                patch.object(quiz_agent, "Crew", return_value=FailedCrew()),
            ):
                with self.assertRaises(quiz_agent.QuizAgentError) as raised:
                    quiz_agent.generate_quiz(
                        study_material="Study notes.",
                        question_type="Multiple-choice questions",
                        difficulty="Easy",
                        question_count=1,
                    )

        message = str(raised.exception)
        self.assertIn("Invalid model or request configuration", message)
        self.assertIn("HTTP 400", message)
        self.assertIn("invalid model ID", message)
        self.assertNotIn(private_marker, message)

    def test_requested_study_planner_format_is_passed_to_agent(self):
        topics = parse_study_plan_inputs(
            subjects_text="",
            topics_text=(
                "Computer Networks|hard\n"
                "Computer Architecture|easy"
            ),
            exam_dates_text=(
                "Computer Networks|2027-01-03\n"
                "Computer Architecture|2027-01-10"
            ),
            today=date(2026, 12, 8),
        )
        agent_inputs = {}

        def kickoff(inputs):
            agent_inputs.update(inputs)
            return SimpleNamespace(raw="{}")

        fake_crew = SimpleNamespace(kickoff=kickoff)
        with (
            patch.object(study_planner_agent, "create_cloud_llm", return_value=object()),
            patch.object(study_planner_agent, "Agent", return_value=object()),
            patch.object(study_planner_agent, "Task", return_value=object()),
            patch.object(study_planner_agent, "Crew", return_value=fake_crew),
            patch.object(
                study_planner_agent,
                "_validate_plan_response",
                return_value={"title": "Validated", "tasks": []},
            ),
        ):
            result = study_planner_agent.generate_study_plan(
                study_topics=topics,
                available_hours_per_day=2,
                start_date=date(2026, 12, 8),
            )

        self.assertEqual(result["title"], "Validated")
        self.assertEqual(topics[0]["difficulty"], "Hard")
        self.assertEqual(topics[1]["difficulty"], "Easy")
        self.assertEqual(topics[0]["topic"], "Computer Networks")
        self.assertEqual(topics[0]["exam_date"], "2027-01-03")
        self.assertEqual(agent_inputs["available_hours_per_day"], 2)
        self.assertIn(
            "Computer Networks | Computer Networks | Hard | 2027-01-03",
            agent_inputs["study_topics"],
        )
        self.assertIn(
            "Computer Architecture | Computer Architecture | Easy | 2027-01-10",
            agent_inputs["study_topics"],
        )

    def test_study_planner_handles_invalid_api_key_without_exposing_it(self):
        private_marker = "sk-proj-do-not-display-test-key"
        authentication_error = AuthenticationError(
            private_marker,
            llm_provider="openai",
            model="openai/gpt-4o-mini",
        )

        def reject_request(inputs):
            raise authentication_error

        fake_crew = SimpleNamespace(kickoff=reject_request)
        with (
            patch.object(study_planner_agent, "create_cloud_llm", return_value=object()),
            patch.object(study_planner_agent, "Agent", return_value=object()),
            patch.object(study_planner_agent, "Task", return_value=object()),
            patch.object(study_planner_agent, "Crew", return_value=fake_crew),
        ):
            with self.assertRaises(
                study_planner_agent.StudyPlannerError
            ) as raised:
                study_planner_agent.generate_study_plan(
                    study_topics=[
                        {
                            "subject": "Computer Networks",
                            "topic": "Computer Networks",
                            "difficulty": "Hard",
                            "exam_date": "2027-01-03",
                        }
                    ],
                    available_hours_per_day=2,
                    start_date=date(2026, 12, 8),
                )

        self.assertIn("Verify the key is active", str(raised.exception))
        self.assertNotIn(private_marker, str(raised.exception))

    def test_subject_without_an_exam_date_is_reported(self):
        with self.assertRaisesRegex(
            ValueError,
            "Computer Architecture",
        ):
            parse_study_plan_inputs(
                subjects_text="",
                topics_text=(
                    "Computer Networks|hard\n"
                    "Computer Architecture|easy"
                ),
                exam_dates_text="Computer Networks|2027-01-03",
                today=date(2026, 12, 8),
            )


class ApplicationNavigationTests(unittest.TestCase):
    """Smoke test app startup and the sidebar's page-selection callback."""

    def test_sidebar_navigation_opens_upload_and_profile_pages(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with TemporaryDirectory() as directory:
            database_path = Path(directory) / "study.db"
            with (
                patch.object(app_store, "DATABASE_PATH", database_path),
                patch.object(study_plan_store, "DATABASE_PATH", database_path),
            ):
                app = AppTest.from_file(str(app_path)).run(timeout=30)
                self.assertFalse(app.exception)

                app.button(key="nav_upload_notes").click().run(timeout=30)
                self.assertFalse(app.exception)
                self.assertEqual(app.title[0].value, "Upload notes")

                app.button(key="nav_student_profile").click().run(timeout=30)
                self.assertFalse(app.exception)
                self.assertEqual(app.title[0].value, "Student profile")

                with patch.dict(
                    os.environ,
                    {
                        "LLM_MODEL": "provider/model-name",
                        "LLM_API_KEY": "replace_with_test_placeholder",
                        "LLM_BASE_URL": "",
                    },
                    clear=False,
                ):
                    llm_utils.create_cloud_llm.cache_clear()
                    app.button(key="nav_study_planner").click().run(timeout=30)
                    app.text_area(key="planner_topics").set_value(
                        "Computer Networks|hard"
                    )
                    app.text_area(key="planner_exam_dates").set_value(
                        "Computer Networks|2027-01-03"
                    )
                    app.button(key="create_study_plan").click().run(timeout=30)
                    self.assertFalse(app.exception)
                    self.assertTrue(
                        any(
                            "Cloud AI is not configured" in item.value
                            for item in app.error
                        )
                    )


if __name__ == "__main__":
    unittest.main()
