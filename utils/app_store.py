"""SQLite persistence for the local student profile and study activity."""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DATABASE_PATH = Path(__file__).resolve().parents[1] / "database" / "study_plans.db"
LOCAL_STUDENT_ID = "local-student"


class StudyDataStoreError(RuntimeError):
    """Raised when student, note, quiz, or evaluation data cannot be stored."""


def _create_tables(connection: sqlite3.Connection) -> None:
    """Create the profile and activity tables when the database is first used."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
            id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            study_level TEXT NOT NULL DEFAULT '',
            institution TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS uploaded_notes (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL REFERENCES students(id),
            file_name TEXT NOT NULL,
            stored_path TEXT NOT NULL,
            subject TEXT NOT NULL,
            page_count INTEGER NOT NULL CHECK (page_count > 0),
            sha256 TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            UNIQUE (student_id, subject, sha256)
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS uploaded_notes_by_student
        ON uploaded_notes(student_id, uploaded_at)
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS quiz_results (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL REFERENCES students(id),
            note_id TEXT REFERENCES uploaded_notes(id) ON DELETE SET NULL,
            source_file_name TEXT NOT NULL,
            question_type TEXT NOT NULL,
            difficulty TEXT NOT NULL,
            total_questions INTEGER NOT NULL CHECK (total_questions > 0),
            score INTEGER,
            percentage REAL,
            details_json TEXT NOT NULL,
            submitted_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS quiz_results_by_student
        ON quiz_results(student_id, submitted_at)
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS evaluation_history (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL REFERENCES students(id),
            note_id TEXT REFERENCES uploaded_notes(id) ON DELETE SET NULL,
            source_file_name TEXT NOT NULL,
            question TEXT NOT NULL,
            student_answer TEXT NOT NULL,
            answer_type TEXT NOT NULL,
            score INTEGER NOT NULL,
            maximum_score INTEGER NOT NULL,
            feedback_json TEXT NOT NULL,
            evaluated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS evaluation_history_by_student
        ON evaluation_history(student_id, evaluated_at)
        """
    )


def _connect() -> sqlite3.Connection:
    """Open the shared local database and ensure the new tables exist."""
    connection = None
    try:
        DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(DATABASE_PATH, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 10000")
        _create_tables(connection)
        return connection
    except (OSError, sqlite3.Error) as error:
        if connection is not None:
            connection.close()
        raise StudyDataStoreError(
            "The local study database could not be opened or initialized."
        ) from error


def initialize_database() -> None:
    """Initialize all tables, including the existing plan and task tables."""
    connection = _connect()
    connection.close()

    try:
        from utils.study_plan_store import (
            StudyPlanStoreError,
            initialize_study_plan_database,
        )

        initialize_study_plan_database()
    except StudyPlanStoreError as error:
        raise StudyDataStoreError(
            "The study-plan tables could not be initialized."
        ) from error


def ensure_local_student() -> str:
    """Create the single local profile row if this is a fresh installation."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    connection = _connect()
    try:
        with connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO students (
                    id, display_name, study_level, institution, created_at, updated_at
                ) VALUES (?, 'Student', '', '', ?, ?)
                """,
                (LOCAL_STUDENT_ID, now, now),
            )
        return LOCAL_STUDENT_ID
    except sqlite3.Error as error:
        raise StudyDataStoreError(
            "The local student profile could not be initialized."
        ) from error
    finally:
        connection.close()


def get_student_profile(student_id: str = LOCAL_STUDENT_ID) -> dict[str, str] | None:
    """Load one student's saved profile, or return None before first setup."""
    connection = _connect()
    try:
        row = connection.execute(
            """
            SELECT id, display_name, study_level, institution, created_at, updated_at
            FROM students
            WHERE id = ?
            """,
            (student_id,),
        ).fetchone()
        return dict(row) if row is not None else None
    except sqlite3.Error as error:
        raise StudyDataStoreError(
            "The student profile could not be read from SQLite."
        ) from error
    finally:
        connection.close()


def save_student_profile(
    display_name: str,
    study_level: str = "",
    institution: str = "",
    student_id: str = LOCAL_STUDENT_ID,
) -> None:
    """Create or update the local student's profile using bound SQL values."""
    cleaned_name = display_name.strip()
    cleaned_level = study_level.strip()
    cleaned_institution = institution.strip()
    if not cleaned_name:
        raise StudyDataStoreError("Enter a name for the student profile.")
    if len(cleaned_name) > 120 or len(cleaned_level) > 120:
        raise StudyDataStoreError("Profile text must be 120 characters or fewer.")
    if len(cleaned_institution) > 200:
        raise StudyDataStoreError("Institution must be 200 characters or fewer.")

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    connection = _connect()
    try:
        with connection:
            connection.execute(
                """
                INSERT INTO students (
                    id, display_name, study_level, institution, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    display_name = excluded.display_name,
                    study_level = excluded.study_level,
                    institution = excluded.institution,
                    updated_at = excluded.updated_at
                """,
                (
                    student_id,
                    cleaned_name,
                    cleaned_level,
                    cleaned_institution,
                    now,
                    now,
                ),
            )
    except sqlite3.Error as error:
        raise StudyDataStoreError(
            "The student profile could not be saved to SQLite."
        ) from error
    finally:
        connection.close()


def find_uploaded_note(
    sha256: str,
    subject: str,
    student_id: str = LOCAL_STUDENT_ID,
) -> dict[str, Any] | None:
    """Find an uploaded PDF already saved under the same subject."""
    connection = _connect()
    try:
        row = connection.execute(
            """
            SELECT id, student_id, file_name, stored_path, subject, page_count,
                   sha256, uploaded_at
            FROM uploaded_notes
            WHERE student_id = ? AND lower(subject) = lower(?) AND sha256 = ?
            """,
            (student_id, subject.strip(), sha256),
        ).fetchone()
        return dict(row) if row is not None else None
    except sqlite3.Error as error:
        raise StudyDataStoreError(
            "Saved uploaded-note metadata could not be searched."
        ) from error
    finally:
        connection.close()


def save_uploaded_note(
    file_name: str,
    stored_path: str,
    subject: str,
    page_count: int,
    sha256: str,
    student_id: str = LOCAL_STUDENT_ID,
) -> dict[str, Any]:
    """Persist metadata for a saved PDF without copying its extracted text."""
    if not file_name.strip() or not stored_path.strip() or not subject.strip():
        raise StudyDataStoreError(
            "The PDF name, saved path, and subject are required."
        )
    if type(page_count) is not int or page_count < 1:
        raise StudyDataStoreError("The PDF page count must be a positive integer.")
    if len(sha256) != 64 or any(
        character not in "0123456789abcdef" for character in sha256.lower()
    ):
        raise StudyDataStoreError("The PDF fingerprint is invalid.")

    note = {
        "id": uuid.uuid4().hex,
        "student_id": student_id,
        "file_name": file_name,
        "stored_path": stored_path,
        "subject": subject.strip(),
        "page_count": page_count,
        "sha256": sha256,
        "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    connection = _connect()
    try:
        with connection:
            connection.execute(
                """
                INSERT INTO uploaded_notes (
                    id, student_id, file_name, stored_path, subject, page_count,
                    sha256, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    note["id"],
                    note["student_id"],
                    note["file_name"],
                    note["stored_path"],
                    note["subject"],
                    note["page_count"],
                    note["sha256"],
                    note["uploaded_at"],
                ),
            )
        return note
    except sqlite3.IntegrityError as error:
        raise StudyDataStoreError(
            "This PDF is already saved under that subject."
        ) from error
    except sqlite3.Error as error:
        raise StudyDataStoreError(
            "Uploaded-note metadata could not be saved to SQLite."
        ) from error
    finally:
        connection.close()


def list_uploaded_notes(
    student_id: str = LOCAL_STUDENT_ID,
) -> list[dict[str, Any]]:
    """Return saved note metadata, newest uploads first."""
    connection = _connect()
    try:
        rows = connection.execute(
            """
            SELECT id, student_id, file_name, stored_path, subject, page_count,
                   sha256, uploaded_at
            FROM uploaded_notes
            WHERE student_id = ?
            ORDER BY uploaded_at DESC, id
            """,
            (student_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    except sqlite3.Error as error:
        raise StudyDataStoreError(
            "Uploaded-note metadata could not be read from SQLite."
        ) from error
    finally:
        connection.close()


def save_quiz_result(
    source_file_name: str,
    question_type: str,
    difficulty: str,
    questions: list[dict[str, Any]],
    answers: list[int | str],
    score: int | None,
    student_id: str = LOCAL_STUDENT_ID,
    note_id: str | None = None,
) -> str:
    """Save a submitted quiz attempt, including written answers when unscored."""
    if not questions or len(questions) != len(answers):
        raise StudyDataStoreError(
            "Quiz history needs one submitted answer for every question."
        )
    if score is not None and not 0 <= score <= len(questions):
        raise StudyDataStoreError("The quiz score is outside the valid range.")

    result_id = uuid.uuid4().hex
    percentage = (
        round(score / len(questions) * 100, 1) if score is not None else None
    )
    try:
        details_json = json.dumps(
            {"questions": questions, "answers": answers},
            ensure_ascii=True,
        )
    except (TypeError, ValueError) as error:
        raise StudyDataStoreError(
            "Quiz details could not be encoded for SQLite."
        ) from error
    connection = _connect()
    try:
        with connection:
            connection.execute(
                """
                INSERT INTO quiz_results (
                    id, student_id, note_id, source_file_name, question_type,
                    difficulty, total_questions, score, percentage, details_json,
                    submitted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result_id,
                    student_id,
                    note_id,
                    source_file_name,
                    question_type,
                    difficulty,
                    len(questions),
                    score,
                    percentage,
                    details_json,
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ),
            )
        return result_id
    except (sqlite3.Error, TypeError, ValueError) as error:
        raise StudyDataStoreError(
            "The submitted quiz result could not be saved to SQLite."
        ) from error
    finally:
        connection.close()


def list_quiz_history(
    student_id: str = LOCAL_STUDENT_ID,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return recent quiz attempts and their saved answer details."""
    if not 1 <= limit <= 200:
        raise StudyDataStoreError("Quiz-history limit must be from 1 to 200.")
    connection = _connect()
    try:
        rows = connection.execute(
            """
            SELECT id, note_id, source_file_name, question_type, difficulty,
                   total_questions, score, percentage, details_json, submitted_at
            FROM quiz_results
            WHERE student_id = ?
            ORDER BY submitted_at DESC
            LIMIT ?
            """,
            (student_id, limit),
        ).fetchall()
        history = []
        for row in rows:
            item = dict(row)
            try:
                item["details"] = json.loads(item.pop("details_json"))
            except json.JSONDecodeError as error:
                raise StudyDataStoreError(
                    "A saved quiz result could not be read."
                ) from error
            history.append(item)
        return history
    except sqlite3.Error as error:
        raise StudyDataStoreError(
            "Quiz history could not be read from SQLite."
        ) from error
    finally:
        connection.close()


def save_evaluation_result(
    source_file_name: str,
    question: str,
    student_answer: str,
    evaluation: dict[str, Any],
    student_id: str = LOCAL_STUDENT_ID,
    note_id: str | None = None,
) -> str:
    """Persist a written answer, its rubric score, and the complete feedback."""
    result_id = uuid.uuid4().hex
    try:
        feedback_json = json.dumps(evaluation, ensure_ascii=True)
    except (TypeError, ValueError) as error:
        raise StudyDataStoreError(
            "Evaluation feedback could not be encoded for SQLite."
        ) from error
    connection = _connect()
    try:
        with connection:
            connection.execute(
                """
                INSERT INTO evaluation_history (
                    id, student_id, note_id, source_file_name, question,
                    student_answer, answer_type, score, maximum_score,
                    feedback_json, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result_id,
                    student_id,
                    note_id,
                    source_file_name,
                    question.strip(),
                    student_answer.strip(),
                    evaluation["answer_type"],
                    evaluation["score"],
                    evaluation["maximum_score"],
                    feedback_json,
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ),
            )
        return result_id
    except (sqlite3.Error, KeyError, TypeError, ValueError) as error:
        raise StudyDataStoreError(
            "The answer evaluation could not be saved to SQLite."
        ) from error
    finally:
        connection.close()


def list_evaluation_history(
    student_id: str = LOCAL_STUDENT_ID,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return recent evaluated answers and their saved rubric feedback."""
    if not 1 <= limit <= 200:
        raise StudyDataStoreError(
            "Evaluation-history limit must be from 1 to 200."
        )
    connection = _connect()
    try:
        rows = connection.execute(
            """
            SELECT id, note_id, source_file_name, question, student_answer,
                   answer_type, score, maximum_score, feedback_json, evaluated_at
            FROM evaluation_history
            WHERE student_id = ?
            ORDER BY evaluated_at DESC
            LIMIT ?
            """,
            (student_id, limit),
        ).fetchall()
        history = []
        for row in rows:
            item = dict(row)
            try:
                item["feedback"] = json.loads(item.pop("feedback_json"))
            except json.JSONDecodeError as error:
                raise StudyDataStoreError(
                    "A saved answer evaluation could not be read."
                ) from error
            history.append(item)
        return history
    except sqlite3.Error as error:
        raise StudyDataStoreError(
            "Evaluation history could not be read from SQLite."
        ) from error
    finally:
        connection.close()


def get_activity_summary(
    student_id: str = LOCAL_STUDENT_ID,
) -> dict[str, int | float]:
    """Get dashboard totals for saved notes, quizzes, and completed study time."""
    connection = _connect()
    try:
        row = connection.execute(
            """
            SELECT
                (SELECT COUNT(DISTINCT subject) FROM uploaded_notes
                 WHERE student_id = ?) AS subject_count,
                (SELECT COUNT(*) FROM uploaded_notes
                 WHERE student_id = ?) AS notes_count,
                (SELECT COUNT(*) FROM quiz_results
                 WHERE student_id = ?) AS quizzes_count,
                (SELECT COALESCE(SUM(tasks.duration_minutes), 0)
                 FROM study_plan_tasks AS tasks
                 JOIN study_plans AS plans ON plans.id = tasks.plan_id
                 WHERE tasks.completed = 1
                   AND (plans.student_id = ? OR plans.student_id IS NULL)
                   AND tasks.task_type != 'break') AS completed_minutes
            """,
            (student_id, student_id, student_id, student_id),
        ).fetchone()
        return {
            "subject_count": int(row["subject_count"]),
            "notes_count": int(row["notes_count"]),
            "quizzes_count": int(row["quizzes_count"]),
            "study_hours": round(row["completed_minutes"] / 60, 1),
        }
    except sqlite3.Error as error:
        raise StudyDataStoreError(
            "Dashboard study totals could not be loaded from SQLite."
        ) from error
    finally:
        connection.close()
