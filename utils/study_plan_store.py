"""SQLite storage helpers for generated study plans and completion progress."""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path


DATABASE_PATH = Path(__file__).resolve().parents[1] / "database" / "study_plans.db"


class StudyPlanStoreError(RuntimeError):
    """Raised when a study plan or its progress cannot be stored or read."""


def _connect() -> sqlite3.Connection:
    """Open the local database and enable cascading task cleanup."""
    try:
        DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(DATABASE_PATH, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection
    except (OSError, sqlite3.Error) as error:
        raise StudyPlanStoreError(
            "The local study-plan database could not be opened."
        ) from error


def _create_tables(connection: sqlite3.Connection) -> None:
    """Create the plan and task tables the first time they are needed."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS study_plans (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,
            available_hours_per_day REAL NOT NULL,
            created_at TEXT NOT NULL,
            inputs_json TEXT NOT NULL,
            student_id TEXT
        )
        """
    )
    existing_columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(study_plans)").fetchall()
    }
    if "student_id" not in existing_columns:
        connection.execute("ALTER TABLE study_plans ADD COLUMN student_id TEXT")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS study_plan_tasks (
            id TEXT PRIMARY KEY,
            plan_id TEXT NOT NULL REFERENCES study_plans(id) ON DELETE CASCADE,
            task_date TEXT NOT NULL,
            session_order INTEGER NOT NULL,
            subject TEXT NOT NULL,
            topic TEXT NOT NULL,
            task_type TEXT NOT NULL CHECK (task_type IN ('study', 'revision', 'break')),
            activity TEXT NOT NULL,
            duration_minutes INTEGER NOT NULL CHECK (duration_minutes > 0),
            priority TEXT NOT NULL CHECK (priority IN ('High', 'Medium', 'Low')),
            reason TEXT NOT NULL,
            completed INTEGER NOT NULL DEFAULT 0 CHECK (completed IN (0, 1)),
            UNIQUE (plan_id, task_date, session_order)
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS study_plan_tasks_by_date
        ON study_plan_tasks(plan_id, task_date, session_order)
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS study_plans_by_student
        ON study_plans(student_id, created_at)
        """
    )


def initialize_study_plan_database() -> None:
    """Create or safely migrate the study-plan tables."""
    connection = _connect()
    try:
        with connection:
            _create_tables(connection)
    except sqlite3.Error as error:
        raise StudyPlanStoreError(
            "The local study-plan database could not be initialized."
        ) from error
    finally:
        connection.close()


def save_study_plan(
    title: str,
    start_date: str,
    end_date: str,
    available_hours_per_day: float,
    study_topics: list[dict[str, str]],
    tasks: list[dict],
    student_id: str | None = None,
) -> str:
    """Save plan details and all generated tasks in one transaction."""
    plan_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    inputs_json = json.dumps(
        {
            "available_hours_per_day": available_hours_per_day,
            "study_topics": study_topics,
        },
        ensure_ascii=True,
    )
    task_rows = [
        (
            uuid.uuid4().hex,
            plan_id,
            task["task_date"],
            task["session_order"],
            task["subject"],
            task["topic"],
            task["task_type"],
            task["activity"],
            task["duration_minutes"],
            task["priority"],
            task["reason"],
            int(task.get("completed", False)),
        )
        for task in tasks
    ]

    connection = _connect()
    try:
        with connection:
            _create_tables(connection)
            connection.execute(
                """
                INSERT INTO study_plans (
                    id, title, start_date, end_date, available_hours_per_day,
                    created_at, inputs_json, student_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plan_id,
                    title,
                    start_date,
                    end_date,
                    available_hours_per_day,
                    created_at,
                    inputs_json,
                    student_id,
                ),
            )
            connection.executemany(
                """
                INSERT INTO study_plan_tasks (
                    id, plan_id, task_date, session_order, subject, topic,
                    task_type, activity, duration_minutes, priority, reason, completed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                task_rows,
            )
    except sqlite3.Error as error:
        raise StudyPlanStoreError(
            "The study plan could not be saved to the local database."
        ) from error
    finally:
        connection.close()
    return plan_id


def list_study_plans(student_id: str | None = None) -> list[dict]:
    """Return saved plan summaries, newest first, with task completion counts."""
    connection = _connect()
    try:
        _create_tables(connection)
        query = """
            SELECT
                plans.id,
                plans.student_id,
                plans.title,
                plans.start_date,
                plans.end_date,
                plans.created_at,
                COUNT(tasks.id) AS task_count,
                COALESCE(SUM(tasks.completed), 0) AS completed_count
            FROM study_plans AS plans
            LEFT JOIN study_plan_tasks AS tasks ON tasks.plan_id = plans.id
        """
        parameters: tuple[str, ...] = ()
        if student_id is not None:
            query += " WHERE plans.student_id = ? OR plans.student_id IS NULL"
            parameters = (student_id,)
        query += """
            GROUP BY plans.id
            ORDER BY plans.created_at DESC
            """
        rows = connection.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]
    except sqlite3.Error as error:
        raise StudyPlanStoreError(
            "Saved study plans could not be read from the local database."
        ) from error
    finally:
        connection.close()


def get_study_plan(
    plan_id: str,
    student_id: str | None = None,
) -> dict | None:
    """Return one saved plan and its ordered tasks, or None if it no longer exists."""
    connection = _connect()
    try:
        _create_tables(connection)
        query = "SELECT * FROM study_plans WHERE id = ?"
        parameters: tuple[str, ...] = (plan_id,)
        if student_id is not None:
            query += " AND (student_id = ? OR student_id IS NULL)"
            parameters = (plan_id, student_id)
        plan_row = connection.execute(query, parameters).fetchone()
        if plan_row is None:
            return None

        plan = dict(plan_row)
        try:
            plan["inputs"] = json.loads(plan.pop("inputs_json"))
        except json.JSONDecodeError as error:
            raise StudyPlanStoreError(
                "The saved study-plan inputs could not be read."
            ) from error
        task_rows = connection.execute(
            """
            SELECT
                id, task_date, session_order, subject, topic, task_type,
                activity, duration_minutes, priority, reason, completed
            FROM study_plan_tasks
            WHERE plan_id = ?
            ORDER BY task_date, session_order
            """,
            (plan_id,),
        ).fetchall()
        plan["tasks"] = [dict(row) for row in task_rows]
        return plan
    except sqlite3.Error as error:
        raise StudyPlanStoreError(
            "The selected study plan could not be loaded."
        ) from error
    finally:
        connection.close()


def set_study_task_completed(
    plan_id: str,
    task_id: str,
    completed: bool,
) -> None:
    """Persist a student's completed/not-completed choice for one task."""
    connection = _connect()
    try:
        with connection:
            _create_tables(connection)
            cursor = connection.execute(
                """
                UPDATE study_plan_tasks
                SET completed = ?
                WHERE id = ? AND plan_id = ?
                """,
                (int(completed), task_id, plan_id),
            )
            if cursor.rowcount != 1:
                raise StudyPlanStoreError(
                    "That task could not be found in the selected study plan."
                )
    except sqlite3.Error as error:
        raise StudyPlanStoreError(
            "The task completion status could not be saved."
        ) from error
    finally:
        connection.close()
