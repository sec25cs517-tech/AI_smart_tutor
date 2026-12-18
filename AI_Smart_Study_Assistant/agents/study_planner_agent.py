"""CrewAI agent that creates daily timetables from a student's study goals."""

import json
from collections import defaultdict
from datetime import date, timedelta
from typing import TypedDict

from crewai import Agent, Crew, Process, Task
from litellm.exceptions import APIError, AuthenticationError
from openai import APIError as OpenAIAPIError

from utils.llm_utils import (
    CloudLLMConfigurationError,
    create_cloud_llm,
    format_llm_error,
)
from utils.study_planner import (
    StudyPlan,
    StudyTask,
    StudyTopic,
    TOPIC_DIFFICULTIES,
)


TASK_TYPES = ("study", "revision", "break")
TASK_PRIORITIES = ("High", "Medium", "Low")
MAX_FOCUS_SESSION_MINUTES = 120


class StudyPlannerError(RuntimeError):
    """Base error for safe, user-facing Study Planner failures."""


class StudyPlannerConfigurationError(StudyPlannerError):
    """Raised when cloud model settings are missing or invalid."""


class StudyPlannerInputError(StudyPlannerError):
    """Raised when study topics or daily study hours are invalid."""


class StudyPlannerResponseError(StudyPlannerError):
    """Raised when the cloud model does not return a usable timetable."""


class _RawStudyTask(TypedDict):
    """Fields required from the model before completion state is added."""

    task_date: str
    session_order: int
    subject: str
    topic: str
    task_type: str
    activity: str
    duration_minutes: int
    priority: str
    reason: str


def _validate_plan_response(
    response_text: str,
    study_topics: list[StudyTopic],
    available_hours_per_day: float,
    start_date: date,
) -> StudyPlan:
    """Validate the timetable and add safe defaults before the app saves it."""
    response_text = response_text.strip()

    if response_text.startswith("```"):
        response_text = response_text.split("\n", 1)[1]
        response_text = response_text.rsplit("```", 1)[0].strip()

    try:
        response_data = json.loads(response_text)

    except json.JSONDecodeError as error:

        raise StudyPlannerResponseError(
            "The cloud model did not return valid timetable data. Please try again."
        ) from error

    title = response_data.get("title")
    raw_tasks = response_data.get("tasks")
    if not isinstance(title, str) or not title.strip():
        raise StudyPlannerResponseError(
            "The generated study plan is missing a title.")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise StudyPlannerResponseError(
            "The generated study plan did not contain any tasks."
        )
    if len(raw_tasks) > 3000:
        raise StudyPlannerResponseError(
            "The generated study plan is too large to display. Try a shorter exam window."
        )

    topic_lookup = {
        (item["subject"].casefold(), item["topic"].casefold()): item
        for item in study_topics
    }
    exam_dates = {
        item["subject"].casefold(): date.fromisoformat(item["exam_date"])
        for item in study_topics
    }
    final_exam_date = max(exam_dates.values())
    tasks: list[StudyTask] = []
    tasks_by_date: dict[date, list[StudyTask]] = defaultdict(list)

    for raw_task in raw_tasks:
        if not isinstance(raw_task, dict):
            raise StudyPlannerResponseError(
                "The cloud model returned an invalid timetable task."
            )
        task_date_text = raw_task.get("task_date")
        if not isinstance(task_date_text, str):
            raise StudyPlannerResponseError(
                "A timetable task is missing its date."
            )
        try:
            task_date = date.fromisoformat(task_date_text)
        except ValueError as error:
            raise StudyPlannerResponseError(
                "A timetable task has an invalid date."
            ) from error
        session_order = raw_task.get("session_order")
        subject = raw_task.get("subject")
        topic = raw_task.get("topic")
        task_type = raw_task.get("task_type")
        activity = raw_task.get("activity")
        duration_minutes = raw_task.get("duration_minutes")
        priority = raw_task.get("priority")
        reason = raw_task.get("reason")

        if (
            type(session_order) is not int
            or session_order < 1
            or not isinstance(task_type, str)
            or task_type not in TASK_TYPES
            or not isinstance(subject, str)
            or not isinstance(topic, str)
            or not isinstance(activity, str)
            or not activity.strip()
            or type(duration_minutes) is not int
            or not isinstance(priority, str)
            or priority not in TASK_PRIORITIES
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise StudyPlannerResponseError(
                "The cloud model returned incomplete or invalid task details."
            )
        if task_date < start_date or task_date > final_exam_date:
            raise StudyPlannerResponseError(
                "A generated task falls outside the study-plan date range."
            )

        if task_type == "break":
            if subject != "Break" or topic != "Rest":
                raise StudyPlannerResponseError(
                    "A break reminder must use the subject 'Break' and topic 'Rest'."
                )
            if not 5 <= duration_minutes <= 20 or priority != "Low":
                raise StudyPlannerResponseError(
                    "Break reminders must last 5–20 minutes and have Low priority."
                )
            normalized_subject = "Break"
            normalized_topic = "Rest"
        else:
            topic_data = topic_lookup.get(
                (subject.casefold(), topic.casefold()))
            if topic_data is None:
                raise StudyPlannerResponseError(
                    "A generated task refers to a subject or topic you did not enter."
                )
            if task_date > date.fromisoformat(topic_data["exam_date"]):
                raise StudyPlannerResponseError(
                    "A generated task is scheduled after that subject's exam date."
                )
            if not 15 <= duration_minutes <= MAX_FOCUS_SESSION_MINUTES:
                raise StudyPlannerResponseError(
                    "Study and revision sessions must last 15–120 minutes."
                )
            normalized_subject = topic_data["subject"]
            normalized_topic = topic_data["topic"]

        task: StudyTask = {
            "task_date": task_date.isoformat(),
            "session_order": session_order,
            "subject": normalized_subject,
            "topic": normalized_topic,
            "task_type": task_type,
            "activity": activity.strip(),
            "duration_minutes": duration_minutes,
            "priority": priority,
            "reason": reason.strip(),
            "completed": False,
        }
        tasks.append(task)
        tasks_by_date[task_date].append(task)

    expected_dates = {
        start_date + timedelta(days=offset)
        for offset in range((final_exam_date - start_date).days + 1)
    }
    if set(tasks_by_date) != expected_dates:
        raise StudyPlannerResponseError(
            "The timetable must include each day from today through the final exam. "
            "Please try generating it again."
        )

    daily_study_limit = int(available_hours_per_day * 60)
    for task_date, daily_tasks in tasks_by_date.items():
        daily_tasks.sort(key=lambda task: task["session_order"])
        session_numbers = [task["session_order"] for task in daily_tasks]
        if session_numbers != list(range(1, len(daily_tasks) + 1)):
            raise StudyPlannerResponseError(
                "Each day's timetable must use consecutive session numbers."
            )

        focus_tasks = [
            task for task in daily_tasks if task["task_type"] != "break"
        ]
        break_tasks = [
            task for task in daily_tasks if task["task_type"] == "break"]
        if not focus_tasks or not break_tasks:
            raise StudyPlannerResponseError(
                "Each day needs study time and at least one scheduled break reminder."
            )
        if sum(task["duration_minutes"] for task in focus_tasks) > daily_study_limit:
            raise StudyPlannerResponseError(
                f"The timetable exceeds your daily study-hours limit on "
                f"{task_date.isoformat()}."
            )
        if len(break_tasks) < max(1, len(focus_tasks) // 2):
            raise StudyPlannerResponseError(
                "Add a break reminder after every two study or revision sessions."
            )

    tasks.sort(key=lambda task: (task["task_date"], task["session_order"]))
    return {"title": title.strip(), "tasks": tasks}


def generate_study_plan(
    study_topics: list[StudyTopic],
    available_hours_per_day: float,
    start_date: date | None = None,
    focus_areas: list[str] | None = None,
) -> StudyPlan:
    """Create a validated daily plan from the student's topic and exam inputs."""
    plan_start_date = start_date or date.today()
    if not study_topics:
        raise StudyPlannerInputError(
            "Add at least one topic before creating a plan.")
    if (
        not isinstance(available_hours_per_day, (int, float))
        or not 0.5 <= available_hours_per_day <= 12
        or available_hours_per_day * 2 % 1 != 0
    ):
        raise StudyPlannerInputError(
            "Available study time must be between 0.5 and 12 hours per day "
            "in half-hour steps."
        )

    for item in study_topics:
        if item["difficulty"] not in TOPIC_DIFFICULTIES:
            raise StudyPlannerInputError(
                "Each topic difficulty must be Easy, Medium, or Hard."
            )
        try:
            exam_date = date.fromisoformat(item["exam_date"])
        except ValueError as error:
            raise StudyPlannerInputError(
                "Enter exam dates using YYYY-MM-DD format."
            ) from error
        if exam_date < plan_start_date:
            raise StudyPlannerInputError("Exam dates cannot be in the past.")

    topic_lines = "\n".join(
        f"- {item['subject']} | {item['topic']} | {item['difficulty']} | "
        f"{item['exam_date']}"
        for item in study_topics
    )
    focus_description = "\n".join(
        f"- {area.strip()}" for area in (focus_areas or []) if area.strip()
    )
    MAX_FOCUS_CHARACTERS = 2000
    focus_description = focus_description[:MAX_FOCUS_CHARACTERS]
    if not focus_description:
        focus_description = "No evaluated weak areas were provided."
    final_exam_date = max(
        date.fromisoformat(item["exam_date"]) for item in study_topics
    )
    try:
        llm = create_cloud_llm()
    except CloudLLMConfigurationError as error:
        raise StudyPlannerConfigurationError(str(error)) from error

    planner_agent = Agent(
        role="Personal study timetable planner",
        goal=(
            "Create a realistic daily timetable that prioritizes difficult topics "
            "and approaching exams while including revision and breaks."
        ),
        backstory=(
            "You are a supportive study coach. You organize work into manageable "
            "sessions and respect the student's available study time."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
        allow_code_execution=False,
        respect_context_window=False,
        max_iter=3,
    )
    task = Task(
        description=(
            "Create a personalized study timetable beginning {start_date} and "
            "ending on the latest exam date, {final_exam_date}. The student has "
            "{available_hours_per_day} hours available for study each day.\n\n"
            "Student's subjects, topics, difficulty ratings, and exam dates:\n"
            "{study_topics}\n\n"
            "Evaluation Agent focus areas to prioritize, if any:\n"
            "{focus_areas}\n\n"
            "Return only one valid JSON object with a non-empty title and a tasks "
            "array. Schedule at least one study or revision task for every date "
            "from the start date through the final exam date. Do not schedule a "
            "subject after its own exam date.\n"
            "Each task must contain task_date (YYYY-MM-DD), session_order "
            "(starting at 1 for each day), subject, topic, task_type, activity, "
            "duration_minutes, priority, and reason.\n"
            "task_type must be study, revision, or break. For a break task use "
            "subject 'Break', topic 'Rest', Low priority, and a 5–20 minute "
            "duration. Include at least one break reminder every day and schedule "
            "a break after every two study or revision sessions. Break durations "
            "do not count against the available study hours.\n"
            "Study and revision sessions must be 15–120 minutes. Keep the sum of "
            "study and revision minutes on each day within the available daily "
            "study-hours limit. Use High, Medium, or Low priority. Explain why "
            "each study topic has its priority, giving extra attention to hard "
            "topics and near exam dates.\n"
            "Include revision tasks before each subject's exam, and make the "
            "activity specific (for example: active recall, practice problems, "
            "or a short review). Do not invent additional subjects or topics.\n\n"
            "The timetable is a recommended study aid, not a guarantee of academic "
            "results. Keep the schedule realistic and leave breaks for rest."
        ),
        expected_output=(
            "A valid JSON study plan with daily tasks through the final exam date, "
            "subject/topic priorities, revision sessions, and scheduled break reminders."
        ),
        agent=planner_agent,
        markdown=False,
    )
    crew = Crew(
        agents=[planner_agent],
        tasks=[task],
        process=Process.sequential,
        verbose=False,
        share_crew=False,
    )

    try:
        result = crew.kickoff(
            inputs={
                "start_date": plan_start_date.isoformat(),
                "final_exam_date": final_exam_date.isoformat(),
                "available_hours_per_day": available_hours_per_day,
                "study_topics": topic_lines,
                "focus_areas": focus_description,
            }
        )
    except (APIError, AuthenticationError, OpenAIAPIError) as error:
        raise StudyPlannerError(format_llm_error(error)) from error

    raw_response = getattr(result, "raw", str(result))

    if not isinstance(raw_response, str) or not raw_response.strip():
        raise StudyPlannerResponseError(
            "The cloud model returned an empty timetable. Please try again."
        )
    try:
        return _validate_plan_response(
            raw_response.strip(),
            study_topics,
            float(available_hours_per_day),
            plan_start_date,
        )
    except KeyError as error:
        raise StudyPlannerResponseError(
            "The timetable could not be matched to the provided topics and dates."
        ) from error
