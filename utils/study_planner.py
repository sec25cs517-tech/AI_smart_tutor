"""Input parsing and shared data types for personalized study plans."""

from datetime import date, datetime
from typing import TypedDict


TOPIC_DIFFICULTIES = ("Easy", "Medium", "Hard")


class StudyPlanInputError(ValueError):
    """Raised when the student's subjects, topics, or exam dates are invalid."""


class StudyTopic(TypedDict):
    """A topic to schedule, including its difficulty and subject exam date."""

    subject: str
    topic: str
    difficulty: str
    exam_date: str


class StudyTask(TypedDict):
    """One scheduled study, revision, or break item."""

    task_date: str
    session_order: int
    subject: str
    topic: str
    task_type: str
    activity: str
    duration_minutes: int
    priority: str
    reason: str
    completed: bool


class StudyPlan(TypedDict):
    """The AI-generated title and validated timetable tasks."""

    title: str
    tasks: list[StudyTask]


def parse_study_plan_inputs(
    subjects_text: str,
    topics_text: str,
    exam_dates_text: str,
    today: date | None = None,
) -> list[StudyTopic]:
    """Parse subject-level or detailed topics and their exam dates."""
    current_date = today or date.today()
    raw_topics = []
    for line_number, line in enumerate(topics_text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) == 2 and all(parts):
            subject, difficulty_text = parts
            topic_name = subject
        elif len(parts) == 3 and all(parts):
            subject, topic_name, difficulty_text = parts
        else:
            raise StudyPlanInputError(
                f"Topic line {line_number} must look like "
                "'Computer Networks | Hard' or "
                "'Biology | Cell structure | Hard'."
            )
        raw_topics.append((line_number, subject, topic_name, difficulty_text))

    raw_exam_dates = []
    for line_number, line in enumerate(exam_dates_text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 2 or not all(parts):
            raise StudyPlanInputError(
                f"Exam-date line {line_number} must look like "
                "'Computer Networks | 2027-01-03'."
            )
        raw_exam_dates.append((line_number, parts[0], parts[1]))

    subjects = [
        subject.strip()
        for subject in subjects_text.split(",")
        if subject.strip()
    ]
    if not subjects:
        subjects = list(dict.fromkeys(subject for _, subject, _, _ in raw_topics))
    if not subjects:
        raise StudyPlanInputError(
            "Enter at least one subject or list subjects in Topics and difficulty."
        )

    subject_by_key: dict[str, str] = {}
    for subject in subjects:
        subject_key = subject.casefold()
        if subject_key in subject_by_key:
            raise StudyPlanInputError(f"Subject '{subject}' was entered more than once.")
        subject_by_key[subject_key] = subject

    exam_dates: dict[str, str] = {}
    for line_number, subject, date_text in raw_exam_dates:
        subject_key = subject.casefold()
        if subject_key not in subject_by_key:
            raise StudyPlanInputError(
                f"Exam-date line {line_number} names a subject not in the subjects list."
            )
        if subject_key in exam_dates:
            raise StudyPlanInputError(
                f"An exam date was entered more than once for "
                f"'{subject_by_key[subject_key]}'."
            )
        try:
            exam_date = datetime.strptime(date_text, "%Y-%m-%d").date()
        except ValueError as error:
            raise StudyPlanInputError(
                f"Exam-date line {line_number} must use YYYY-MM-DD format."
            ) from error
        if exam_date < current_date:
            raise StudyPlanInputError(
                f"The exam date for '{subject_by_key[subject_key]}' is in the past."
            )
        exam_dates[subject_key] = exam_date.isoformat()

    for _, subject, _, _ in raw_topics:
        if subject.casefold() not in subject_by_key:
            raise StudyPlanInputError(
                f"Topic subject '{subject}' is not in the subjects list."
            )

    if not raw_topics:
        raise StudyPlanInputError("Enter at least one topic to study.")

    missing_exam_dates = set(subject_by_key) - set(exam_dates)
    if missing_exam_dates:
        missing_names = ", ".join(
            subject_by_key[key] for key in sorted(missing_exam_dates)
        )
        raise StudyPlanInputError(
            f"Add an exam date for every subject. Missing: {missing_names}."
        )

    difficulty_by_key = {
        difficulty.casefold(): difficulty for difficulty in TOPIC_DIFFICULTIES
    }
    study_topics: list[StudyTopic] = []
    seen_topics: set[tuple[str, str]] = set()
    for line_number, subject, topic_name, difficulty_text in raw_topics:
        subject_key = subject.casefold()
        difficulty_key = difficulty_text.casefold()
        if difficulty_key not in difficulty_by_key:
            raise StudyPlanInputError(
                f"Topic line {line_number} difficulty must be Easy, Medium, or Hard."
            )
        topic_key = (subject_key, topic_name.casefold())
        if topic_key in seen_topics:
            raise StudyPlanInputError(
                f"Topic '{topic_name}' is listed more than once for "
                f"'{subject_by_key[subject_key]}'."
            )
        seen_topics.add(topic_key)
        study_topics.append(
            {
                "subject": subject_by_key[subject_key],
                "topic": topic_name,
                "difficulty": difficulty_by_key[difficulty_key],
                "exam_date": exam_dates[subject_key],
            }
        )

    subjects_with_topics = {topic["subject"].casefold() for topic in study_topics}
    subjects_without_topics = set(subject_by_key) - subjects_with_topics
    if subjects_without_topics:
        missing_names = ", ".join(
            subject_by_key[key] for key in sorted(subjects_without_topics)
        )
        raise StudyPlanInputError(
            f"Add at least one topic for every subject. Missing: {missing_names}."
        )

    return study_topics
