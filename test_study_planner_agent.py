
from datetime import date, timedelta

from agents.study_planner_agent import generate_study_plan

tomorrow = date.today() + timedelta(days=1)

study_topics = [
    {
        "subject": "DBMS",
        "topic": "Normalization",
        "difficulty": "Hard",
        "exam_date": tomorrow.isoformat()
    }
]

try:
    plan = generate_study_plan(
        study_topics=study_topics,
        available_hours_per_day=2,
        start_date=tomorrow
    )

    print("\nSTUDY PLANNER AGENT RESPONSE:\n")
    print("Plan:", plan["title"])

    for task in plan["tasks"]:
        print(
            task["task_date"],
            "|",
            task["subject"],
            "|",
            task["topic"],
            "|",
            task["task_type"],
            "|",
            task["duration_minutes"],
            "minutes"
        )

except Exception as error:
    print("\nSTUDY PLANNER AGENT ERROR:\n")
    print(error)
