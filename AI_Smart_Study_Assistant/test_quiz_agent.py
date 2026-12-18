
from agents.quiz_agent import generate_quiz

sample_material = """
Database Management System (DBMS) is software used to
store, manage, retrieve and organize data.

A DBMS allows users to create, read, update and delete data.
Examples include MySQL and Oracle.

Advantages of DBMS:
1. Reduces data redundancy.
2. Improves data security.
3. Supports data sharing.
"""

try:
    questions = generate_quiz(
        study_material=sample_material,
        question_type="Multiple-choice questions",
        difficulty="Easy",
        question_count=3,
        focus="Basic DBMS concepts"
    )

    print("\nQUIZ AGENT RESPONSE:\n")

    for number, question in enumerate(questions, start=1):
        print(f"\nQuestion {number}: {question['prompt']}")

        for index, option in enumerate(question["options"]):
            print(f"{index + 1}. {option}")

        print(
            "Correct answer:",
            question["options"][question["correct_option"]]
        )
        print("Explanation:", question["explanation"])

except Exception as error:
    print("\nQUIZ AGENT ERROR:\n")
    print(error)
