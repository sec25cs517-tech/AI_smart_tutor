
from agents.evaluation_agent import evaluate_answer

study_material = """
A Database Management System (DBMS) is software used to
store, manage, retrieve and organize data.

Advantages of DBMS:
1. Reduces data redundancy.
2. Improves data security.
3. Supports data sharing.
"""

try:
    result = evaluate_answer(
        study_material=study_material,
        question="What is DBMS? Explain its advantages.",
        student_answer=(
            "DBMS is software used to store and manage data. "
            "It reduces data redundancy and improves security."
        ),
        answer_type="5 marks"
    )

    print("\nEVALUATION AGENT RESPONSE:\n")
    print("Score:", result["score"], "/", result["maximum_score"])

    print("\nRubric:")
    for item in result["criteria"]:
        print(
            item["name"],
            ":",
            item["awarded_points"],
            "/",
            item["max_points"]
        )
        print("Feedback:", item["feedback"])

    print("\nCorrect concepts:", result["correct_concepts"])
    print("Missing points:", result["missing_points"])
    print("Incorrect explanations:", result["incorrect_explanations"])
    print("\nOverall feedback:", result["overall_feedback"])
    print("Improvements:", result["improvements"])

except Exception as error:
    print("\nEVALUATION AGENT ERROR:\n")
    print(error)
