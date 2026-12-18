
from agents.explanation_agent import explain_topic

sample_material = """
Artificial Intelligence is a branch of computer science.
It enables machines to perform tasks that normally require
human intelligence, such as learning and problem-solving.
"""

try:
    result = explain_topic(
        topic="What is Artificial Intelligence?",
        study_material=sample_material,
        exam_style=False
    )

    print("\nEXPLANATION AGENT RESPONSE:\n")
    print(result)

except Exception as error:
    print("\nEXPLANATION AGENT ERROR:\n")
    print(error)
