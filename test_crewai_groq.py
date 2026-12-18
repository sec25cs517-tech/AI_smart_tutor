from dotenv import load_dotenv
from utils.llm_utils import create_cloud_llm

load_dotenv()

try:
    llm = create_cloud_llm()
    print("Groq connection configured successfully!")

    response = llm.call(
        messages=[
            {
                "role": "user",
                "content": "Explain artificial intelligence in two simple sentences."
            }
        ]
    )

    print("\nAI Response:")
    print(response)

except Exception as e:
    print("\nConnection failed:")
    print(e)
