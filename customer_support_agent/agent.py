from typing import TypedDict, NotRequired
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Read Gemini API key
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY is missing. "
        "Please configure it in the .env file."
    )


class GraphState(TypedDict):
    customer_query: str
    ticket_category: NotRequired[str]
    response: NotRequired[str]
    status: NotRequired[str]


# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
    max_retries=2
)

response = llm.invoke("who is prime minister of india?")
print(response)