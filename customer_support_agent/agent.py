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

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
    max_retries=2
)


class GraphState(TypedDict):
    customer_query: str
    ticket_category: NotRequired[str]
    response: NotRequired[str]
    status: NotRequired[str]


def classify_ticket(state:GraphState)-> dict:
    customer_query = state["customer_query"]
    prompt = f"""
    You are a customer support ticket classification assistant.

    Classify the following customer query into exactly
    one of these categories:

    1. Technical
    2. Billing
    3. General

    Classification guidelines:
    - Technical: Login issues, errors, crashes, bugs, application problems.
    - Billing: Payments, invoices, refunds, subscriptions, charges, bill issues.
    - General: Product information, business hours, general questions.

    Customer Query:
    {customer_query}

    Return only the category name.
    Do not provide any explanation.
    """
    result = llm.invoke(prompt)

    if isinstance(result.content, str):
        category = result.content.strip().lower()
    else:
        category = "".join(
            block["text"]
            for block in result.content
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip().lower()

    
    # Validate classification result
    valid_categories = {
        "technical": "Technical",
        "billing": "Billing",
        "general": "General"
    }

    if category not in valid_categories:
        raise ValueError(
            f"Invalid ticket category returned by LLM: {category}"
        )

    # Return state update
    return {
        "ticket_category": valid_categories[category]
    }


if __name__ == "__main__":

    initial_state: GraphState = {
        "customer_query": "I was charged twice for my subscription."
    }

    result = classify_ticket(initial_state)

    print("Classification Result:")
    print(result)