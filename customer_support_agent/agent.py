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


def technical_support_node(state: GraphState) -> dict:
    """Generate a response for a technical support query."""

    customer_query = state["customer_query"]

    prompt = f"""
    You are a technical customer support assistant.

    Help the customer with their technical issue.

    Guidelines:
    - Understand the reported technical problem.
    - Provide clear, practical troubleshooting steps.
    - Use simple language.
    - Do not invent facts about the customer's system.
    - If the issue cannot be resolved with the available
      information, suggest contacting technical support.

    Customer Query:
    {customer_query}

    Generate a helpful customer support response.
    """

    result = llm.invoke(prompt)

    response = extract_llm_text(result.content)

    return {
        "response": response
    }

def billing_support_node(state: GraphState) -> dict:
    """Generate a response for a billing support query."""

    customer_query = state["customer_query"]

    prompt = f"""
    You are a billing customer support assistant.

    Help the customer with their billing-related query.

    Guidelines:
    - Understand the customer's billing concern.
    - Explain possible next steps clearly.
    - For payment issues, suggest checking the transaction
      and contacting the billing team if necessary.
    - Never claim that a refund or payment reversal
      has been completed unless it is confirmed.
    - Do not invent transaction details or account information.

    Customer Query:
    {customer_query}

    Generate a helpful customer support response.
    """

    result = llm.invoke(prompt)

    response = extract_llm_text(result.content)

    return {
        "response": response
    }

def general_support_node(state: GraphState) -> dict:
    """Generate a response for a general customer query."""

    customer_query = state["customer_query"]

    prompt = f"""
    You are a general customer support assistant.

    Help the customer with their general query.

    Guidelines:
    - Understand what information the customer needs.
    - Provide a clear and friendly answer.
    - Keep the response relevant to the question.
    - Do not invent company policies, product features,
      business hours, or other unsupported information.
    - If the required information is unavailable,
      explain that the customer should contact support.

    Customer Query:
    {customer_query}

    Generate a helpful customer support response.
    """

    result = llm.invoke(prompt)

    response = extract_llm_text(result.content)

    return {
        "response": response
    }

def extract_llm_text(content) -> str:
    """Extract text from Gemini response content."""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, str):
                text_parts.append(block)

            elif isinstance(block, dict):
                text = block.get("text")

                if isinstance(text, str):
                    text_parts.append(text)

        return "\n".join(text_parts).strip()

    return str(content).strip()

if __name__ == "__main__":

    # Test technical support node
    technical_state: GraphState = {
        "customer_query": "I cannot log in to my account."
    }

    technical_result = technical_support_node(technical_state)

    print("\nTechnical Support Response:")
    print(technical_result["response"])


    # Test billing support node
    billing_state: GraphState = {
        "customer_query": "I was charged twice for my subscription."
    }

    billing_result = billing_support_node(billing_state)

    print("\nBilling Support Response:")
    print(billing_result["response"])


    # Test general support node
    general_state: GraphState = {
        "customer_query": "What are the benefits of your product?"
    }

    general_result = general_support_node(general_state)

    print("\nGeneral Support Response:")
    print(general_result["response"])