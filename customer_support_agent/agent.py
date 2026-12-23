from typing import TypedDict, NotRequired

class GraphState(TypedDict):
    customer_query: str
    ticket_category: NotRequired[str]
    response: NotRequired[str]
    status: NotRequired[str]
