from openai import AsyncOpenAI
from agents import (
    Agent,
    Runner,
    OpenAIChatCompletionsModel,
    RunContextWrapper,
    ModelSettings,
    function_tool,
    input_guardrail,
    set_tracing_disabled,
    GuardrailFunctionOutput,
    TResponseInputItem,
)
from pydantic import BaseModel
import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

set_tracing_disabled(disabled=True)

gemini_api_key = os.getenv("GEMINI_KEY")

external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)


model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client,
)


# ------------------
# User Context Model
# ------------------
class UserContext(BaseModel):
    name: str
    member_id: str


# ------------------
# Library Gaurdrail Agent Output
# ------------------
class LibraryAgentOutput(BaseModel):
    is_not_related_to_library: bool
    reasoning: str


# ------------------
# Book Database
# ------------------
book_db = {"1984": 3, "The Hobbit": 0, "Harry Potter": 5, "Dune": 2}


# ------------------
# Guardrail Agent to block non-library queries
# ------------------
guardrail_agent = Agent(
    name="Guardrail Agent",
    instructions="You are a strict guardrail agent. Only allow library-related questions (books, availability, timings). if user question is not related to library, respond with 'is_not_related_to_library: True' else respond with 'is_not_related_to_library: False' also provide reasoning.",
    model=model,
    output_type=LibraryAgentOutput,
)


# ------------------
# Input Guardrail Function
# ------------------
@input_guardrail
async def guardrail_check(
    ctx: RunContextWrapper[None], agent: Agent, input: str
) -> GuardrailFunctionOutput:
    result = await Runner.run(guardrail_agent, input, context=ctx.context)

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.is_not_related_to_library,
    )


# ------------------
# Function Tools
# ------------------
@function_tool
def search_book(title: str) -> str:
    """Search if a book exists in the library."""
    return "Book found" if title in book_db else "Book not found"


# enable `check availablity` using member id (only for member)
def is_member(ctx: RunContextWrapper[UserContext], agent: Agent) -> bool:
    if ctx.context.member_id:
        return True
    return False


@function_tool(is_enabled=is_member)
def check_availability(title: str) -> str:
    """Check how many copies are available (only for members)."""
    return f"Copies available: {book_db[title]}"


@function_tool
def library_timings() -> str:
    """Get library timings."""
    return "Library is open from 9 AM to 6 PM, Monday to Sunday."


# ------------------
# Dynamic Instructions (personalization)
# ------------------
def personalize_instructions(
    ctx: RunContextWrapper[UserContext], agent: Agent[UserContext]
) -> str:
    return f"You are a helpful library assistant, Always greet the user by their name {ctx.context.name}."


# ------------------
# Library Assistant Agent
# ------------------
library_agent = Agent(
    name="Library Assistant",
    instructions=personalize_instructions,
    model=model,
    tools=[search_book, check_availability, library_timings],
    input_guardrails=[guardrail_check],
    model_settings=ModelSettings(
        temperature=0
    ),  # Set temperature to 0 for best focused results
)

# ------------------
# Testing
# ------------------
# if __name__ == "__main__":
user = UserContext(name="Hasnain", member_id="12345")

queries = [
    "Do you have Harry Potter?",
    "How many copies of The Hobbit are available?",
    "What time does the library open?",
]

for q in queries:
    result = Runner.run_sync(library_agent, input=q, context=user)
    print(f"{result.final_output}\n")
