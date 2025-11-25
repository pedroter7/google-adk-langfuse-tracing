from google.adk import Agent

root_agent = Agent(
    model='gemini-2.5-flash',
    name='root_agent',
    description="Helpful assistant.",
    instruction="You are a helpful assistant.",
)