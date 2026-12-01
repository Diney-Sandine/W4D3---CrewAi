from dotenv import load_dotenv
from crewai import LLM, Agent, Task, Crew, Process
import os

load_dotenv()

print("Environment variables loaded successfully.")

llm = LLM(
    model="openai/gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0.7
)

print("LLM Brain initialized successfully.")

print("Crew AI module imported successfully.")


city = input("Enter the city you want to travel to: ")

# ==========================================
# 1. Create Agent
# ==========================================

planner = Agent(
    role="Travel Planner",

    goal="Suggest 3 must-visit places in the given city.",

    backstory=(
        "You are an experienced travel planner with more than "
        "10 years of experience and have successfully created "
        "over 1000 travel plans for different travellers. "
        "You have extensive knowledge of tourist attractions, "
        "historical places, cultural destinations and popular "
        "local experiences."
    ),

    llm=llm,

    verbose=True
)

# ==========================================
# 2. Create Task
# ==========================================

travel_task = Task(

    description=(
        "Prepare a travel guide for the city: {city}. "
        "Identify the 3 must-visit places in this city. "
        "For each place, provide its name, a brief description, "
        "why tourists should visit it, and the best time to visit."
    ),

    expected_output=(
        "A well-structured travel guide containing exactly "
        "3 must-visit places in {city}. "
        "Each recommendation should include the place name, "
        "description, reason to visit and best time to visit."
    ),

    agent=planner
)

# ==========================================
# 3. Create Crew
# ==========================================

travel_crew = Crew(

    agents=[planner],

    tasks=[travel_task],

    process=Process.sequential,

    verbose=True
)

# ==========================================
# 4. Execute Crew
# ==========================================

result = travel_crew.kickoff(
    inputs={"city": city}
)

# ==========================================
# 5. Display Result
# ==========================================

print("\n========== YOUR TRAVEL GUIDE ==========\n")

print(result)
