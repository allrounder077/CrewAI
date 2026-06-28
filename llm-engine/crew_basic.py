from crewai import Agent, Task, Crew, Process, LLM

# 1. Point CrewAI at your local Ollama model
local_llm = LLM(
    model="ollama/qwen2.5:14b",
    base_url="http://localhost:11434"
)

# 2. Define your agents — each has a role, goal, and backstory
researcher = Agent(
    role="Game QA Automation Researcher",
    goal="Analyse automation challenges in game development and produce structured findings",
    backstory="""You are a senior QA automation engineer with 10 years of experience 
    in game testing. You specialise in Unreal Engine, Python automation frameworks, 
    and AI-driven testing approaches. You think systematically and produce clear, 
    structured analysis.""",
    llm=local_llm,
    verbose=True
)

writer = Agent(
    role="Technical Proposal Writer",
    goal="Transform technical research into a compelling, actionable proposal",
    backstory="""You are a technical writer who specialises in turning complex 
    engineering analysis into clear proposals that both technical leads and 
    business stakeholders can understand. You write concisely and always include 
    concrete next steps.""",
    llm=local_llm,
    verbose=True
)

# 3. Define tasks — what each agent actually does
research_task = Task(
    description="""Analyse the problem of automating UI regression testing in 
    Unreal Engine 5 games. Cover:
    - Current limitations of Gauntlet for UI testing
    - How computer vision (OpenCV/YOLO) can fill the gaps
    - What a hybrid Gauntlet + CV framework would look like
    - Key risks and how to mitigate them""",
    expected_output="A structured technical analysis with 4 clearly labelled sections",
    agent=researcher
)

writing_task = Task(
    description="""Using the research provided, write a concise technical proposal 
    (max 400 words) for implementing a hybrid UE5 UI automation framework. 
    Include: executive summary, proposed approach, 3 concrete deliverables, 
    and estimated timeline.""",
    expected_output="A professional technical proposal ready to send to a client or engineering lead",
    agent=writer,
    context=[research_task]  # writer receives researcher's output
)

# 4. Assemble the crew
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.sequential,  # researcher goes first, then writer
    verbose=True
)

# 5. Run it
print("\n" + "="*50)
print("STARTING CREW EXECUTION")
print("="*50 + "\n")

result = crew.kickoff()

print("\n" + "="*50)
print("FINAL OUTPUT")
print("="*50)
print(result)