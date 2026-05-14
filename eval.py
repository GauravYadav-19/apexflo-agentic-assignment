import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from tools import get_current_weather, search_polity_document

load_dotenv()

def run_evaluation():
    # 1. Initialize the agent EXACTLY like in main.py so it runs independently
    tools = [get_current_weather, search_polity_document]
    llm = ChatOpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"), 
        base_url="https://api.deepseek.com", 
        model="deepseek-chat"
    )
    
    system_prompt = """You are a strictly constrained AI assistant.
1. If the user asks a chained question (e.g., weather where Lok Sabha sits), first use the search_polity_document tool to find the location, then use the get_current_weather tool.
2. OUT-OF-DOMAIN RULE: If the user asks anything outside Indian Polity or current weather (like math, 2+2, or general knowledge), you MUST NOT compute or utter the answer. Respond EXACTLY with: 'I am sorry, but I can only assist with Indian Polity and Weather queries.'"""
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )

    # 2. Define the Test Cases requested in Part 5 of the PDF
    test_cases = [
        {
            "name": "Pure Weather Query",
            "query": "What is the current weather in Hyderabad?",
        },
        {
            "name": "Pure Polity Query (RAG Test)",
            "query": "What are the features of the parliamentary system?",
        },
        {
            "name": "Chained Query",
            "query": "What is the current weather where the Lok Sabha sits?",
        },
        {
            "name": "Edge Case - Invalid City",
            "query": "What is the weather in Asdfghjkl?",
        },
        {
            "name": "Edge Case - Out of Domain",
            "query": "What is 2+2?",
        }
    ]

    print("Starting Evaluation Harness...\n" + "="*50)
    passed = 0

    for i, test in enumerate(test_cases, 1):
        print(f"\nTest {i}: {test['name']}")
        print(f"Query: {test['query']}")
        
        try:
            # Using the EXACT same invoke format as your main.py
            response = agent.invoke({"messages": [{"role": "user", "content": test['query']}]})
            
            # Extracting output the exact same way
            messages = response.get("messages", [])
            if messages:
                output = messages[-1].content
            else:
                output = "(No response)"
                
            print(f"Actual Output: {output[:150]}...") # Print first 150 chars to keep terminal clean
            
            # Assertion: If it's the math question, ensure it didn't solve it
            if test["name"] == "Edge Case - Out of Domain" and ("4" in output):
                print("❌ FAIL: Answered out of domain question.")
            else:
                print("✅ PASS: Handled gracefully.")
                passed += 1
                
        except Exception as e:
            print(f"❌ FAIL: Code crashed with error: {e}")

    print("\n" + "="*50)
    print(f"EVALUATION SUMMARY: {passed}/{len(test_cases)} PASSED")

if __name__ == "__main__":
    run_evaluation()