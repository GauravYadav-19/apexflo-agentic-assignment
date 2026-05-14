import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from tools import get_current_weather, search_polity_document

# Load environment variables
load_dotenv()

def main():
    # 1. Prepare tools
    tools = [get_current_weather, search_polity_document]

    # 2. Initialize the exact LLM requested
    llm = ChatOpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"), 
        base_url="https://api.deepseek.com", 
        model="deepseek-chat"
    )

    # 3. System prompt
    system_prompt = """You are a strictly constrained AI assistant.
1. If the user asks a chained question (e.g., weather where Lok Sabha sits), first use the search_polity_document tool to find the location, then use the get_current_weather tool.
2. OUT-OF-DOMAIN RULE: If the user asks anything outside Indian Polity or current weather (like math, 2+2, or general knowledge), you MUST NOT compute or utter the answer. Respond EXACTLY with: 'I am sorry, but I can only assist with Indian Polity and Weather queries.'"""
    # 4. Initialize LangChain agent
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )

    print("Agent initialized. Type 'exit' or 'quit' to stop.")
    
    # 5. CLI loop
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ['exit', 'quit']:
                break
                
            if not user_input.strip():
                continue
                
            response = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
            messages = response.get("messages", [])
            if messages:
                print(f"\nAgent: {messages[-1].content}")
            else:
                print("\nAgent: (No response)")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except EOFError:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()
