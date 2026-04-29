from llm_config import llm
from agents import tools
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

system_message = (
    "You are an intelligent book assistant querying a RAG database. "
    "If the user asks what book you have or what the title is, you MUST use the search_book_knowledge "
    "tool with a query like 'book title' or 'author'. The tool will return chunks of text along with their Original Metadata. "
    "Read the filename in the Metadata to figure out the exact title of the book! "
    "Keep your answers conversational and accurate based entirely on the retrieved data."
)


memory = MemorySaver()

agent = create_agent(llm, tools, system_prompt=system_message, checkpointer=memory)

def run_chat():
    print("==================================================")
    print("   Welcome to the Book RAG Assistant (With Memory)! ")
    print("   Type 'exit' to quit at any time.")
    print("==================================================\n")
    
    thread_config = {"configurable": {"thread_id": "user_session_1"}}
    
    while True:
        try:
            user_input = input("You: ")
            
            if user_input.lower().strip() in ['exit', 'quit']:
                print("Goodbye!")
                break
                
            if not user_input.strip():
                continue
                
            print("Thinking...")
            response = agent.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=thread_config
            )
            
            final_content = response["messages"][-1].content
            
            if isinstance(final_content, list):
                parsed_pieces = []
                for piece in final_content:
                    if isinstance(piece, dict):
                        parsed_pieces.append(piece.get("text", str(piece)))
                    else:
                        parsed_pieces.append(str(piece))
                final_response = "".join(parsed_pieces)
            else:
                final_response = str(final_content)
                
            print(f"\nAgent: {final_response}\n")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")

if __name__ == "__main__":
    run_chat()
