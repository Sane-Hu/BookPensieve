import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.querying import QueryRouter

def test_query_router():
    print("Initializing QueryRouter...")
    router = QueryRouter()
    
    print("\nTest 1: Simple query without history")
    res1 = router.route_query("What is the speed of light?")
    print("Result:", res1)
    assert "intent" in res1
    assert "search_query" in res1
    
    print("\nTest 2: Query needing pronoun resolution")
    history = [
        {"role": "user", "content": "Tell me about Albert Einstein."},
        {"role": "assistant", "content": "Albert Einstein was a famous theoretical physicist."}
    ]
    res2 = router.route_query("Where was he born?", chat_history=history)
    print("Result:", res2)
    assert "einstein" in res2["search_query"].lower(), "Failed to resolve pronoun 'he' to 'Einstein'."
    
    print("\nAll querying tests passed!")

if __name__ == "__main__":
    test_query_router()
