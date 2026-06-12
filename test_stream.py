import asyncio
from src.generation import RAGOrchestrator
from src.config import settings

async def test():
    # Force settings if needed
    settings.EXTERNAL_CONTEXT_ENABLED = False
    
    orchestrator = RAGOrchestrator()
    print("Starting stream...")
    async for chunk in orchestrator.astream_answer("Hello", "nonexistent_hash", []):
        print("CHUNK:", chunk.strip())
        
if __name__ == "__main__":
    asyncio.run(test())
