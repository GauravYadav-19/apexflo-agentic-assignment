* **What AI proposed:** AI suggested wrapping the whole weather API call in a generic `try/except Exception` block.
  **What I did instead:** I removed that and wrote specific catches for network timeouts and empty JSON responses from the geocoding API.
  **Why:** A generic except block just swallows actual logic bugs. The brief specifically asked to handle edge cases gracefully (Part 2), so I needed to catch exact failure states, not just mask them.

* **What AI proposed:** For out-of-domain questions, the AI simply added "decline to answer" to the prompt.
  **What I did instead:** During evaluation, I noticed the LLM was "thinking out loud" (e.g., it would say "2+2 is 4, but I cannot answer"). I updated the prompt to strictly forbid calculating the answer at all to prevent this prompt leakage.
  **Why:** LLMs tend to leak the answer before apologizing. A strict hard constraint stops it entirely.

* **What AI proposed:** For the RAG tool, AI's default code just passed whatever `similarity_search` found straight back to the agent.
  **What I did instead:** I injected a prompt constraint telling the agent to evaluate the chunks first and explicitly say "not found" if the exact answer wasn't there.
  **Why:** Vector DBs always return *something* (like the index or table of contents). If I didn't add this, the agent would hallucinate answers using irrelevant chunks, which violates the Part 2 requirements.

* **What AI proposed:** The AI automatically added `BufferMemory` to the CLI loop for conversational history.
  **What I did instead:** I completely stripped out the memory abstraction and kept the agent stateless.
  **Why:** The spec explicitly stated that cross-turn memory wasn't required. Keeping it would just waste tokens and add unnecessary latency.

* **What AI proposed:** The AI initially wanted to manually download the PDF and just provide a local file path.
  **What I did instead:** I forced it to use the `requests` library to programmatically fetch the PDF from the URL provided in the brief on the first run, and cache it locally.
  **Why:** Step 3 explicitly asked for a script to "programmatically download the provided PDF". Manually downloading it would fail the setup requirement.