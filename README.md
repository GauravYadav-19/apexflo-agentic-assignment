# Agentic AI Interview Assignment - Gaurav Yadav

A CLI-based LangChain ReAct agent that answers Indian Polity questions using a local RAG pipeline and fetches real-time weather using external APIs.

## 🛠️ Setup & Installation

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables:**
  Create a .env file in the root directory and add your API key. (Note: The system is configured to use DeepSeek via OpenAI SDK for rate-limit safety during testing, as noted in NOTES.md)
   ```bash
   DEEPSEEK_API_KEY="sk-xxxxxxxxxxxxxxxxxxxx"
   ```

## 🚀 Running the Agent

Execute the main script. The agent will automatically download and cache the PDF on the first run.

```bash
python main.py
```

## 🧪 Testing with Evaluation Script

To run the automated tests defined in Part 5 of the brief, use:

```bash
python eval.py
```

## 🏗️ Architecture & Design

* **Model:** DeepSeek v4 Flash (Configured for speed)  
* **Framework:** LangChain ReAct Agent  
* **Vector Store:** ChromaDB (Local, in-memory)  
* **Weather:** OpenWeatherMap API  
* **Geocoding:** OpenCage API

The system is strictly typed and follows a synchronous execution model for maximum stability.