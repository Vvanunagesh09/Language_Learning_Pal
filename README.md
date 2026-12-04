# Language Learning Pal

A single-user local workplace communication app for engineering graduates. Bring a technical thought in your own words, including Telugu mixed with English, and turn it into an interview response, email, standup update or technical explanation.

## Agent workflow

Each submission runs three tasks in order. The supervisor sees the original technical draft alongside both workers' suggestions.

```mermaid
flowchart TD
    Draft["Draft and scenario"] --> Grammar["Grammar Architect"]
    Grammar --> Vocab["Vocab Stylist"]
    Draft --> Supervisor["Carrier Bridge Supervisor"]
    Grammar --> Supervisor
    Vocab --> Supervisor
    Memory["Retrieved phrasing examples"] --> Supervisor
    Supervisor --> Check{"Valid response structure?"}
    Check -->|Yes| Cards["Professional Bridge Version, Key Upgrades and Next Follow-Up"]
    Check -->|No| Retry["Keep draft for retry"]
```

## How phrasing memory works

With memory enabled, ChromaDB looks up earlier drafts by similarity. On a first run the crew can start with zero examples.

```mermaid
flowchart TD
    Start["Submit draft"] --> Mode{"Use phrasing memory?"}
    Mode -->|Yes| Embed["Embed draft with Ollama"]
    Embed --> Search["Find up to three similar drafts in ChromaDB"]
    Search --> Run["Run crew with matching examples"]
    Run --> Save["Save successful result and original draft"]
    Save -->|Success| Ready["Show response"]
    Save -->|Write fails| Pending["Show response and offer save retry"]
    Mode -->|No| Direct["Run crew with current exchange only"]
    Direct --> Ready
```

## Agent roles

Two workers refine the wording. One supervisor reconciles their suggestions with the original technical meaning. The chart counts configured agents.

```mermaid
pie showData
    title Agents by responsibility
    "Wording workers" : 2
    "Synthesis supervisor" : 1
```

## First run on Windows

Install Python 3.11 (64-bit) and the Ollama desktop application. Start Ollama. Open PowerShell in the extracted Language-Learning-Pal folder containing app.py. Run these commands one at a time:

```powershell
ollama pull llama3.1:8b
ollama pull nomic-embed-text
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For subsequent runs, start Ollama and use just the last command. Open http://localhost:8501 if the browser does not open automatically.

## macOS or Linux

Install Python 3.11 and Ollama. Start the Ollama app or run `ollama serve` in a separate terminal if the daemon is not already running. From the project folder:

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m streamlit run app.py
```

## Try a turn

Choose Standup Update and enter “Yesterday API timeout vachindi. I checked the logs; root cause is still unclear.” Select **Build my response**. Review the wording alongside the source. A faithful version should retain the timeout, the log check, and the uncertainty. To continue, select **Respond to the previous follow-up**, replace the editor text with your answer, and submit. Each scenario retains its latest exchange in the current browser session.

## How the agents work

- `agents.py` defines the Logic, Input and Execution prompts. CrewAI invokes the Grammar Architect, then the Vocab Stylist, then the Carrier Bridge Supervisor in a sequential crew. The supervisor receives both worker outputs, the original draft, any previous turn and relevant memory. Pydantic checks the final response shape, the one-to-three upgrade limit and the single follow-up question. Technical fidelity depends on model quality. Check figures, negation and ownership before using the response.
- `memory.py` uses Ollama embeddings and a persistent Chroma collection. It embeds the source draft, retrieves up to three similar previous examples within a cosine-distance cutoff, and stores the source, final wording, upgrades, and identifiable engineering acronyms or mixed-case identifiers. Other domain terms remain in the full text. An empty collection is valid on first use.
- `app.py` handles local model discovery, scenario-specific state, live task transitions and recoverable save failures. A pending save uses the same record ID on retry. Pending saves and conversation state last for the current Streamlit session.
- `requirements.txt` pins the application dependencies. `.streamlit/config.toml` selects the dark theme and binds the app to loopback.

## Operating locally

Initial installation and model pulls require internet. Generate responses using an installed local completion model. The local model list comes from Ollama on port 11434. Memory is single-user and shared by all sessions on this installation. Turn **Use phrasing memory** off to skip both retrieval and storage for a new turn. To back up existing memory, stop the app and copy the entire `data/chroma` directory. The database contains the original drafts in readable form.

If models are missing, run `ollama list`, check that the desktop app or daemon is running and select **Refresh models**. After an out-of-memory error, pull a smaller model with `ollama pull llama3.2:3b`, refresh and select it. Smaller models can produce weaker rewrites. If a model returns invalid structured output, revise the draft or switch back to the recommended model and retry.

## References

- [CrewAI Ollama configuration](https://docs.crewai.com/en/concepts/llms)
- [CrewAI releases](https://pypi.org/project/crewai/#history)
- [Ollama embeddings API](https://docs.ollama.com/api/embed)
- [Install Ollama](https://ollama.com/download)
