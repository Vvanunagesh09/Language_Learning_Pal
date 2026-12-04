"""Local Ollama discovery and persistent semantic phrasing memory."""
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text:latest"
DATA_DIR = Path(__file__).resolve().parent / "data" / "chroma"


def ollama(path, payload=None, timeout=10):
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(BASE_URL + path, data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Ollama rejected {path} (HTTP {exc.code}). Check the installed model and available memory.") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError("Cannot reach Ollama on localhost:11434. Start Ollama and refresh the models.") from exc


def installed_models():
    names = [item["name"] for item in ollama("/api/tags")["models"]]
    chat = []
    for name in names:
        info = ollama("/api/show", {"model": name})
        if "completion" in info.get("capabilities", []) and not info.get("remote_host") and not info.get("remote_model"):
            chat.append(name)
    return sorted(chat), EMBED_MODEL in names


class Memory:
    def __init__(self, directory=DATA_DIR):
        import chromadb
        self.client = chromadb.PersistentClient(path=str(directory))
        self.turns = self.client.get_or_create_collection(
            name="phrasing_nomic_v1", embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    def retrieve(self, draft):
        vector = ollama("/api/embed", {"model": EMBED_MODEL, "input": draft, "truncate": False}, 90)["embeddings"][0]
        count = self.turns.count()
        if not count:
            return vector, []
        hits = self.turns.query(query_embeddings=[vector], n_results=min(3, count),
                                include=["documents", "distances"])
        examples = [json.loads(doc) for doc, dist in zip(hits["documents"][0], hits["distances"][0])
                    if dist <= 0.40]
        return vector, examples

    def save(self, turn_id, vector, scenario, draft, result, terms, session_id):
        record = {"original": draft, "professional": result.professional_bridge_version,
                  "phrasing_patterns": result.key_upgrades, "engineering_terms": terms}
        self.turns.upsert(ids=[turn_id], embeddings=[vector],
                          documents=[json.dumps(record, ensure_ascii=False)],
                          metadatas=[{"scenario": scenario, "session": session_id}])
