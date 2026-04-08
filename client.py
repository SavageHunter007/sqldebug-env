import os
import requests
from typing import Dict, Any, Tuple

class OpenEnvClient:
    """Client wrapper for interacting with the SQLDebugEnv FastAPI server."""
    
    def __init__(self, url: str = None):
        self.url = url or os.environ.get("ENV_URL", "http://localhost:7860")
        
    def reset(self, task_name: str, seed: int = 42) -> Dict[str, Any]:
        resp = requests.post(
            f"{self.url}/reset", 
            json={"task_name": task_name, "seed": seed},
            timeout=30
        )
        resp.raise_for_status()
        return resp.json()
        
    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        resp = requests.post(
            f"{self.url}/step", 
            json=action,
            timeout=30
        )
        resp.raise_for_status()
        data = resp.json()
        return data["observation"], data["reward"], data["done"], data["info"]
