"""Phase 5 — LLM-Based Spatial Reasoning over a 3D Scene Graph."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import requests


def load_scene_graph_3d(filepath: str) -> Dict[str, Any]:
    """Load a 3D scene graph JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def format_scene_context(
    scene_graph: Dict[str, Any], top_k: Optional[int] = None
) -> str:
    """Serialize 3D object centroids and observation counts into an LLM prompt context."""
    objects = scene_graph.get("objects", [])
    if not objects:
        return "The scene is empty."

    if top_k is not None and top_k > 0:
        objects = sorted(
            objects, key=lambda o: o.get("observations", 0), reverse=True
        )[:top_k]

    context = (
        "The following objects were detected in the 3D scene, "
        "along with their 3D coordinates (X, Y, Z):\n"
    )
    for obj in objects:
        name = obj["name"]
        pos = obj["position"]
        obs = obj["observations"]
        rx, ry, rz = round(pos[0], 2), round(pos[1], 2), round(pos[2], 2)
        context += (
            f"- A {name} located at position [X: {rx}, Y: {ry}, Z: {rz}] "
            f"(Aggregated from {obs} views)\n"
        )
    return context


def query_huggingface(context: str, user_query: str) -> str:
    """Query HuggingFace Inference API (Mistral-7B-Instruct-v0.2)."""
    print("\nQuerying HuggingFace Free Inference API (Mistral-7B)...")
    api_url = (
        "https://api-inference.huggingface.co/models/"
        "mistralai/Mistral-7B-Instruct-v0.2"
    )
    prompt = (
        "<s>[INST] You are an intelligent 3D spatial reasoning agent analyzing a 3D scene "
        "reconstructed from a monocular video. You are provided with a semantic scene graph "
        f"containing coordinates.\n\nContext about the room:\n{context}\n\n"
        f"Question: {user_query} [/INST]"
    )

    try:
        response = requests.post(
            api_url,
            json={"inputs": prompt, "parameters": {"max_new_tokens": 300, "temperature": 0.2}},
            timeout=30,
        )
        if response.status_code == 200:
            result = response.json()[0]["generated_text"]
            return result.split("[/INST]")[-1].strip()
        return f"HuggingFace Rate Limited / Error: {response.text}"
    except Exception as e:
        return f"Request failed: {e}"


def query_gemini(context: str, user_query: str, api_key: str) -> str:
    """Query Google Gemini via google-generativeai (dynamically selects available Flash model)."""
    import warnings

    warnings.filterwarnings("ignore", category=FutureWarning, module="google.api_core")

    try:
        import google.generativeai as genai
    except ImportError:
        return "Error: google-generativeai package not installed. Run `pip install google-generativeai`"

    if not api_key:
        return "Error: Gemini requires an API key (set GEMINI_API_KEY or pass --api_key)."

    print("\nQuerying Google Gemini...")
    genai.configure(api_key=api_key)

    try:
        models = [
            m.name
            for m in genai.list_models()
            if "generateContent" in m.supported_generation_methods
        ]
        if not models:
            return "Error: No generative models available for this API key."

        target_model = next(
            (m for m in models if "flash" in m and "exp" not in m), models[0]
        )
        model = genai.GenerativeModel(target_model)

        prompt = (
            "You are an intelligent 3D spatial reasoning agent analyzing a 3D scene "
            "reconstructed from a monocular video. You are provided with a semantic scene graph.\n\n"
            f"Context about the room:\n{context}\n\nQuestion: {user_query}"
        )

        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Gemini Error: {e}"


def query_openai(context: str, user_query: str, api_key: str) -> str:
    """Query OpenAI GPT-4o chat completions."""
    try:
        from openai import OpenAI
    except ImportError:
        return "Error: openai package not installed."

    if not api_key:
        return "Error: OpenAI requires an API key (set OPENAI_API_KEY or pass --api_key)."

    print("\nQuerying OpenAI GPT-4o...")
    client = OpenAI(api_key=api_key)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a 3D spatial reasoning agent analyzing a 3D scene "
                "reconstructed from a monocular video. You are provided with a semantic scene graph."
            ),
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{user_query}"},
    ]
    try:
        response = client.chat.completions.create(
            model="gpt-4o", messages=messages, temperature=0.2
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        return f"OpenAI Error: {e}"


class SpatialAgent:
    """Stateful spatial reasoning agent backed by a serialized 3D scene graph."""

    def __init__(
        self,
        scene_graph_path: str,
        provider: str = "gemini",
        api_key: Optional[str] = None,
        top_k: int = 50,
    ) -> None:
        self.scene_graph_path = Path(scene_graph_path)
        if not self.scene_graph_path.exists():
            raise FileNotFoundError(f"Missing 3D Scene Graph at {self.scene_graph_path}")

        self.provider = provider.lower()
        self.api_key = api_key or ""
        self.scene_graph = load_scene_graph_3d(str(self.scene_graph_path))
        self.context = format_scene_context(self.scene_graph, top_k=top_k)

    def query(self, user_query: str) -> str:
        """Execute a natural-language spatial query against the loaded scene graph."""
        if self.provider == "huggingface":
            return query_huggingface(self.context, user_query)
        if self.provider == "gemini":
            return query_gemini(self.context, user_query, self.api_key)
        if self.provider == "openai":
            return query_openai(self.context, user_query, self.api_key)
        raise ValueError(f"Unsupported LLM provider: {self.provider}")


def interactive_agent(
    scene_graph_path: str, provider: str, api_key: Optional[str]
) -> None:
    """Run an interactive CLI REPL for spatial queries."""
    path = Path(scene_graph_path)
    if not path.exists():
        print(f"Error: Missing 3D Scene Graph at {path}")
        raise SystemExit(1)

    agent = SpatialAgent(str(path), provider=provider, api_key=api_key)

    print("=========================================")
    print(f"Spatial Intelligence Agent ({provider.upper()})")
    print("=========================================")
    print(f"Loaded {len(agent.scene_graph.get('objects', []))} semantic objects into memory.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            query = input("User Query > ")
            if query.lower() in ["exit", "quit", "q"]:
                break
            res = agent.query(query)
            print("\n[LLM Response]")
            print(res)
            print("-" * 50)
        except KeyboardInterrupt:
            print("\nExiting.")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LLM-Based Spatial Reasoning over a 3D Scene Graph."
    )
    parser.add_argument("--scene_graph_3d", required=True, help="Path to 3D Scene Graph JSON")
    parser.add_argument(
        "--provider",
        type=str,
        choices=["huggingface", "gemini", "openai"],
        default="huggingface",
        help="LLM Provider to use (default: huggingface)",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY"),
        help="API Key (Not needed for HuggingFace)",
    )
    parser.add_argument("--query", type=str, help="Run a single query and exit")

    args = parser.parse_args()

    if args.query:
        agent = SpatialAgent(args.scene_graph_3d, provider=args.provider, api_key=args.api_key)
        print(f"\n[LLM Response]\n{agent.query(args.query)}")
    else:
        interactive_agent(args.scene_graph_3d, args.provider, args.api_key)
