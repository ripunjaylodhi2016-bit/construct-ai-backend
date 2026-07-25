"""
Flask backend for a Construct 3 game AI NPC.
Proxies player messages to OpenRouter's free model pool.

Deploy on Render:
- Build command: pip install -r requirements.txt
- Start command: python app.py
- Environment variable required: OPENROUTER_API_KEY
- Optional: OPENROUTER_MODEL (defaults to a free model below)
"""

import os
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)

# --- CORS setup -------------------------------------------------------
# Allows your browser-hosted Construct 3 game (served from any domain,
# e.g. itch.io, GitHub Pages, your own site) to call this API without
# being blocked by the browser's same-origin policy.
# If you want to lock this down later, replace "*" with your game's
# actual domain, e.g. {"origins": "https://yourgame.itch.io"}.
CORS(app, resources={r"/game-ai": {"origins": "*"}})

# --- Config -------------------------------------------------------
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Free models on OpenRouter use a ":free" suffix and the specific IDs
# change over time. Set OPENROUTER_MODEL in Render's env vars to
# override this without redeploying code.
DEFAULT_MODEL = "meta-llama/llama-3.1-8b-instruct:free"


@app.route("/", methods=["GET"])
def health_check():
    """Simple route so Render's health checks (and you) can confirm the
    service is alive."""
    return jsonify({"status": "ok", "message": "Game AI backend is running"}), 200


@app.route("/game-ai", methods=["POST"])
def game_ai():
    """
    Accepts a player's message from Construct 3 and returns an AI
    NPC reply generated via OpenRouter.

    Expected JSON body from Construct 3 (AJAX / fetch POST):
        {
            "message": "Hello, who are you?",
            "system_prompt": "You are a grumpy tavern keeper."  (optional)
        }

    Returns JSON:
        { "reply": "..." }               on success
        { "error": "..." }                on failure
    """

    # --- 1. Validate the incoming request -----------------------------
    data = request.get_json(silent=True)
    if not data or "message" not in data or not str(data["message"]).strip():
        return jsonify({"error": "Request must include a non-empty 'message' field."}), 400

    player_message = str(data["message"]).strip()
    # Optional custom persona/system prompt from the game; falls back
    # to a generic NPC personality if not provided.
    system_prompt = data.get("system_prompt", "You are a helpful NPC in a video game. Keep replies short, in-character, and no more than 3 sentences.")

    # --- 2. Securely grab the API key from Render's environment -------
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        # This means the env var wasn't set on Render — a server
        # config issue, not the player's fault.
        return jsonify({"error": "Server is missing OPENROUTER_API_KEY configuration."}), 500

    model = os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL)

    # --- 3. Call OpenRouter ---------------------------------------------
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        # OpenRouter asks for these two optional headers for attribution;
        # they don't need to be real/live to work, but it's good practice.
        "HTTP-Referer": "https://construct3-game.example.com",
        "X-Title": "Construct 3 Game AI NPC",
    }

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": player_message},
        ],
        "max_tokens": 200,
        "temperature": 0.8,
    }

    try:
        response = requests.post(
            OPENROUTER_URL,
            headers=headers,
            json=payload,
            timeout=20,  # avoid hanging the game if OpenRouter is slow
        )
    except requests.exceptions.Timeout:
        return jsonify({"error": "AI service timed out. Try again."}), 504
    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"Could not reach AI service: {str(e)}"}), 502

    # --- 4. Handle non-200 responses from OpenRouter --------------------
    if response.status_code != 200:
        # Free models are sometimes rate-limited or temporarily
        # unavailable — surface a clean message instead of crashing.
        try:
            details = response.json().get("error", {}).get("message", response.text)
        except ValueError:
            details = response.text
        return jsonify({"error": f"AI service error ({response.status_code}): {details}"}), 502

    # --- 5. Parse and return the AI's reply ------------------------------
    try:
        result = response.json()
        ai_reply = result["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, ValueError) as e:
        return jsonify({"error": f"Unexpected AI response format: {str(e)}"}), 502

    return jsonify({"reply": ai_reply}), 200


if __name__ == "__main__":
    # Render provides the PORT env var automatically; 10000 is used
    # as a sane local fallback so this also runs fine on your machine.
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
