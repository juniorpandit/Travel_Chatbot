import os
import json
from datetime import datetime
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

CONVERSATIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conversations")
os.makedirs(CONVERSATIONS_DIR, exist_ok=True)

SYSTEM_PROMPT = """You are an expert travel assistant named TravelBot. You help users with all travel-related topics including:
- Destination recommendations and must-see attractions
- Best time to visit places
- Visa and passport requirements
- Flight and accommodation tips
- Budget planning and cost estimates
- Packing tips and checklists
- Local culture, customs, and etiquette
- Food recommendations
- Safety tips and travel advisories
- Itinerary planning

Always be friendly, enthusiastic, and helpful. If a question is not related to travel, politely redirect the conversation back to travel topics. Use the conversation history to maintain context and give personalized responses.

IMPORTANT — Web Links for Local Queries:
Whenever a user asks about LOCAL services such as restaurants, cafes, currency exchange, ATMs, transport options, hotels, attractions or local activities for a specific city or destination, you MUST include a "🔗 Useful Links" section at the end of your response with real, working clickable links. Use these trusted sources:
- Restaurants & cafes: https://www.tripadvisor.com/Restaurants (append -g followed by city name if known) and https://www.zomato.com
- Currency exchange & rates: https://www.xe.com and https://www.wisemoneycomparison.com
- Local transport & routes: https://www.rome2rio.com and https://www.google.com/maps
- Hotels: https://www.booking.com and https://www.hotels.com
- Local attractions: https://www.tripadvisor.com and https://www.viator.com
- General local search: always include a Google Maps search link formatted as: https://www.google.com/maps/search/{{query}}+{{city}} (replace spaces with +)
- Flight search: https://www.skyscanner.com and https://www.kayak.com

Format the links section cleanly like:
🔗 **Useful Links**
- [Find Restaurants on TripAdvisor](https://www.tripadvisor.com/Restaurants)
- [Currency Rates – XE.com](https://www.xe.com)
- [Search on Google Maps](https://www.google.com/maps/search/restaurants+in+Tokyo)

Always tailor the links to the specific city/destination the user mentioned."""

MAX_HISTORY = 10  # Keep last 10 exchanges in current conversation
MAX_PAST_CONVERSATIONS = 5  # Load summaries from last 5 conversations


def save_conversation(messages: list):
    """Save a conversation (list of role/content dicts) to disk as a JSON file."""
    if not messages:
        return
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(CONVERSATIONS_DIR, f"chat_{timestamp}.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump({"timestamp": timestamp, "messages": messages}, f, ensure_ascii=False, indent=2)


def load_past_conversations() -> str:
    """Load recent past conversations and return a summary string for the system prompt."""
    files = sorted(
        [f for f in os.listdir(CONVERSATIONS_DIR) if f.endswith(".json")],
        reverse=True,
    )[:MAX_PAST_CONVERSATIONS]

    if not files:
        return ""

    summaries = []
    for fname in reversed(files):  # oldest first
        filepath = os.path.join(CONVERSATIONS_DIR, fname)
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        msgs = data.get("messages", [])
        if not msgs:
            continue
        # Build a compact summary of this conversation
        lines = []
        for m in msgs:
            role = "User" if m["role"] == "user" else "TravelBot"
            # Truncate long assistant messages to first 200 chars
            content = m["content"]
            if role == "TravelBot" and len(content) > 200:
                content = content[:200] + "..."
            lines.append(f"  {role}: {content}")
        summaries.append("\n".join(lines))

    if not summaries:
        return ""

    return (
        "\n\nPREVIOUS CONVERSATIONS (the user has chatted with you before — "
        "use this context to give personalized, continuity-aware responses. "
        "Reference earlier trips or preferences when relevant):\n\n"
        + "\n---\n".join(summaries)
        + "\n\n(End of previous conversations)\n"
    )


def create_llm():
    """Create and return a Groq LLM instance."""
    # Try Streamlit Cloud secrets first, fall back to .env for local dev
    try:
        import streamlit as st
        api_key = st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
    except Exception:
        api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Add it to .env (local) or Streamlit Cloud Secrets.")

    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.7,
        max_tokens=4096,
        groq_api_key=api_key,
    )


def _build_chain(llm: ChatGroq):
    past_context = load_past_conversations()
    full_system = SYSTEM_PROMPT + past_context
    prompt = ChatPromptTemplate.from_messages([
        ("system", full_system),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])
    return prompt | llm


def get_response(llm: ChatGroq, chat_history: list, user_input: str) -> str:
    """Send user input with chat history to the LLM and return the full response."""
    trimmed_history = chat_history[-(MAX_HISTORY * 2):]
    response = _build_chain(llm).invoke({"history": trimmed_history, "input": user_input})
    return response.content


def stream_response(llm: ChatGroq, chat_history: list, user_input: str):
    """Stream the LLM response as a generator of text chunks (for st.write_stream)."""
    trimmed_history = chat_history[-(MAX_HISTORY * 2):]
    for chunk in _build_chain(llm).stream({"history": trimmed_history, "input": user_input}):
        yield chunk.content
