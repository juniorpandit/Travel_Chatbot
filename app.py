import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from chatbot import create_llm, stream_response, save_conversation

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TravelBot",
    page_icon="✈️",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #f0f4ff; }

    /* ── Wider main chat area ── */
    .stMainBlockContainer {
        max-width: 1200px !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        padding-top: 0.5rem !important;
    }
    /* Make the app fill full viewport height so chat gets all available space */
    .stMain, .stApp > div { height: 100vh; }
    section[data-testid="stMain"] > div:first-child { padding-top: 0 !important; }

    /* ── Sidebar: wider + compact ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(175deg, #0d1b4b 0%, #1a3a8f 60%, #0d47a1 100%);
        width: 310px !important;
        min-width: 310px !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1rem !important;
        padding-bottom: 0.5rem !important;
    }
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label { color: rgba(255,255,255,0.9) !important; }

    [data-testid="stSidebar"] button {
        background: rgba(255,255,255,0.12) !important;
        color: white !important;
        border: 1px solid rgba(255,255,255,0.25) !important;
        border-radius: 6px !important;
        font-size: 0.78rem !important;
        min-height: 30px !important;
        padding: 0.25rem 0.5rem !important;
        white-space: normal !important;
        text-align: left !important;
    }
    [data-testid="stSidebar"] button:hover {
        background: rgba(255,255,255,0.25) !important;
        border-color: rgba(255,255,255,0.6) !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.2) !important;
        margin: 0.4rem 0 !important;
    }
    /* Reduce vertical gaps inside sidebar */
    [data-testid="stSidebar"] .stElementContainer { margin-bottom: 0px !important; }
    [data-testid="stSidebar"] .stVerticalBlock > div { gap: 0.15rem !important; }

    .hero-banner {
        background: linear-gradient(135deg, #1565c0 0%, #6a1b9a 100%);
        color: white;
        padding: 2.5rem 2rem;
        border-radius: 18px;
        text-align: center;
        margin-bottom: 1.8rem;
        box-shadow: 0 8px 32px rgba(21,101,192,0.3);
    }
    .hero-banner h1 { font-size: 2.6rem; margin: 0 0 0.4rem; }
    .hero-banner p  { font-size: 1.1rem; opacity: 0.88; margin: 0; }

    .section-label {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: rgba(255,255,255,0.55);
        margin: 0.3rem 0 0.15rem;
    }

    .main-section-label {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #6b7280;
        margin: 0.8rem 0 0.4rem;
    }

    div[data-testid="stMain"] div[data-testid="stButton"] > button {
        background: white !important;
        border: 2px solid #d4dbff !important;
        border-radius: 14px !important;
        padding: 0.85rem 1rem !important;
        color: #1e3a6e !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        text-align: left !important;
        height: auto !important;
        min-height: 65px !important;
        white-space: normal !important;
        word-wrap: break-word !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07) !important;
    }
    div[data-testid="stMain"] div[data-testid="stButton"] > button:hover {
        border-color: #6366f1 !important;
        box-shadow: 0 6px 18px rgba(99,102,241,0.22) !important;
        color: #4338ca !important;
    }

    [data-testid="stChatMessageContent"] p,
    [data-testid="stChatMessageContent"] li,
    [data-testid="stChatMessageContent"] td {
        font-size: 1.08rem !important;
        line-height: 1.8 !important;
    }

    [data-testid="stChatInput"] textarea {
        border-radius: 8px !important;
        border: 2px solid #c7d2fe !important;
        font-size: 1rem !important;
        background: white !important;
    }
    [data-testid="stChatInput"] textarea:focus {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 3px rgba(99,102,241,0.15) !important;
    }

    #MainMenu { visibility: hidden; }
    footer     { visibility: hidden; }
    /* Keep header visible so sidebar collapse/expand button works */
    header { background: transparent !important; }
    /* Style the sidebar collapse button for visibility */
    [data-testid="stSidebarCollapsedControl"] {
        background: #1a3a8f !important;
        border-radius: 0 8px 8px 0 !important;
        color: white !important;
        top: 0.5rem !important;
    }
    [data-testid="stSidebarCollapsedControl"] svg { fill: white !important; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "messages"      not in st.session_state: st.session_state.messages      = []
if "lc_history"    not in st.session_state: st.session_state.lc_history    = []
if "pending_input" not in st.session_state: st.session_state.pending_input = None

if "llm" not in st.session_state:
    try:
        st.session_state.llm = create_llm()
    except ValueError as e:
        st.error(f"Configuration error: {e}")
        st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ✈️ TravelBot")
    st.caption("*Your AI travel companion*")
    st.divider()

    st.markdown('<p class="section-label">🌍 Popular Destinations</p>', unsafe_allow_html=True)
    DESTINATIONS = [
        ("🗾 Japan",       "I want to plan a trip to Japan. Give me the best places to visit, ideal travel duration, best time to go, must-try food, and key travel tips."),
        ("🏝️ Bali",        "Plan a complete trip to Bali — top spots, estimated budget, best time, and travel tips."),
        ("🗼 Paris",       "I'm planning a trip to Paris. What should I see, do and eat? Include budget tips and best time to visit."),
        ("🏙️ New York",    "Give me a travel guide for New York City — top attractions, best neighbourhoods, food scene, and insider tips."),
        ("🏜️ Dubai",       "Tell me everything about visiting Dubai — top attractions, typical costs, visa requirements, and local tips."),
        ("🌺 Maldives",    "I want to visit the Maldives. What's the best time to go, how much does it cost, and what are the top experiences?"),
        ("🏯 Thailand",    "Plan a trip to Thailand. Should I go to Bangkok, Phuket or Chiang Mai? Include itinerary ideas and budget tips."),
        ("🌄 Switzerland", "Tell me about visiting Switzerland — best cities, mountain experiences, costs, and the best time of year to go."),
    ]
    col1, col2 = st.columns(2)
    for i, (label, prompt) in enumerate(DESTINATIONS):
        target_col = col1 if i % 2 == 0 else col2
        if target_col.button(label, key=f"dest_{i}", use_container_width=True):
            st.session_state.pending_input = prompt

    st.divider()

    # ── Trip Package Planner ──────────────────────────────────────────────────
    st.markdown('<p class="section-label">📦 Trip Package Planner</p>', unsafe_allow_html=True)
    with st.form("package_form", clear_on_submit=False):
        pkg_dest = st.text_input("Destination", placeholder="e.g. Italy, Japan, Bali")
        pf_col1, pf_col2 = st.columns(2)
        pkg_days = pf_col1.number_input("Days", min_value=1, max_value=90, value=7, step=1)
        pkg_people = pf_col2.number_input("People", min_value=1, max_value=20, value=2, step=1)
        pkg_budget = st.number_input(
            "Total Budget (USD, incl. flights)",
            min_value=100, max_value=500000, value=3000, step=100,
        )
        pkg_submit = st.form_submit_button("✨ Generate Package", use_container_width=True)

    if pkg_submit and pkg_dest.strip():
        st.session_state.pending_input = (
            f"Plan a complete {pkg_days}-day trip package to {pkg_dest.strip()} "
            f"for {pkg_people} {'person' if pkg_people == 1 else 'people'} "
            f"with a TOTAL budget of ${pkg_budget:,} USD (including flights). "
            f"Provide:\n"
            f"1. **Budget Breakdown** — split the ${pkg_budget:,} across flights, accommodation, food, local transport, activities, and miscellaneous. Show per-person and total costs.\n"
            f"2. **Day-by-Day Itinerary** — a detailed plan for all {pkg_days} days with specific places, timings, and activities.\n"
            f"3. **Accommodation Recommendations** — suggest hotel/hostel types that fit the budget, with price ranges.\n"
            f"4. **Food Plan** — local restaurants, street food, and dining tips that fit the budget.\n"
            f"5. **Transport Plan** — how to get around locally (metro, bus, taxi, rental) with estimated costs.\n"
            f"6. **Money-Saving Tips** — specific tips to stay within the ${pkg_budget:,} budget.\n"
            f"7. **Useful Links** — include booking, maps, and restaurant links for {pkg_dest.strip()}.\n"
            f"Make sure the ENTIRE package fits within the ${pkg_budget:,} total budget."
        )

    st.divider()

    st.markdown('<p class="section-label">⚡ Quick Topics</p>', unsafe_allow_html=True)
    TOPICS = [
        ("📋 Build an Itinerary",    "Help me create a detailed day-by-day travel itinerary. Ask me where I'm going and for how long."),
        ("🛂 Visa Requirements",     "Explain how visa requirements work for international travel and how I can find out what I need."),
        ("💰 Budget Planner",        "Help me plan a realistic travel budget — flights, accommodation, food, and activities."),
        ("🧳 Packing Checklist",     "Give me a comprehensive packing checklist for an international trip covering all essentials."),
        ("📅 Best Time to Visit",    "Help me choose the best time to visit a destination based on weather, crowds and cost."),
        ("⚠️ Travel Safety Tips",   "What are the most important travel safety tips every traveller should know?"),
        ("🍜 Food & Culture",        "Give me tips on local food and culture etiquette I should know before travelling internationally."),
        ("✈️ Flight Booking Tips",  "What are the best strategies for finding cheap flights and booking at the right time?"),
    ]
    for label, prompt in TOPICS:
        if st.button(label, key=f"topic_{label}", use_container_width=True):
            st.session_state.pending_input = prompt

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔄 New Conversation", use_container_width=True, key="reset"):
        save_conversation(st.session_state.messages)
        st.session_state.messages      = []
        st.session_state.lc_history    = []
        st.session_state.pending_input = None
        st.rerun()

    st.caption("Powered by **Groq** · **LangChain** · **Streamlit**")

# ── Hero banner + suggestion cards (welcome state only) ───────────────────────
show_welcome = not st.session_state.messages and not st.session_state.pending_input

if show_welcome:
    st.markdown("""
    <div class="hero-banner">
        <h1>✈️ TravelBot</h1>
        <p>Your personal AI travel expert — ask about destinations, itineraries, visas, budgets, packing & more</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p class="main-section-label">💡 Try one of these to get started</p>', unsafe_allow_html=True)

    SUGGESTIONS = [
        ("🗺️ Plan a 7-day Japan trip",         "Plan a 7-day trip to Japan with a day-by-day itinerary, must-see attractions, food recommendations, and estimated budget."),
        ("🛂 Schengen visa process",             "Walk me through the Schengen visa application — documents needed, timeline, and tips for approval."),
        ("💸 Budget travel in Southeast Asia",  "How do I travel Southeast Asia on a tight budget? Give me cost breakdowns and the best destinations for budget travellers."),
        ("🌤️ Best destinations in December",   "What are the best travel destinations to visit in December? Good weather, interesting culture, and reasonable costs."),
        ("🧳 Ultimate packing checklist",       "Give me a complete packing checklist for a 2-week international trip — carry-on, clothing, electronics, documents."),
        ("🍜 Top foodie destinations",          "What are the world's best destinations for food lovers? Tell me about iconic dishes and must-try food experiences."),
    ]

    r1 = st.columns(3)
    r2 = st.columns(3)
    for col, (label, prompt) in zip(r1 + r2, SUGGESTIONS):
        if col.button(label, key=f"sug_{label}", use_container_width=True):
            st.session_state.pending_input = prompt

# ── Render chat history ───────────────────────────────────────────────────────
for msg in st.session_state.messages:
    avatar = "✈️" if msg["role"] == "assistant" else "🧑"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# ── Core send / receive ───────────────────────────────────────────────────────
def process_input(user_text: str):
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_text)
    with st.chat_message("assistant", avatar="✈️"):
        try:
            response = st.write_stream(
                stream_response(st.session_state.llm, st.session_state.lc_history, user_text)
            )
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.session_state.lc_history.append(HumanMessage(content=user_text))
            st.session_state.lc_history.append(AIMessage(content=response))
        except Exception as e:
            st.error(f"Something went wrong: {e}")

if st.session_state.pending_input:
    user_text = st.session_state.pending_input
    st.session_state.pending_input = None
    process_input(user_text)

if user_input := st.chat_input("Ask me anything about travel..."):
    process_input(user_input)

