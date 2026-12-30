"""Look of the Investment Assistant tab. Nothing here affects the other tabs."""

CHAT_CSS = """
<style>
/* Conversation: one readable column, scrolling between the tabs and the input. */
.st-key-assistant_history,
div:has(> .st-key-assistant_history) {
    height:max(14rem, calc(100vh - 20.5rem)) !important;
    flex:0 0 auto !important;
}
div:has(> .st-key-assistant_history) { margin-bottom:-4rem !important; }
/* The tab names wrap onto more lines when there is less room, so leave more space. */
@media (max-width:1250px) {
    .st-key-assistant_history,
    div:has(> .st-key-assistant_history) { height:max(12rem, calc(100vh - 22.5rem)) !important; }
}
@media (min-width:768px) {
    [data-testid="stApp"]:has([data-testid="stSidebar"][aria-expanded="true"]) :is(
        .st-key-assistant_history, div:has(> .st-key-assistant_history)
    ) { height:max(12rem, calc(100vh - 22.5rem)) !important; }
}
@media (max-width:640px) {
    .st-key-assistant_history,
    div:has(> .st-key-assistant_history) { height:max(12rem, calc(100vh - 26rem)) !important; }
}
.st-key-assistant_history {
    gap:1.75rem !important;
    padding:1rem 0.25rem 2rem !important;
    scrollbar-width:thin;
    scrollbar-color:#2A2E37 transparent;
}
.st-key-assistant_history > * {
    width:100% !important;
    max-width:48rem !important;
    margin-left:auto !important;
    margin-right:auto !important;
    flex-shrink:0 !important;
}

/* Your message: a compact bubble on the right. */
.chat-user { display:flex; justify-content:flex-end; }
.chat-user > div {
    max-width:80%; padding:0.7rem 1.1rem; border-radius:1.25rem;
    background:#1B1E25; color:#E8ECEF; font-size:1.07rem; line-height:1.55;
    white-space:pre-wrap; overflow-wrap:anywhere;
}

/* Reply: plain text, no box. */
[class*="st-key-chat-bot-"] { gap:0.9rem !important; }
[class*="st-key-chat-bot-"] [data-testid="stMarkdownContainer"] :is(p, li) {
    font-size:1.07rem !important; line-height:1.7 !important; color:#DDE2E7;
}
[class*="st-key-chat-bot-"] [data-testid="stMarkdownContainer"] p { margin:0 0 0.85rem !important; }
[class*="st-key-chat-bot-"] [data-testid="stMarkdownContainer"] p:last-child { margin-bottom:0 !important; }
[class*="st-key-chat-bot-"] [data-testid="stMarkdownContainer"] :is(ul, ol) { margin:0 0 0.85rem !important; padding-left:1.3rem; }
[class*="st-key-chat-bot-"] [data-testid="stMarkdownContainer"] li { margin:0.25rem 0 !important; }

/* What it's doing while you wait. */
.chat-status { display:flex; align-items:center; gap:0.65rem; color:#8A929C; font-size:1rem; }
.chat-status i {
    width:0.6rem; height:0.6rem; border-radius:50%; background:#3B82F6;
    animation:chat-pulse 1.3s ease-in-out infinite;
}
@keyframes chat-pulse { 50% { opacity:0.25; transform:scale(0.7); } }
@media (prefers-reduced-motion:reduce) { .chat-status i { animation:none; } }

/* Fold-out panels for picks and articles. */
[class*="st-key-chat-bot-"] [data-testid="stExpander"] {
    border:none !important; background:transparent !important; margin-top:0.35rem;
}
[class*="st-key-chat-bot-"] [data-testid="stExpander"] details {
    border:1px solid #23272F !important; border-radius:0.9rem !important;
    background:#0C0E12 !important; overflow:hidden;
}
[class*="st-key-chat-bot-"] [data-testid="stExpander"] summary { padding:0.7rem 1rem !important; }
[class*="st-key-chat-bot-"] [data-testid="stExpander"] summary:hover { background:#13161B !important; }
[class*="st-key-chat-bot-"] [data-testid="stExpander"] summary p {
    font-size:0.95rem !important; font-weight:600 !important; line-height:1.4 !important; margin:0 !important;
}
.pick {
    display:grid; grid-template-columns:minmax(0,1fr) 5.5rem 5rem 7.5rem; align-items:center;
    column-gap:1rem; padding:0.6rem 0.15rem; border-top:1px solid #1A1D23;
}
.pick:first-child { border-top:none; }
.pick b { color:#E8ECEF; font-size:0.95rem; font-weight:600; margin-right:0.5rem; }
.pick .who { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:#8A929C; font-size:0.88rem; }
.pick .num { text-align:right; font-size:0.95rem; font-weight:600; font-variant-numeric:tabular-nums; }
.pick small { display:block; color:#7C8590; font-size:0.78rem; font-weight:400; }
.pick .risk { font-size:0.82rem; color:#B8C0C8; white-space:nowrap; }
.pick .risk::before {
    content:""; display:inline-block; width:0.5rem; height:0.5rem; border-radius:50%;
    margin-right:0.45rem; background:var(--dot);
}
.pick svg { display:block; width:100%; height:1.6rem; }
@media (max-width:640px) {
    .pick { grid-template-columns:minmax(0,1fr) 5rem; }
    .pick .spark, .pick .risk { display:none; }
}
.article { padding:0.65rem 0.15rem; border-top:1px solid #1A1D23; font-size:0.95rem; line-height:1.45; }
.article:first-child { border-top:none; }
.article a { color:#E8ECEF !important; text-decoration:none !important; font-weight:500; }
.article a:hover { text-decoration:underline !important; }
.article small { display:block; margin-top:0.15rem; color:#7C8590; font-size:0.82rem; }
.news-note { color:#8A929C; font-size:0.85rem; padding:0 0.15rem 0.3rem; }

/* Empty chat. */
/* Hide the empty slot the suggestions leave behind. */
.st-key-assistant_history > [data-testid="stElementContainer"]:has(> [data-testid="stEmpty"]) { display:none; }
.chat-hello { text-align:center; padding-top:min(9vh, 5rem); }
.chat-hello strong { display:block; font-size:1.9rem; font-weight:600; letter-spacing:-0.02em; color:#E8ECEF; margin:0; padding:0; }
.chat-hello p { color:#8A929C; font-size:1.05rem; margin:0.5rem 0 0; }
html body .st-key-chat_ideas .stButton button {
    min-height:3.6rem !important; justify-content:flex-start !important; text-align:left !important;
    background:#0C0E12 !important; border:1px solid #23272F !important; border-radius:0.9rem !important;
    color:#C6CDD4 !important; padding:0.7rem 1rem !important;
}
html body .st-key-chat_ideas .stButton button:hover { background:#14171C !important; border-color:#343A45 !important; }
html body .st-key-chat_ideas .stButton button p { font-size:0.95rem !important; font-weight:400 !important; line-height:1.4 !important; }

/* Input: the strip is pinned across the whole bottom, the box lines up with the chat. */
html body [data-testid="stChatInput"] {
    position:fixed !important; bottom:0 !important; left:0 !important; right:0 !important;
    width:100% !important; z-index:60 !important;
    padding:0.25rem 1.5rem 0.7rem !important;
    background:#000000 !important; border:none !important;
}
/* With the sidebar open on a wide screen, start beside it so it can't cover the text. */
@media (min-width:768px) {
    html body [data-testid="stApp"]:has([data-testid="stSidebar"][aria-expanded="true"]) [data-testid="stChatInput"] {
        left:300px !important; width:auto !important;
    }
}
html body [data-testid="stChatInput"]::before {
    content:""; position:absolute; left:0; right:0; bottom:100%; height:1.75rem; pointer-events:none;
    background:linear-gradient(transparent, #000000);
}
html body [data-testid="stChatInput"]::after {
    content:"TradeMatrix AI can make mistakes. Historical data does not guarantee future returns.";
    display:block; text-align:center; color:#6B737D; font-size:0.78rem; margin-top:0.55rem;
}
html body [data-testid="stChatInput"] > div,
html body [data-testid="stChatInput"] > div:focus-within {
    width:100% !important; max-width:48rem !important; margin:0 auto !important; padding:0.45rem 0.6rem 0.45rem 0.5rem !important;
    background:#15181D !important; border:1px solid #2A2E37 !important; border-radius:1.5rem !important;
}
html body [data-testid="stChatInput"] > div:focus-within { border-color:#434A56 !important; }
html body [data-testid="stChatInput"] div[data-baseweb],
html body [data-testid="stChatInput"] textarea {
    background:transparent !important; border:none !important;
}
html body [data-testid="stChatInput"] textarea {
    padding:0.5rem 0.75rem !important; font-size:1.07rem !important; line-height:1.5 !important;
}
/* No focus ring anywhere in the box. */
html body [data-testid="stChatInput"], html body [data-testid="stChatInput"] *,
html body [data-testid="stChatInput"] *:focus, html body [data-testid="stChatInput"] *:focus-visible,
html body [data-testid="stChatInput"] *:focus-within {
    outline:none !important; box-shadow:none !important;
}
html body [data-testid="stChatInputSubmitButton"] {
    width:2.3rem !important; height:2.3rem !important; border-radius:50% !important;
    background:#3B82F6 !important; color:#FFFFFF !important;
}
html body [data-testid="stChatInputSubmitButton"]:disabled { background:#262A32 !important; color:#6B737D !important; }
html body [data-testid="stChatInputSubmitButton"]:focus-visible { background:#60A5FA !important; }
</style>
"""
