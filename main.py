import os, json, hashlib, math, re
from collections import Counter
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

with open("tickets.json", encoding="utf-8") as f:
    TICKETS = json.load(f)

ORDERS = {
    "A123": {"status": "Shipped", "item": "Wireless Mouse", "eta": "Dec 10"},
    "A124": {"status": "Processing", "item": "Keyboard", "eta": "Dec 12"},
    "A125": {"status": "Delivered", "item": "Monitor", "eta": "Dec 5"},
    "B201": {"status": "Out for delivery", "item": "Laptop Stand", "eta": "Today"},
    "B202": {"status": "Cancelled", "item": "Headphones", "eta": "N/A"},
    "C301": {"status": "Shipped", "item": "Webcam", "eta": "Dec 11"},
}
CUSTOMERS = {
    "rahul@gmail.com": {"name": "Rahul Sharma", "plan": "Pro", "orders": ["A123", "B201"]},
    "priya@gmail.com": {"name": "Priya Singh", "plan": "Free", "orders": ["A125"]},
}

# ---------- RAG: Chunk + Embed + Cache ----------
def chunk_text(text, max_words=80):
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunks.append(" ".join(words[i:i+max_words]))
    return chunks

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def build_vocab(chunks):
    vocab = sorted(set(w for c in chunks for w in tokenize(c["text"])))
    return {w: i for i, w in enumerate(vocab)}

def embed(text, vocab):
    # Simple TF vector - no external API needed, deterministic + cacheable
    vec = [0.0]*len(vocab)
    counts = Counter(tokenize(text))
    for w, c in counts.items():
        if w in vocab:
            vec[vocab[w]] = c
    norm = math.sqrt(sum(x*x for x in vec)) or 1
    return [x/norm for x in vec]

def cosine(a, b):
    return sum(x*y for x, y in zip(a, b))

# Load all policy chunks once
ALL_CHUNKS = []
for fname in sorted(os.listdir("policies")):
    if fname.endswith(".txt"):
        with open(f"policies/{fname}", encoding="utf-8") as f:
            content = f.read()
        for i, ch in enumerate(chunk_text(content)):
            ALL_CHUNKS.append({"source": fname, "chunk_id": f"{fname}#{i}", "text": ch})

VOCAB = build_vocab(ALL_CHUNKS)

# Cache: key = hash of chunk, value = vector
CACHE_FILE = "embeddings_cache.json"
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, encoding="utf-8") as f:
        CACHE = json.load(f)
    print(f"[RAG] Loaded cache: {len(CACHE)} vectors from {CACHE_FILE} - NOT re-embedding")
else:
    CACHE = {}
    print("[RAG] No cache found, embedding now...")

for ch in ALL_CHUNKS:
    h = hashlib.md5(ch["text"].encode()).hexdigest()
    ch["hash"] = h
    if h not in CACHE:
        CACHE[h] = embed(ch["text"], VOCAB)
        print(f"[RAG] Embedded new chunk: {ch['chunk_id']}")
    ch["vector"] = CACHE[h]

with open(CACHE_FILE, "w", encoding="utf-8") as f:
    json.dump(CACHE, f)
print(f"[RAG] Total chunks: {len(ALL_CHUNKS)}, Cache size: {len(CACHE)}")

def search_policy_docs(query: str, top_k: int = 3) -> dict:
    if not query:
        return {"results": []}
    qvec = embed(query, VOCAB)
    scored = []
    for ch in ALL_CHUNKS:
        score = cosine(qvec, ch["vector"])
        scored.append((score, ch))
    scored.sort(key=lambda x: x[0], reverse=True)
    # If best score is very low, no relevant policy
    if not scored or scored[0][0] < 0.05:
        return {"results": [], "message": "No relevant policy found. Say 'cannot confirm' - do NOT invent a rule."}
    results = [{"source": c["source"], "chunk_id": c["chunk_id"], "score": round(s, 3), "text": c["text"]} for s, c in scored[:top_k]]
    return {"results": results}

# ---------- Week 2 Tools ----------
def lookup_order_status(order_id: str) -> dict:
    if not order_id: return {"error": "no order_id"}
    o = ORDERS.get(order_id.upper().strip())
    return {"order_id": order_id.upper(), **o} if o else {"error": "not found", "order_id": order_id}

def lookup_customer(email: str) -> dict:
    if not email: return {"error": "no email"}
    c = CUSTOMERS.get(email.lower().strip())
    return {"email": email.lower(), **c} if c else {"error": "not found", "email": email}

def classify_ticket_category(text: str) -> dict:
    t = (text or "").lower()
    if any(k in t for k in ["refund", "charged", "invoice", "billing", "money", "charge"]): return {"category": "billing"}
    if any(k in t for k in ["shipping", "delivery", "arrived", "late", "where is my order", "shipped"]): return {"category": "shipping"}
    if any(k in t for k in ["crash", "bug", "not working", "black screen", "stuck", "error"]): return {"category": "bug"}
    return {"category": "other"}

def check_refund_eligibility(order_id: str) -> dict:
    if not order_id: return {"eligible": False, "reason": "no order_id"}
    o = ORDERS.get(order_id.upper().strip())
    if not o: return {"eligible": False, "reason": "order not found"}
    if o["status"] in ["Delivered", "Cancelled"]:
        return {"order_id": order_id.upper(), "eligible": True, "reason": f"Status {o['status']}"}
    return {"order_id": order_id.upper(), "eligible": False, "reason": f"Status {o['status']}, not eligible yet"}

def escalate_to_human(reason: str) -> dict:
    return {"escalated": True, "reason": reason, "assigned_to": "human-support"}

TOOLS = [
    {"type": "function", "function": {"name": "lookup_order_status", "description": "Look up shipping status of an order by ID.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "lookup_customer", "description": "Look up customer details by email.", "parameters": {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]}}},
    {"type": "function", "function": {"name": "classify_ticket_category", "description": "Classify ticket into billing, shipping, bug or other. Call FIRST.", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "check_refund_eligibility", "description": "Check if order is eligible for refund.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "search_policy_docs", "description": "Search company policy docs. MUST call this before drafting any reply about refund, deadline, shipping, warranty, billing or policy rule. Returns real policy chunks with source.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "escalate_to_human", "description": "Escalate to human if confusing or not confident.", "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
]
FUNCTIONS = {"lookup_order_status": lookup_order_status, "lookup_customer": lookup_customer, "classify_ticket_category": classify_ticket_category, "check_refund_eligibility": check_refund_eligibility, "search_policy_docs": search_policy_docs, "escalate_to_human": escalate_to_human}

# ---------- Agent ----------
def run_ticket(ticket):
    tid = ticket.get("id") or "?"
    subj = ticket.get("subject") or ticket.get("title") or "No subject"
    body = ticket.get("body") or ticket.get("description") or ""
    email = ticket.get("email") or ""
    order_id = ticket.get("order_id") or ""
    print(f"\n{'='*60}\nTicket {tid}: {subj} | {email} | Order: {order_id}")
    messages = [
        {"role": "system", "content": """You are TicketPilot Triage Agent with RAG.
Rules:
1. ALWAYS call classify_ticket_category FIRST.
2. If ticket mentions refund, deadline, shipping, warranty, billing or policy, you MUST call search_policy_docs BEFORE drafting reply.
3. Use ONLY the retrieved policy text for policy claims. Cite source like [refund_policy.txt].
4. If search returns no results, say 'I cannot confirm this policy' - NEVER invent a rule.
5. If confusing, call escalate_to_human.
6. Final answer must have: Category, Policy Used (source + chunk), Draft Reply."""},
        {"role": "user", "content": f"Ticket: {subj} - {body}\nEmail: {email}\nOrder: {order_id}"}
    ]
    tools_called = []
    for round_no in range(5):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto", temperature=0.2)
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            print(f"Final: {msg.content}")
            print(f"Tools: {tools_called}")
            return {"id": tid, "tools": tools_called, "reply": msg.content}
        for tc in msg.tool_calls:
            try: args = json.loads(tc.function.arguments)
            except: args = {}
            print(f"[Round {round_no+1}] Tool: {tc.function.name} {args}")
            tools_called.append(tc.function.name)
            try: result = FUNCTIONS[tc.function.name](**args)
            except Exception as e: result = {"error": str(e)}
            print(f"  -> Result: {str(result)[:300]}")
            messages.append({"tool_call_id": tc.id, "role": "tool", "name": tc.function.name, "content": json.dumps(result)})
    print("WARNING: Hit safety cap 5")
    return {"id": tid, "tools": tools_called, "reply": "Hit cap"}

if __name__ == "__main__":
    print("TicketPilot Week 3 - RAG + Tool Calling")
    # Extra test: policy jo exist nahi karti
    extra = {"id": "T99", "email": "rahul@gmail.com", "order_id": "", "subject": "Student discount?", "body": "Do you offer student discount of 50%? What is your student discount policy?"}
    all_tickets = TICKETS + [extra]
    results = []
    for t in all_tickets:
        results.append(run_ticket(t))
    print(f"\n\n=== SUMMARY ===")
    print(f"Total: {len(results)}")
    print(f"Retrieval used: {sum(1 for r in results if 'search_policy_docs' in r['tools'])} tickets")
    print(f"Escalated: {sum(1 for r in results if 'escalate_to_human' in r['tools'])}")
    print("\nRun again to test cache - second run should say 'Loaded cache' not 'Embedded new chunk'")