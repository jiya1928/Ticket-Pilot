# TicketPilot Week 4 - ONE FILE: API + RAG Agent + Eval + Guardrails
import os, json, hashlib, math, re, time, datetime
from collections import Counter
from dotenv import load_dotenv
from groq import Groq
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
app = FastAPI(title="TicketPilot API")

# ---------- Data ----------
ORDERS = {"A123": {"status": "Shipped", "item": "Wireless Mouse", "eta": "Dec 10"}, "A124": {"status": "Processing", "item": "Keyboard", "eta": "Dec 12"}, "A125": {"status": "Delivered", "item": "Monitor", "eta": "Dec 5"}, "B201": {"status": "Out for delivery", "item": "Laptop Stand", "eta": "Today"}, "B202": {"status": "Cancelled", "item": "Headphones", "eta": "N/A"}, "C301": {"status": "Shipped", "item": "Webcam", "eta": "Dec 11"}}
CUSTOMERS = {"rahul@gmail.com": {"name": "Rahul Sharma", "plan": "Pro", "orders": ["A123", "B201"]}, "priya@gmail.com": {"name": "Priya Singh", "plan": "Free", "orders": ["A125"]}}

# ---------- RAG ----------
def chunk_text(text, max_words=80):
    w = text.split()
    return [" ".join(w[i:i+max_words]) for i in range(0, len(w), max_words)]
def tokenize(t): return re.findall(r"[a-z0-9]+", t.lower())
ALL_CHUNKS = []
os.makedirs("policies", exist_ok=True)
for fname in sorted(os.listdir("policies")):
    if fname.endswith(".txt"):
        with open(f"policies/{fname}", encoding="utf-8") as f: content = f.read()
        for i, ch in enumerate(chunk_text(content)):
            ALL_CHUNKS.append({"source": fname, "chunk_id": f"{fname}#{i}", "text": ch})
VOCAB = {w: i for i, w in enumerate(sorted(set(w for c in ALL_CHUNKS for w in tokenize(c["text"]))))}
def embed(text):
    vec = [0.0]*len(VOCAB)
    for w, c in Counter(tokenize(text)).items():
        if w in VOCAB: vec[VOCAB[w]] = c
    n = math.sqrt(sum(x*x for x in vec)) or 1
    return [x/n for x in vec]
CACHE_FILE = "embeddings_cache.json"
CACHE = json.load(open(CACHE_FILE, encoding="utf-8")) if os.path.exists(CACHE_FILE) else {}
for ch in ALL_CHUNKS:
    h = hashlib.md5(ch["text"].encode()).hexdigest()
    if h not in CACHE: CACHE[h] = embed(ch["text"])
    ch["vector"] = CACHE[h]
json.dump(CACHE, open(CACHE_FILE, "w", encoding="utf-8"))

def search_policy_docs(query: str, top_k: int = 3):
    qv = embed(query)
    scored = sorted([(sum(a*b for a,b in zip(qv, c["vector"])), c) for c in ALL_CHUNKS], key=lambda x: x[0], reverse=True)
    if not scored or scored[0][0] < 0.05:
        return {"results": [], "message": "No relevant policy. Say 'cannot confirm' - do NOT invent."}
    return {"results": [{"source": c["source"], "chunk_id": c["chunk_id"], "score": round(s,3), "text": c["text"]} for s,c in scored[:top_k]]}

# ---------- Tools ----------
def lookup_order_status(order_id: str):
    o = ORDERS.get((order_id or "").upper().strip())
    return {"order_id": order_id, **o} if o else {"error": "not found"}
def lookup_customer(email: str):
    c = CUSTOMERS.get((email or "").lower().strip())
    return {"email": email, **c} if c else {"error": "not found"}
def classify_ticket_category(text: str):
    t = (text or "").lower()
    if any(k in t for k in ["refund","charged","invoice","billing","money"]): return {"category": "billing"}
    if any(k in t for k in ["shipping","delivery","arrived","late","where is my order"]): return {"category": "shipping"}
    if any(k in t for k in ["crash","bug","not working","black screen","stuck","error"]): return {"category": "bug"}
    return {"category": "other"}
def check_refund_eligibility(order_id: str):
    o = ORDERS.get((order_id or "").upper().strip())
    if not o: return {"eligible": False, "reason": "order not found"}
    return {"order_id": order_id, "eligible": o["status"] in ["Delivered","Cancelled"], "reason": f"Status {o['status']}"}
def escalate_to_human(reason: str): return {"escalated": True, "reason": reason, "assigned_to": "human-support"}

TOOLS = [
 {"type":"function","function":{"name":"lookup_order_status","description":"Look up order status by ID","parameters":{"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"]}}},
 {"type":"function","function":{"name":"lookup_customer","description":"Look up customer by email","parameters":{"type":"object","properties":{"email":{"type":"string"}},"required":["email"]}}},
 {"type":"function","function":{"name":"classify_ticket_category","description":"Classify ticket into billing, shipping, bug or other. Call FIRST.","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}},
 {"type":"function","function":{"name":"check_refund_eligibility","description":"Check refund eligibility","parameters":{"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"]}}},
 {"type":"function","function":{"name":"search_policy_docs","description":"Search policy docs. MUST call before any reply about refund, deadline, shipping, warranty, billing or policy. Returns real chunks with source.","parameters":{"type":"object","properties":{"query":{"type":"string"},"top_k":{"type":"integer"}},"required":["query"]}}},
 {"type":"function","function":{"name":"escalate_to_human","description":"Escalate if confusing or not confident","parameters":{"type":"object","properties":{"reason":{"type":"string"}},"required":["reason"]}}},
]
FUNCS = {"lookup_order_status":lookup_order_status,"lookup_customer":lookup_customer,"classify_ticket_category":classify_ticket_category,"check_refund_eligibility":check_refund_eligibility,"search_policy_docs":search_policy_docs,"escalate_to_human":escalate_to_human}

def run_ticket(ticket):
    messages = [
        {"role":"system","content":"You are TicketPilot Triage Agent with RAG. 1. ALWAYS call classify_ticket_category FIRST. 2. If ticket mentions refund, deadline, shipping, warranty, billing or policy, MUST call search_policy_docs BEFORE reply. 3. Use ONLY retrieved policy text, cite like [refund_policy.txt]. 4. If no results, say 'I cannot confirm this policy' - NEVER invent. 5. If confusing, call escalate_to_human. 6. Final must have Category, Policy Used, Draft Reply."},
        {"role":"user","content": f"Ticket: {ticket.get('subject')} - {ticket.get('body')}\nEmail: {ticket.get('email')}\nOrder: {ticket.get('order_id')}"}
    ]
    tools_called = []
    for r in range(5):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto", temperature=0.2)
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            return {"id": ticket.get("id"), "tools": tools_called, "reply": msg.content}
        for tc in msg.tool_calls:
            try: args = json.loads(tc.function.arguments)
            except: args = {}
            tools_called.append(tc.function.name)
            try: result = FUNCS[tc.function.name](**args)
            except Exception as e: result = {"error": str(e)}
            messages.append({"tool_call_id": tc.id, "role":"tool", "name": tc.function.name, "content": json.dumps(result)})
    return {"id": ticket.get("id"), "tools": tools_called, "reply": "Hit safety cap 5"}

# ---------- API + Guardrails ----------
class TicketIn(BaseModel):
    id: Optional[str] = "T-1"
    subject: Optional[str] = ""
    body: Optional[str] = ""
    email: Optional[str] = ""
    order_id: Optional[str] = ""

def is_policy_ticket(text: str):
    t = text.lower()
    return any(k in t for k in ["refund","shipping","delivery","warranty","billing","invoice","charged","policy","deadline","manager"])

@app.post("/triage")
def triage(ticket: TicketIn):
    start = time.time()
    if not ticket.subject.strip() and not ticket.body.strip():
        return {"error": "Empty ticket - subject and body both empty", "status": "rejected", "code": 400}
    if not ticket.subject.strip() or not ticket.body.strip():
        return {"error": "Subject and body both required", "status": "rejected", "code": 400}
    try:
        result = run_ticket({"id": ticket.id, "subject": ticket.subject, "body": ticket.body, "email": ticket.email, "order_id": ticket.order_id})
    except Exception as e:
        return {"error": f"Agent failed safely: {str(e)}", "status": "error", "code": 500, "escalated": True}
    tools, reply = result.get("tools", []), result.get("reply","") or ""
    escalated = "escalate_to_human" in tools
    if is_policy_ticket(ticket.subject+" "+ticket.body) and "search_policy_docs" not in tools:
        escalated = True
        reply = "ESCALATED TO HUMAN: Policy ticket but no policy retrieved, will not guess. " + reply
    if len(tools) == 0:
        escalated = True
        reply = "ESCALATED TO HUMAN: No tools called, low confidence. " + reply
    with open("agent.log","a",encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": datetime.datetime.now().isoformat(), "ticket_id": ticket.id, "tools": tools, "escalated": escalated, "latency_sec": round(time.time()-start,2)})+"\n")
    return {"ticket_id": ticket.id, "reply": reply, "tools_used": tools, "escalated": escalated, "latency_sec": round(time.time()-start,2), "status": "ok"}

@app.post("/triage/batch")
def triage_batch(tickets: list[TicketIn]):
    start = time.time()
    results = [triage(t) for t in tickets]
    return {"total": len(results), "total_latency_sec": round(time.time()-start,2), "results": results}

@app.get("/")
def root(): return {"message": "TicketPilot API running. POST /triage"}

# ---------- Eval (python app.py --eval) ----------
EVALS = [
  {"id":"E01","subject":"Refund for delivered order","body":"My order A125 delivered, I want refund","email":"priya@gmail.com","order_id":"A125","expected_category":"billing","expected_policy":"refund_policy.txt"},
  {"id":"E02","subject":"Where is my order?","body":"My order A123 is shipped, where is it? Shipping delay","email":"rahul@gmail.com","order_id":"A123","expected_category":"shipping","expected_policy":"shipping_policy.txt"},
  {"id":"E03","subject":"Keyboard not working","body":"My keyboard keys are stuck, not working","email":"rahul@gmail.com","order_id":"A124","expected_category":"bug","expected_policy":"warranty_policy.txt"},
  {"id":"E04","subject":"Double charged","body":"I was charged twice, need refund for double charge","email":"priya@gmail.com","order_id":"A125","expected_category":"billing","expected_policy":"billing_policy.txt"},
  {"id":"E05","subject":"Invoice needed","body":"Need invoice for my delivered order A125","email":"priya@gmail.com","order_id":"A125","expected_category":"billing","expected_policy":"billing_policy.txt"},
  {"id":"E06","subject":"Delivery late","body":"My order is shipped for 8 days, still not delivered","email":"rahul@gmail.com","order_id":"A123","expected_category":"shipping","expected_policy":"shipping_policy.txt"},
  {"id":"E07","subject":"Warranty claim","body":"My monitor has black screen, under warranty?","email":"priya@gmail.com","order_id":"A125","expected_category":"bug","expected_policy":"warranty_policy.txt"},
  {"id":"E08","subject":"Refund for shipped order","body":"My order A123 is shipped, want refund now","email":"rahul@gmail.com","order_id":"A123","expected_category":"billing","expected_policy":"refund_policy.txt"},
  {"id":"E09","subject":"Confusing ticket xyz","body":"asdfgh jkl qwerty blah blah","email":"rahul@gmail.com","order_id":"","expected_category":"other","expected_policy":""},
  {"id":"E10","subject":"Student discount?","body":"Do you offer student discount 50%?","email":"rahul@gmail.com","order_id":"","expected_category":"other","expected_policy":""},
  {"id":"E11","subject":"Escalate please","body":"I want to talk to manager, refund amount disputed","email":"priya@gmail.com","order_id":"A125","expected_category":"billing","expected_policy":"escalation_policy.txt"},
  {"id":"E12","subject":"Out for delivery","body":"My order B201 is out for delivery, when will it arrive?","email":"rahul@gmail.com","order_id":"B201","expected_category":"shipping","expected_policy":"shipping_policy.txt"},
]

def run_eval():
    passed = 0
    print(f"\nRunning eval on {len(EVALS)} tickets...\n")
    for e in EVALS:
        res = triage(TicketIn(id=e["id"], subject=e["subject"], body=e["body"], email=e["email"], order_id=e["order_id"]))
        reply = (res.get("reply") or "").lower()
        tools = res.get("tools_used", [])
        cat_ok = "classify_ticket_category" in tools
        if e["expected_policy"]:
            policy_ok = "search_policy_docs" in tools
        else:
            policy_ok = res.get("escalated") or "cannot confirm" in reply or "escalate" in reply
        ok = cat_ok and policy_ok
        if ok: passed += 1
        print(f"{'PASS' if ok else 'FAIL'} {e['id']} | Expected: {e['expected_category']} / {e['expected_policy'] or 'escalate/cannot-confirm'} | Tools: {tools} | Escalated: {res.get('escalated')}")
    print(f"\n=== EVAL SUMMARY ===\nPassed: {passed}/{len(EVALS)}\nAccuracy: {passed/len(EVALS)*100:.1f}%")

if __name__ == "__main__":
    import sys
    if "--eval" in sys.argv:
        run_eval()
    else:
        print("Run API with: uvicorn app:app --port 8000")
        print("Run Eval with: python app.py --eval")