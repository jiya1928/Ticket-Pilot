import os, json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# --- Data ---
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

# --- Tools ---
def lookup_order_status(order_id: str) -> dict:
    if not order_id:
        return {"error": "no order_id given"}
    o = ORDERS.get(order_id.upper().strip())
    if not o:
        return {"error": "not found", "order_id": order_id}
    return {"order_id": order_id.upper(), **o}

def lookup_customer(email: str) -> dict:
    if not email:
        return {"error": "no email given"}
    c = CUSTOMERS.get(email.lower().strip())
    if not c:
        return {"error": "not found", "email": email}
    return {"email": email.lower(), **c}

def classify_ticket_category(text: str) -> dict:
    t = (text or "").lower()
    if any(k in t for k in ["refund", "charged", "invoice", "billing", "money", "charge"]):
        return {"category": "billing"}
    if any(k in t for k in ["shipping", "delivery", "arrived", "late", "where is my order", "shipped"]):
        return {"category": "shipping"}
    if any(k in t for k in ["crash", "bug", "not working", "black screen", "stuck", "error"]):
        return {"category": "bug"}
    return {"category": "other"}

def check_refund_eligibility(order_id: str) -> dict:
    if not order_id:
        return {"order_id": "", "eligible": False, "reason": "no order_id"}
    o = ORDERS.get(order_id.upper().strip())
    if not o:
        return {"order_id": order_id, "eligible": False, "reason": "order not found"}
    if o["status"] in ["Delivered", "Cancelled"]:
        return {"order_id": order_id.upper(), "eligible": True, "reason": f"Status is {o['status']}, refund allowed"}
    return {"order_id": order_id.upper(), "eligible": False, "reason": f"Status is {o['status']}, not yet delivered/cancelled"}

def escalate_to_human(reason: str) -> dict:
    return {"escalated": True, "reason": reason, "assigned_to": "human-support"}

TOOLS = [
    {"type": "function", "function": {"name": "lookup_order_status", "description": "Look up shipping status of an order by ID. Always check order before replying about shipping/refund.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "lookup_customer", "description": "Look up customer details by email. Always check customer plan before replying.", "parameters": {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]}}},
    {"type": "function", "function": {"name": "classify_ticket_category", "description": "Classify ticket text into billing, shipping, bug or other using keyword rules. Call this FIRST for every ticket.", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "check_refund_eligibility", "description": "Check if an order is eligible for refund. Always check this before replying about a refund.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "escalate_to_human", "description": "Escalate to human if ticket is confusing, customer not found, or you are not confident. Use for unclear tickets.", "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
]

FUNCTIONS = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
}

# --- Agent ---
def run_ticket(ticket):
    # Robust field handling - koi bhi naam ho, crash nahi hoga
    tid = ticket.get("id") or ticket.get("ticket_id") or "?"
    subj = ticket.get("subject") or ticket.get("title") or ticket.get("issue") or "No subject"
    body = ticket.get("body") or ticket.get("description") or ticket.get("text") or ticket.get("message") or ""
    email = ticket.get("email") or ticket.get("customer_email") or ticket.get("customer") or ""
    order_id = ticket.get("order_id") or ticket.get("orderId") or ticket.get("order") or ""

    print(f"\n{'='*60}\nTicket {tid}: {subj} | {email} | Order: {order_id}")
    messages = [
        {"role": "system", "content": """You are TicketPilot Triage Agent.
Job: Read ticket, gather context via tools, then draft short reply + category.
Rules:
1. ALWAYS call classify_ticket_category FIRST.
2. ALWAYS check order and refund status before replying about a refund.
3. ALWAYS check customer before replying.
4. If ticket is confusing / no order / customer not found / not confident, call escalate_to_human.
5. Final answer must have: Category, Summary, Draft Reply.
Never guess data, always use tools."""},
        {"role": "user", "content": f"Ticket: {subj} - {body}\nEmail: {email}\nOrder: {order_id}"}
    ]

    tools_called = []
    for round_no in range(5):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto", temperature=0.2)
        msg = resp.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            print(f"Category + Reply: {msg.content}")
            print(f"Tools called: {tools_called}")
            return {"id": tid, "tools": tools_called, "reply": msg.content}

        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except:
                args = {}
            print(f"[Round {round_no+1}] Tool: {tc.function.name} {args}")
            tools_called.append(tc.function.name)
            try:
                result = FUNCTIONS[tc.function.name](**args)
            except Exception as e:
                result = {"error": str(e)}
            print(f"  -> Result: {result}")
            messages.append({"tool_call_id": tc.id, "role": "tool", "name": tc.function.name, "content": json.dumps(result)})

    print("WARNING: Hit safety cap of 5 rounds, stopping.")
    return {"id": tid, "tools": tools_called, "reply": "Hit safety cap"}

if __name__ == "__main__":
    print("TicketPilot Week 2 - Multi-Tool Triage Agent")
    results = []
    for t in TICKETS:
        results.append(run_ticket(t))

    print(f"\n\n=== SUMMARY ===")
    print(f"Total tickets: {len(results)}")
    print(f"Escalated: {sum(1 for r in results if 'escalate_to_human' in r['tools'])}")
    print(f"Multi-tool tickets (2+ tools): {sum(1 for r in results if len(set(r['tools'])) >= 2)}")