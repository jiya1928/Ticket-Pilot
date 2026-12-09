import os, json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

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

def lookup_order_status(order_id: str) -> dict:
    order = ORDERS.get(order_id.upper().strip())
    if not order:
        return {"error": "not found", "order_id": order_id}
    return {"order_id": order_id.upper(), **order}

def lookup_customer(email: str) -> dict:
    customer = CUSTOMERS.get(email.lower().strip())
    if not customer:
        return {"error": "not found", "email": email}
    return {"email": email.lower(), **customer}

TOOLS = [
    {"type": "function", "function": {"name": "lookup_order_status", "description": "Look up the current shipping status of an order by its ID.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "lookup_customer", "description": "Look up customer details by email.", "parameters": {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]}}},
]
FUNCTIONS = {"lookup_order_status": lookup_order_status, "lookup_customer": lookup_customer}

def chat(user_input: str):
    messages = [
        {"role": "system", "content": "You are TicketPilot. Never guess. Always use tools. If tool returns not found, tell honestly."},
        {"role": "user", "content": user_input}
    ]
    resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto", temperature=0.2)
    msg = resp.choices[0].message
    print(f"\n--- RAW RESPONSE ---\nTool calls: {msg.tool_calls}\n-------------------")
    if not msg.tool_calls:
        return msg.content
    messages.append(msg)
    for tc in msg.tool_calls:
        args = json.loads(tc.function.arguments)
        print(f">>> Calling {tc.function.name} {args}")
        result = FUNCTIONS[tc.function.name](**args)
        print(f">>> Result: {result}")
        messages.append({"tool_call_id": tc.id, "role": "tool", "name": tc.function.name, "content": json.dumps(result)})
    final = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS, temperature=0.2)
    return final.choices[0].message.content

if __name__ == "__main__":
    print("TicketPilot Week 1 Started. Type exit to quit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ["exit", "quit"]: break
        if not q: continue
        print(f"\nAgent: {chat(q)}")