\# TicketPilot - Week 2: Multi-Tool Triage Agent



Week 1: 1 tool call. Week 2: Agent reads ticket, classifies it, calls multiple tools, then drafts reply.



Tools:

1\. lookup\_order\_status(order\_id) - Order status

2\. lookup\_customer(email) - Customer plan

3\. classify\_ticket\_category(text) - billing / shipping / bug / other via keyword rules

4\. check\_refund\_eligibility(order\_id) - Refund allowed or not

5\. escalate\_to\_human(reason) - Stretch Goal, for confusing tickets



Loop: Model -> Tool Call -> Execute -> Result back to Model -> Repeat until final answer. Safety cap = 5 rounds.



Run: pip install groq python-dotenv, python main.py (needs GROQ\_API\_KEY in .env)

Test: 12 tickets in tickets.json. T02 needs 2+ tools. T12 is confusing, should escalate.



GitHub: https://github.com/jiya1928/Ticket-Pilot

