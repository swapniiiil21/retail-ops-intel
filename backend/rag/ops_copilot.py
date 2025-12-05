from .groq_client import chat_with_groq
from ..db.db_utils import get_connection
import pandas as pd

def answer_ops_question(question: str) -> str:
    conn = get_connection()
    if not conn:
        return "Database connection failed."

    # Pull last 14 days for better context
    sales = pd.read_sql("""
        SELECT DATE(txn_timestamp) AS day, SUM(total_amount) AS sales
        FROM sales_transactions
        GROUP BY day
        ORDER BY day DESC
        LIMIT 14;
    """, conn)

    # Convert DataFrame to readable text
    sales_context = sales.to_string(index=False)

    # Intelligent business reasoning prompt
    final_prompt = f"""
You are a **Senior Retail Operations Analyst AI**. 
You must provide **deep, business-level insights**, not basic math.

Here is the last 14 days of daily sales data:

{sales_context}

When answering the user's question, you MUST:
- Identify trends (up/down)
- Compare week-on-week patterns
- Highlight unusual dips or spikes
- Consider operational causes like:
    • stockouts
    • store closures
    • low footfall
    • seasonal effects
    • pricing or discount issues
    • supply delays
- Provide root-cause hypotheses
- Give clear action recommendations
- Be concise and professional

Now answer the user's question:

**{question}**
"""

    return chat_with_groq(final_prompt)
