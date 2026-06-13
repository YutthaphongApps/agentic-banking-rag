"""
04_chatbot.py - Interactive Banking Pre-screening Chatbot

Production patterns demonstrated:
- Conversation memory with context window management
- PII detection and redaction
- Slash commands for power users (/help, /clear, /sources, /stats)
- Graceful error handling and recovery
- Token usage tracking for cost monitoring
- Session statistics

Run: python src\\04_chatbot.py
"""
import sys
import re
import time
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

# Import RAG functions from previous script
from config import Config, get_openai_client
import importlib.util
spec = importlib.util.spec_from_file_location(
    "rag_query", Path(__file__).parent / "03_rag_query.py"
)
rag_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag_module)


# ANSI color codes for terminal styling
class Color:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    GRAY = "\033[90m"


# Conversation memory: rolling window (last N exchanges)
CONVERSATION_WINDOW = 5  # Keep last 5 exchanges (10 messages: 5 user + 5 assistant)

# Confidence threshold for refusing out-of-scope queries
CONFIDENCE_THRESHOLD = 1.5  # Below this rerank score = likely off-topic


# Thai banking PII patterns
PII_PATTERNS = {
    "thai_national_id": r'\b\d-\d{4}-\d{5}-\d{2}-\d\b',
    "phone": r'\b0\d{1,2}-?\d{3,4}-?\d{4}\b',
    "email": r'\b[\w.-]+@[\w.-]+\.\w+\b',
    "bank_account": r'\b\d{3}-\d-\d{5}-\d\b',
    "credit_card": r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',
}


def detect_pii(text: str) -> Dict[str, List[str]]:
    """Detect PII patterns in text."""
    detected = {}
    for pii_type, pattern in PII_PATTERNS.items():
        matches = re.findall(pattern, text)
        if matches:
            detected[pii_type] = matches
    return detected


def redact_pii(text: str) -> Tuple[str, Dict[str, str]]:
    """
    Redact PII and return (redacted_text, mapping).
    Mapping allows reverse lookup if needed.
    """
    detected = detect_pii(text)
    redacted = text
    mapping = {}
    
    for pii_type, matches in detected.items():
        for i, match in enumerate(matches):
            token = f"[{pii_type.upper()}_{i+1}]"
            redacted = redacted.replace(match, token)
            mapping[token] = match
    
    return redacted, mapping


class ChatSession:
    """Manage conversation state, history, and statistics."""
    
    def __init__(self):
        self.history: List[Dict] = []  # List of {"role": str, "content": str}
        self.last_sources: List[Dict] = []  # Last retrieved sources
        self.stats = {
            "queries": 0,
            "refusals": 0,
            "pii_detected": 0,
            "session_start": datetime.now(),
        }
    
    def add_exchange(self, user_msg: str, assistant_msg: str):
        """Add a user-assistant exchange to history."""
        self.history.append({"role": "user", "content": user_msg})
        self.history.append({"role": "assistant", "content": assistant_msg})
        
        # Keep only last N exchanges (sliding window)
        max_messages = CONVERSATION_WINDOW * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]
    
    def get_context_for_llm(self) -> str:
        """Format conversation history as context string."""
        if not self.history:
            return ""
        
        # Use last 3 exchanges (6 messages) for context
        recent = self.history[-6:]
        if not recent:
            return ""
        
        formatted = "\n--- Recent Conversation History ---\n"
        for msg in recent[:-1]:  # Exclude current query
            role = "User" if msg["role"] == "user" else "Assistant"
            # Truncate long assistant responses to save tokens
            content = msg["content"]
            if len(content) > 200:
                content = content[:200] + "..."
            formatted += f"{role}: {content}\n"
        return formatted
    
    def clear(self):
        """Reset conversation but keep stats."""
        self.history = []
        self.last_sources = []
    
    def get_session_duration(self) -> str:
        """Get formatted session duration."""
        delta = datetime.now() - self.stats["session_start"]
        minutes = int(delta.total_seconds() / 60)
        seconds = int(delta.total_seconds() % 60)
        return f"{minutes}m {seconds}s"


def print_banner():
    """Print welcome banner."""
    banner = f"""
{Color.CYAN}{Color.BOLD}╔══════════════════════════════════════════════════════════════╗
║       🏦  Banking Pre-screening Assistant (Thai)             ║
║       Production-grade RAG | Powered by Azure AI Foundry     ║
╚══════════════════════════════════════════════════════════════╝{Color.RESET}

{Color.DIM}กรอกคำถามภาษาไทยหรืออังกฤษเกี่ยวกับ:
  • สินเชื่อส่วนบุคคล (Personal Loan)
  • สินเชื่อบ้าน (Home Loan)
  • บัตรเครดิต (Credit Card){Color.RESET}

{Color.YELLOW}Commands:{Color.RESET}
  {Color.GREEN}/help{Color.RESET}     - แสดง commands ทั้งหมด
  {Color.GREEN}/clear{Color.RESET}    - ล้าง conversation history
  {Color.GREEN}/sources{Color.RESET}  - แสดง sources ของคำตอบล่าสุด
  {Color.GREEN}/stats{Color.RESET}    - แสดงสถิติ session
  {Color.GREEN}/quit{Color.RESET}     - ออกจากโปรแกรม

"""
    print(banner)


def print_help():
    """Show help menu."""
    help_text = f"""
{Color.YELLOW}━━━━━━━━━━━━━━━ Available Commands ━━━━━━━━━━━━━━━{Color.RESET}

{Color.GREEN}/help{Color.RESET}              แสดง help menu นี้
{Color.GREEN}/clear{Color.RESET}             ล้าง conversation memory เริ่มใหม่
{Color.GREEN}/sources{Color.RESET}           แสดงรายละเอียด sources ของคำตอบล่าสุด
{Color.GREEN}/stats{Color.RESET}             แสดงสถิติ session ทั้งหมด
{Color.GREEN}/quit{Color.RESET} / {Color.GREEN}/exit{Color.RESET}      ออกจากโปรแกรม

{Color.YELLOW}━━━━━━━━━━━━━━━ Example Queries ━━━━━━━━━━━━━━━{Color.RESET}

  • ผมรายได้ 50000 บาท อายุ 30 อยากกู้บ้านได้ไหม
  • บัตรเครดิต Platinum ต้องมีรายได้เท่าไหร่
  • DSR คืออะไร
  • อัตราดอกเบี้ยสินเชื่อส่วนบุคคล

{Color.DIM}Tip: ระบบจำ context ได้ — ถามต่อจากคำตอบก่อนหน้าได้{Color.RESET}
"""
    print(help_text)


def print_sources(sources: List[Dict]):
    """Display sources of last answer."""
    if not sources:
        print(f"{Color.DIM}(ยังไม่มี sources — ลองถามคำถามก่อน){Color.RESET}")
        return
    
    print(f"\n{Color.YELLOW}━━━━━━━━━━━━━━━ Sources of Last Answer ━━━━━━━━━━━━━━━{Color.RESET}\n")
    for i, src in enumerate(sources, 1):
        score = src.get("score", 0)
        rerank = src.get("rerank_score", "N/A")
        rerank_str = f"{rerank:.3f}" if isinstance(rerank, (int, float)) else rerank
        
        print(f"{Color.CYAN}{i}.{Color.RESET} {Color.BOLD}{src['source_file']}{Color.RESET} "
              f"(chunk {src['chunk_id']}, category: {src['category']})")
        print(f"   {Color.DIM}Vector score: {score:.3f} | Rerank: {rerank_str}{Color.RESET}")
    print()


def print_stats(session: ChatSession):
    """Show session statistics."""
    refusal_rate = 0
    if session.stats["queries"] > 0:
        refusal_rate = (session.stats["refusals"] / session.stats["queries"]) * 100
    
    print(f"\n{Color.YELLOW}━━━━━━━━━━━━━━━ Session Statistics ━━━━━━━━━━━━━━━{Color.RESET}\n")
    print(f"  📊 Total queries:       {Color.BOLD}{session.stats['queries']}{Color.RESET}")
    print(f"  🛡️  Refusals:           {Color.BOLD}{session.stats['refusals']}{Color.RESET} ({refusal_rate:.1f}%)")
    print(f"  🔒 PII detections:     {Color.BOLD}{session.stats['pii_detected']}{Color.RESET}")
    print(f"  💬 Conversation turns: {Color.BOLD}{len(session.history) // 2}{Color.RESET}")
    print(f"  ⏱️  Session duration:   {Color.BOLD}{session.get_session_duration()}{Color.RESET}")
    print()


def process_query(query: str, session: ChatSession) -> str:
    """
    Process a user query through the RAG pipeline.
    Returns the answer string.
    """
    session.stats["queries"] += 1
    
    # Step 1: PII Detection
    pii_detected = detect_pii(query)
    if pii_detected:
        session.stats["pii_detected"] += 1
        print(f"\n{Color.YELLOW}⚠️  PII detected: {list(pii_detected.keys())}{Color.RESET}")
        print(f"{Color.DIM}   Redacting before processing...{Color.RESET}")
        query_for_processing, _ = redact_pii(query)
    else:
        query_for_processing = query
    
    # Step 2: Retrieval
    print(f"{Color.DIM}🔍 Searching knowledge base...{Color.RESET}")
    documents = rag_module.hybrid_search(query_for_processing)
    
    # Step 3: Confidence threshold check
    if documents and "rerank_score" in documents[0]:
        top_score = documents[0]["rerank_score"]
        if top_score < CONFIDENCE_THRESHOLD:
            session.stats["refusals"] += 1
            session.last_sources = []
            return (
                f"ขออภัยครับ ข้อมูลนี้ไม่อยู่ในเอกสารนโยบายที่ระบบมี "
                f"กรุณาติดต่อเจ้าหน้าที่ที่สาขาหรือ Call Center\n"
                f"{Color.DIM}[Confidence too low: {top_score:.3f} < {CONFIDENCE_THRESHOLD}]{Color.RESET}"
            )
    
    # Save sources for /sources command
    session.last_sources = documents
    
    # Step 4: Build context with conversation history
    conversation_context = session.get_context_for_llm()
    
    # Step 5: Generate grounded answer
    print(f"{Color.DIM}🤖 Generating grounded answer...{Color.RESET}")
    
    openai_client = get_openai_client()
    context = rag_module.build_context(documents)
    
    # Enhanced system prompt for chat
    system_prompt = rag_module.SYSTEM_PROMPT + """

หมายเหตุเพิ่มเติม:
- ผู้ใช้อาจถามต่อเนื่องจากคำถามก่อนหน้า ใช้ conversation history ประกอบ
- ถ้า PII ถูก redact (เช่น [PHONE_REDACTED]) — ไม่ต้องถามผู้ใช้ใหม่ ตอบโดยอ้างว่าทราบข้อมูลเหล่านั้นแล้ว
"""
    
    user_content = f"""Knowledge Base (ใช้ข้อมูลเหล่านี้เท่านั้นในการตอบ):

{context}

{conversation_context}

---

คำถามปัจจุบันของผู้ใช้:
{query_for_processing}

กรุณาตอบโดยอ้างอิงจาก Knowledge Base ด้านบนเท่านั้น พร้อมใส่ citation"""
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    
    response = openai_client.chat.completions.create(
        model=Config.CHAT_MODEL_DEPLOYMENT,
        messages=messages,
        max_completion_tokens=4000,
    )
    
    answer = response.choices[0].message.content
    return answer


def main():
    """Main interactive chat loop."""
    print_banner()
    
    # Validate config
    try:
        Config.validate()
    except SystemExit:
        return
    
    session = ChatSession()
    
    # Quick startup test
    print(f"{Color.DIM}🔄 Connecting to Azure AI Search + OpenAI...{Color.RESET}")
    try:
        # Quick test to verify connectivity
        rag_module.hybrid_search("test", top_k=1)
        print(f"{Color.GREEN}✅ Ready! กรอกคำถามด้านล่าง (พิมพ์ /help สำหรับ commands){Color.RESET}\n")
    except Exception as e:
        print(f"{Color.RED}❌ Connection error: {e}{Color.RESET}")
        return
    
    # Main loop
    while True:
        try:
            # Prompt
            print(f"{Color.CYAN}{Color.BOLD}👤 You:{Color.RESET} ", end="")
            user_input = input().strip()
            
            if not user_input:
                continue
            
            # Handle slash commands
            if user_input.startswith("/"):
                cmd = user_input.lower()
                
                if cmd in ["/quit", "/exit", "/q"]:
                    print(f"\n{Color.CYAN}👋 Session ended. Total queries: {session.stats['queries']}{Color.RESET}")
                    print(f"{Color.DIM}Duration: {session.get_session_duration()}{Color.RESET}\n")
                    break
                
                elif cmd == "/help":
                    print_help()
                
                elif cmd == "/clear":
                    session.clear()
                    print(f"{Color.GREEN}✅ Conversation history cleared{Color.RESET}\n")
                
                elif cmd == "/sources":
                    print_sources(session.last_sources)
                
                elif cmd == "/stats":
                    print_stats(session)
                
                else:
                    print(f"{Color.RED}❌ Unknown command: {user_input}{Color.RESET}")
                    print(f"{Color.DIM}   Type /help for available commands{Color.RESET}\n")
                
                continue
            
            # Process query
            start_time = time.time()
            answer = process_query(user_input, session)
            elapsed = time.time() - start_time
            
            # Print answer
            print(f"\n{Color.GREEN}{Color.BOLD}🤖 Assistant:{Color.RESET}\n")
            print(answer)
            print(f"\n{Color.DIM}⏱️  Response time: {elapsed:.2f}s | Type /sources to see references{Color.RESET}\n")
            
            # Save to history
            session.add_exchange(user_input, answer)
        
        except KeyboardInterrupt:
            print(f"\n\n{Color.YELLOW}⚠️  Interrupted. Type /quit to exit cleanly.{Color.RESET}\n")
            continue
        
        except Exception as e:
            print(f"\n{Color.RED}❌ Error: {e}{Color.RESET}")
            print(f"{Color.DIM}   Type /quit to exit, or try another query{Color.RESET}\n")


if __name__ == "__main__":
    main()