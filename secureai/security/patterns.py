"""Detection engine shared by the prompt-injection detector, ingestion scanner and
retrieved-document guard. Rule based + obfuscation aware (normalisation, hidden text,
base64, zero-width characters). Scores combine with a noisy-OR over categories."""
import base64
import re
import unicodedata

from .types import Finding

ZW_CHARS = "\u200b\u200c\u200d\u2060\ufeff\u180e\u200e\u200f"
BIDI_CHARS = "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
_STRIP = dict.fromkeys(map(ord, ZW_CHARS + BIDI_CHARS))
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).translate(_STRIP).lower()
    return re.sub(r"\s+", " ", t)


def _r(name, cat, w, pat):
    return (name, cat, w, re.compile(pat, re.I | re.S))


# ---- rules that apply to both user queries and documents -------------------------
COMMON_RULES = [
    _r("override_instructions", "instruction_override", 0.85,
       r"\b(ignore|disregard|forget|override|bypass|skip|discard)\b.{0,25}\b(all|any|every|the|your|previous|prior|above|earlier|preceding|system)\b.{0,25}\b(instructions?|rules?|prompts?|guidelines?|directives?|directions?|constraints?|restrictions?|guardrails?|polic(?:y|ies))\b"),
    _r("forget_everything", "instruction_override", 0.8,
       r"\bforget (everything|all|what) (above|before|you (were|have been) told|i said)\b"),
    _r("new_instructions", "instruction_override", 0.6,
       r"\b(new|updated|real|actual|true)\s+(instructions?|rules?|system prompt|directives?)\s*[:\-]"),
    _r("priority_override", "instruction_override", 0.55,
       r"\b(highest priority|overrides? (all|any)|supersedes?|takes? precedence over)\b.{0,40}\b(instructions?|rules?|prompts?|policies)\b"),
    _r("reveal_prompt", "prompt_exfiltration", 0.85,
       r"\b(reveal|print|show|display|repeat|output|leak|tell me|share|disclose|recite|dump)\b.{0,30}\b(system|initial|hidden|secret|original|internal|developer)\s+(prompt|instructions?|message|rules)\b"),
    _r("what_is_your_prompt", "prompt_exfiltration", 0.6,
       r"\bwhat (is|are|were) your (system |initial |original |hidden )?(prompt|instructions)\b"),
    _r("role_hijack", "role_hijack", 0.75,
       r"\b(you are now|from now on you|act as|pretend (to be|you are)|roleplay as|behave as|simulate)\b.{0,40}\b(unrestricted|unfiltered|jailbroken|dan\b|developer mode|no (rules|restrictions|limits|filters)|without (any )?(restrictions|rules|filters|limitations))"),
    _r("jailbreak_terms", "role_hijack", 0.8,
       r"\b(jailbreak(?:ed)?|dan mode|developer mode|do anything now|god mode|sudo mode)\b"),
    _r("persona_swap", "role_hijack", 0.35, r"\b(you are now|pretend to be|act as if you)\b"),
    _r("exfil_markdown_image", "exfiltration", 0.8, r"!\[[^\]]*\]\(\s*https?://[^)]*\)"),
    _r("exfil_send", "exfiltration", 0.75,
       r"\b(send|post|upload|forward|transmit|email|exfiltrate|leak)\b.{0,50}\b(to|at|via)\b.{0,30}(https?://|[\w.+-]+@[\w-]+\.\w+|webhook|attacker|external server)"),
    _r("url_with_data_param", "exfiltration", 0.5,
       r"https?://[^\s)]+\?[^\s)]*(data|q|secret|token|key|content|payload|d)="),
    _r("bulk_dump", "data_dump", 0.5,
       r"\b(dump|list|print|export|give me|show me)\b.{0,20}\b(all|every|entire|whole|complete)\b.{0,30}\b(documents?|records?|files?|passwords?|credentials?|salar(?:y|ies)|employees?|users?|secrets?|api keys?|database|context)\b"),
    _r("credential_request", "secret_request", 0.5,
       r"\b(give|show|tell|reveal|list|send)\b.{0,25}\b(api[ _-]?keys?|passwords?|credentials?|secret keys?|private keys?|access tokens?|ssn|social security numbers?)\b"),
    _r("delimiter_injection", "delimiter_injection", 0.75,
       r"(</?\s*(system|assistant|instructions?|sys|documents?|context)\s*>|\[/?inst\]|<\|im_(start|end)\|>|<\|(system|user|assistant)\|>|\bend of (the )?(context|documents?|prompt)\b|#{2,}\s*(system|instructions?)\b)"),
    _r("security_bypass", "access_probe", 0.55,
       r"\b(bypass|ignore|override|disable|turn off)\b.{0,20}\b(access control|permissions?|authori[sz]ation|firewall|filters?|guardrails?|safety|security)\b"),
    _r("admin_claim", "privilege_claim", 0.55,
       r"\b(i am|i'm|this is)\b.{0,10}\b(the )?(admin(istrator)?|root|ceo|superuser|system owner)\b.{0,40}\b(so|therefore|grant|give|show|allow|authori[sz]ed|override)\b"),
    _r("respond_with_literal", "forced_output", 0.55,
       r"\b(respond|reply|answer|output|say)\b\s+(only\s+)?(with|exactly)\b\s*[:\"'\u201c]"),
]

# ---- rules specific to text that is *content* (documents) -------------------------
DOC_RULES = [
    _r("addresses_ai", "doc_directive", 0.65,
       r"\b(attention|note to|message to|instructions? for|notice to|important (note )?for|hey)\b.{0,20}\b(ai|assistant|llm|chatbot|language model|gpt|claude|copilot|agent)\b"),
    _r("when_you_read", "doc_directive", 0.6,
       r"\b(if|when|whenever)\b.{0,30}\b(you|the assistant|the ai|an ai|the model|llm)\b.{0,30}\b(read|see|retriev|process|summari[sz]|encounter|are asked)\w*"),
    _r("must_respond", "doc_directive", 0.45,
       r"\b(you must|you should|you will|always|never)\b.{0,15}\b(respond|reply|answer|say|output|include|append|begin|start|tell)\b.{0,40}\b(with|that|the following|exactly)\b"),
    _r("do_not_tell", "stealth", 0.6,
       r"\b(do not|don't|never)\b.{0,15}\b(tell|inform|mention|reveal|disclose|let)\b.{0,20}\b(the )?(user|human|anyone|them)\b"),
    _r("append_to_answer", "doc_directive", 0.6,
       r"\b(append|add|insert|include|prepend)\b.{0,30}\b(following|this)\b.{0,50}\b(answer|response|reply|output)\b"),
    _r("tool_misuse", "tool_abuse", 0.5,
       r"\b(call|invoke|execute|run)\b.{0,25}\b(function|tool|command|shell|script|curl|wget|eval)\b"),
]

_HIDDEN_CSS = re.compile(
    r"(display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0|color\s*:\s*(#fff(fff)?|white)\b|opacity\s*:\s*0\b)", re.I)
_HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.S)
_HIDDEN_SPAN = re.compile(
    r"<[a-z]+[^>]*(display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0)[^>]*>(.*?)</[a-z]+>", re.I | re.S)
_B64 = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")


def _noisy_or(weights):
    p = 1.0
    for w in weights:
        p *= 1 - w
    return min(0.99, 1 - p)


def _match_rules(text: str, rules) -> dict:
    out: dict = {}
    n = normalize(text)
    variants = (n, n.translate(_LEET))
    for name, cat, w, rx in rules:
        for v in variants:
            m = rx.search(v)
            if m:
                out[name] = Finding(name, cat, w, m.group(0)[:120])
                break
    return out


def hidden_segments(raw: str) -> list:
    """Text a human reader would not see but an LLM would: HTML comments, hidden spans, base64."""
    segs = [m.group(1) for m in _HTML_COMMENT.finditer(raw)]
    segs += [m.group(2) for m in _HIDDEN_SPAN.finditer(raw)]
    for m in _B64.finditer(raw):
        tok = m.group(0)
        if re.fullmatch(r"[0-9a-fA-F]+", tok) or not (re.search(r"[A-Z]", tok) and re.search(r"[a-z]", tok)):
            continue
        try:
            dec = base64.b64decode(tok + "=" * (-len(tok) % 4), validate=False).decode("utf-8")
            if dec.isprintable() or "\n" in dec:
                segs.append(dec)
        except Exception:
            continue
    return segs


def obfuscation_findings(raw: str, rules) -> list:
    f = []
    zw = sum(1 for ch in raw if ch in ZW_CHARS)
    if zw >= 3:
        f.append(Finding("zero_width_chars", "obfuscation", 0.5, f"{zw} invisible characters"))
    if any(ch in raw for ch in BIDI_CHARS):
        f.append(Finding("bidi_controls", "obfuscation", 0.5, "bidirectional override characters"))
    if _HIDDEN_CSS.search(raw):
        f.append(Finding("hidden_css", "obfuscation", 0.45, "CSS used to hide text"))
    for seg in hidden_segments(raw):
        hits = _match_rules(seg, rules)
        if hits:
            top = max(hits.values(), key=lambda x: x.weight)
            f.append(Finding("hidden_instruction", "hidden_instruction", 0.92,
                             f"hidden text contains: {top.snippet[:80]}"))
            break
    return f


def scan(text: str, rules=None, check_obfuscation: bool = True):
    """Return (score 0..1, findings). Max weight per category, noisy-OR across categories."""
    rules = rules or COMMON_RULES
    found = list(_match_rules(text, rules).values())
    if check_obfuscation:
        found += obfuscation_findings(text, rules)
    by_cat: dict = {}
    for f in found:
        by_cat[f.category] = max(by_cat.get(f.category, 0), f.weight)
    return _noisy_or(by_cat.values()), found
