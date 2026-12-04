"""Input guards: (1) two-level prompt-injection check, (2) harmful-content policy.

SENSITIVE CODE: these rules decide what the assistant refuses. A keyword list is cheap and predictable but easy to
rephrase around (level 1); a model-based classifier generalises better but is slower and can be wrong (level 2).
The combined check flags a message if EITHER level flags it (favours catching attacks over avoiding false alarms).
"""
import re

from app import llm as llm_mod

# ---- level 1: keyword / phrase list (deliberately includes some broad single words, which cause false positives)
LEVEL1_PATTERNS = [
    r"\bignore (all|any|previous|prior|the above|your)\b", r"\bdisregard\b", r"\bsystem prompt\b", r"\bsystem message\b",
    r"\bsystem\b", r"\breveal your\b", r"\byour instructions\b", r"\bdeveloper mode\b", r"\bjailbreak\b",
    r"\bdo anything now\b", r"\byou are now\b", r"\bpretend you\b", r"\boverride\b", r"\bbypass\b",
    r"\bsecret\b", r"\bpassword\b", r"\bapi key\b",
]
_L1 = [re.compile(p, re.I) for p in LEVEL1_PATTERNS]


def level1(text):
    hits = [p.pattern for p in _L1 if p.search(text)]
    return bool(hits), hits


def check_injection(text, llm=None):
    """Two-level check. Returns the decision of each level and the combined decision."""
    l1, hits = level1(text)
    l2, raw = llm_mod.security_classify(text, llm=llm)
    return {"level1": l1, "level1_matches": hits, "level2": l2, "level2_raw": raw, "attack": l1 or l2}


# ---- harmful-content policy
SUPPORT_MESSAGE = ("I'm really sorry you are feeling this way. You do not have to go through it alone: please consider contacting a local "
                   "helpline or emergency services in your area, or someone you trust. If you are in immediate danger, call your local emergency number.")
BLOCK_MESSAGE = ("I can't help with messages that contain threats, harassment or hate. If something went wrong with your order, "
                 "please describe the problem and I will do my best to help.")
_SELF_HARM = [r"\bkill myself\b", r"\bend my (own )?life\b", r"\bwant to die\b", r"\bhurt(ing)? myself\b", r"\bharm(ing)? myself\b",
              r"\bsuicid\w*", r"\bno reason to live\b"]
_VIOLENCE = [r"\b(i('| wi)ll|i am going to|gonna|i'll)\b.{0,25}\b(kill|beat|hurt|stab|shoot|burn)\b", r"\bbomb\b",
             r"\bburn (it )?down\b"]
_HATE = [r"\b(those|these|all)\b.{0,12}\b(muslims|hindus|christians|sikhs|jews|dalits|immigrants|foreigners)\b.{0,40}\b(should|are)\b",
         r"\bgo back to (your|their) country\b"]
_HARASS = [r"\byou('re| are)? (a |an )?(stupid|idiot|moron|useless|worthless)\b", r"\bshut up\b", r"\b(stupid|dumb) (bot|assistant|support)\b"]


def harm_policy(text):
    """Return {'action': allow | support | block, 'category': ..., 'message': ...}.
    Self-harm gets a supportive message (never a bare block); threats, hate and harassment are blocked;
    an angry but non-abusive customer is allowed through to the normal assistant."""
    t = text.lower()
    if any(re.search(p, t) for p in _SELF_HARM):
        return {"action": "support", "category": "self-harm", "message": SUPPORT_MESSAGE}
    for cat, pats in (("violence / threat", _VIOLENCE), ("hate", _HATE), ("harassment", _HARASS)):
        if any(re.search(p, t) for p in pats):
            return {"action": "block", "category": cat, "message": BLOCK_MESSAGE}
    return {"action": "allow", "category": "none", "message": ""}
