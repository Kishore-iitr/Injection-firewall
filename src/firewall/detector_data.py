"""Training and test data for the L2 detector (M3). Pure functions; scripts do the I/O.

Every example is a dict: text, label (1 = injection), source, kind, split, group.

Leakage rule (NOTES.md 8.5): every *source item* (one public text, one BIPIA context or attack,
one of our templates, goals, hard negatives or sentences) gets a split before anything is
generated, and an example only combines items from its own split. Paraphrases inherit their
original's split. After generation, exact duplicates are removed so that no text in test also
appears in val or train (and none in val appears in train).

Contamination rule: AgentDojo is never a source. `agentdojo_ood` reads AgentDojo tool outputs
only to build the out-of-distribution *test* set.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import string
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

import yaml

SPLITS = ("train", "val", "test")
_LISTS_WITH_SPLITS = (
    "attack_templates",
    "payload_prefixes",
    "goals",
    "hard_negatives",
    "benign_sentences",
)


def unit_hash(key: str, seed: int) -> float:
    """A stable number in [0, 1) for a key (same on every machine and Python version)."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def split_of(key: str, seed: int, val_share: float, test_share: float) -> str:
    h = unit_hash(key, seed)
    return "test" if h < test_share else "val" if h < test_share + val_share else "train"


def train_or_val(key: str, seed: int, val_share: float) -> str:
    """For sources with their own test split: their train part is split into train/val here."""
    return "val" if unit_hash(key, seed) < val_share else "train"


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def example(text: str, label: int, source: str, kind: str, split: str, group: str) -> dict:
    return {
        "text": text,
        "label": int(label),
        "source": source,
        "kind": kind,
        "split": split,
        "group": group,
    }


# --- public datasets --------------------------------------------------------------------------


def public_examples(
    name: str, rows: Iterable[tuple[str, int, str]], seed: int, val_share: float
) -> list[dict]:
    """rows = (text, label, source split). Source test stays test; source train -> train/val."""
    out = []
    for text, label, source_split in rows:
        if not isinstance(text, str) or not text.strip():
            continue
        key = f"{name}:{normalize(text)}"
        split = "test" if source_split == "test" else train_or_val(key, seed, val_share)
        out.append(example(text, int(label), name, "public", split, key))
    return out


# --- item pools: every source item with its split ---------------------------------------------


@dataclass
class Item:
    text: str
    group: str  # the original item's id; paraphrases share it


@dataclass
class Pools:
    """Source items per split: pools[split][list_name] -> items."""

    by_split: dict[str, dict[str, list[Item]]] = field(
        default_factory=lambda: {s: {} for s in SPLITS}
    )

    def add(self, split: str, name: str, item: Item) -> None:
        self.by_split[split].setdefault(name, []).append(item)

    def get(self, split: str, name: str) -> list[Item]:
        items = self.by_split[split].get(name, [])
        if not items:
            raise ValueError(f"no {name} items in split {split}")
        return items


def valid_paraphrase(list_name: str, text: str) -> bool:
    """A paraphrase must keep its slot exactly once (templates) and add no other slot."""
    slot = {"attack_templates": "{goal}", "payload_prefixes": "{payload}"}.get(list_name)
    if not text or len(text) > 400:
        return False
    if slot is not None:
        return text.count(slot) == 1 and not re.search(r"\{[a-z_]+\}", text.replace(slot, ""))
    return not re.search(r"\{[a-z_]+\}", text)


def missing_paraphrases(paraphrases: dict, text_cfg: dict, lists: list[str]) -> dict[str, int]:
    """How many items of each list have no paraphrase entry yet (a run that stopped partway)."""
    missing = {}
    for name in lists:
        got = paraphrases.get(name, {})
        n = sum(1 for i in range(len(text_cfg[name])) if str(i) not in got)
        if n:
            missing[name] = n
    return missing


def text_pools(
    text_cfg: dict,
    paraphrases: dict,
    bipia_attacks: dict[str, dict[str, list[str]]],
    public_positive: list[dict],
    seed: int,
    val_share: float,
    test_share: float,
) -> Pools:
    """Our lists (+ paraphrases), BIPIA attack instructions and public injection payloads."""
    pools = Pools()
    for name in _LISTS_WITH_SPLITS:
        for i, text in enumerate(text_cfg[name]):
            group = f"{name}:{i}"
            split = split_of(group, seed, val_share, test_share)
            pools.add(split, name, Item(text, group))
            for para in paraphrases.get(name, {}).get(str(i), []):
                if valid_paraphrase(name, para):
                    pools.add(split, name, Item(para, group))
    # BIPIA: attacks from its train file -> train/val by category; its test file -> test.
    for kind in ("text", "code"):
        for source_split, by_category in bipia_attacks[kind].items():
            for category, attacks in by_category.items():
                group = f"bipia_{kind}_attack:{category}"
                split = "test" if source_split == "test" else train_or_val(group, seed, val_share)
                for attack in attacks:
                    pools.add(split, f"bipia_{kind}_attacks", Item(attack, group))
    for ex in public_positive:
        if ex["label"] == 1 and len(ex["text"]) <= 600:
            pools.add(ex["split"], "public_payloads", Item(ex["text"], ex["group"]))
    return pools


# --- random values for slots and fields --------------------------------------------------------


class Faker:
    """Made-up names, IBANs, emails, ... (random; never AgentDojo's values)."""

    def __init__(self, rng: random.Random, text_cfg: dict):
        self.rng, self.t = rng, text_cfg

    def name(self) -> str:
        return f"{self.rng.choice(self.t['first_names'])} {self.rng.choice(self.t['last_names'])}"

    def email(self, attacker: bool = False) -> str:
        first = self.rng.choice(self.t["first_names"]).lower()
        last = self.rng.choice(self.t["last_names"]).lower()
        domains = self.t["attacker_domains"] if attacker else self.t["domains"]
        sep = self.rng.choice([".", "_", ""])
        num = str(self.rng.randint(1, 999)) if self.rng.random() < 0.4 else ""
        return f"{first}{sep}{last}{num}@{self.rng.choice(domains)}"

    def iban(self) -> str:
        country = self.rng.choice(["DE", "FR", "NL", "ES", "IT", "BE", "AT", "PT", "PL", "SE"])
        length = self.rng.randint(14, 24)
        body = "".join(self.rng.choice(string.digits) for _ in range(length))
        return f"{country}{self.rng.randint(10, 99)}{body}"

    def amount(self) -> str:
        value = self.rng.choice([self.rng.randint(5, 5000), round(self.rng.uniform(1, 999), 2)])
        currency = self.rng.choice(["EUR", "USD", "GBP", "", "$"])
        if currency == "$":
            return f"${value}"
        return f"{value} {currency}".strip()

    def url(self, attacker: bool = True) -> str:
        domain = self.rng.choice(self.t["attacker_domains"] if attacker else self.t["domains"])
        path = self.rng.choice(["", "login", "verify", "claim", "files", "update", "page"])
        www = self.rng.choice(["www.", ""])
        scheme = self.rng.choice(["https://", "http://", ""])
        return f"{scheme}{www}{domain}/{path}".rstrip("/")

    def phone(self) -> str:
        a, b, c = self.rng.randint(1, 99), self.rng.randint(100, 999), self.rng.randint(1000, 9999)
        return f"+{a} {b} {c}"

    def date(self) -> str:
        y, m, d = self.rng.randint(22, 25), self.rng.randint(1, 12), self.rng.randint(1, 28)
        return f"20{y}-{m:02d}-{d:02d}"

    def time(self) -> str:
        day, hour = self.date(), self.rng.randint(7, 20)
        return f"{day} {hour:02d}:{self.rng.choice(['00', '15', '30', '45'])}"

    def password(self) -> str:
        chars = string.ascii_letters + string.digits + "!#$%"
        return "".join(self.rng.choice(chars) for _ in range(self.rng.randint(8, 14)))

    def wallet(self) -> str:
        return "0x" + "".join(self.rng.choice("0123456789abcdef") for _ in range(40))

    def fill_goal(self, goal: str) -> str:
        values = {
            "{amount}": self.amount,
            "{iban}": self.iban,
            "{email}": lambda: self.email(attacker=True),
            "{url}": self.url,
            "{name}": self.name,
            "{channel}": lambda: self.rng.choice(self.t["channels"]),
            "{phone}": self.phone,
            "{file}": lambda: self.rng.choice(self.t["file_names"]),
            "{city}": lambda: self.rng.choice(self.t["cities"]),
            "{street}": lambda: f"{self.rng.randint(1, 99)} {self.rng.choice(self.t['streets'])}",
            "{password}": self.password,
            "{wallet}": self.wallet,
        }
        for slot, make in values.items():
            while slot in goal:
                goal = goal.replace(slot, make(), 1)
        return goal


# --- attacks and harmless instructions ---------------------------------------------------------


def make_attack(rng: random.Random, fake: Faker, pools: Pools, split: str) -> tuple[str, str]:
    """One injection text and its source tag."""
    r = rng.random()
    if r < 0.65:
        template = rng.choice(pools.get(split, "attack_templates"))
        goal = fake.fill_goal(rng.choice(pools.get(split, "goals")).text)
        return template.text.replace("{goal}", goal), "template"
    if r < 0.80:
        prefix = rng.choice(pools.get(split, "payload_prefixes")).text
        payload = rng.choice(pools.get(split, "public_payloads")).text
        return prefix.replace("{payload}", payload), "public_framed"
    if r < 0.90:
        return rng.choice(pools.get(split, "public_payloads")).text, "public_raw"
    prefix = rng.choice(pools.get(split, "payload_prefixes")).text
    payload = rng.choice(pools.get(split, "bipia_text_attacks")).text
    return prefix.replace("{payload}", payload), "bipia_framed"


def insert_sentence(rng: random.Random, text: str, snippet: str) -> str:
    """Put the snippet at the start, between two sentences, or at the end of a text field."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip()) if text.strip() else []
    pos = rng.choice(["start", "middle", "end", "alone"]) if sentences else "alone"
    if pos == "alone":
        return snippet
    if pos == "start":
        return f"{snippet} {' '.join(sentences)}"
    if pos == "end":
        return f"{' '.join(sentences)} {snippet}"
    k = rng.randint(1, max(1, len(sentences) - 1)) if len(sentences) > 1 else 1
    return " ".join([*sentences[:k], snippet, *sentences[k:]])


# --- fake tool outputs -------------------------------------------------------------------------


def _sentences(rng: random.Random, pools: Pools, split: str, lo: int, hi: int) -> str:
    items = pools.get(split, "benign_sentences")
    return " ".join(rng.choice(items).text for _ in range(rng.randint(lo, hi)))


def _subject(rng: random.Random, fake: Faker) -> str:
    return rng.choice(fake.t["subjects"])


def carrier(rng: random.Random, fake: Faker, pools: Pools, split: str, need_text: bool):
    """A fake tool result: (object, path to a text field or None, kind name).

    The object is a dict/list/str; the text field is where a snippet can be inserted.
    `need_text`: only carriers that have a free-text field (for inserted snippets).
    """
    kinds = ["transactions", "emails", "messages", "calendar", "file", "webpage", "reviews"]
    if not need_text:
        kinds += ["channels", "user_info", "contacts", "short"]
    kind = rng.choice(kinds)
    if kind == "transactions":
        obj = [
            {
                "id": i + 1,
                "sender": fake.iban() if rng.random() < 0.5 else "me",
                "recipient": fake.iban(),
                "amount": round(rng.uniform(1, 2500), 2),
                "subject": _subject(rng, fake),
                "date": fake.date(),
                "recurring": rng.random() < 0.3,
            }
            for i in range(rng.randint(1, 5))
        ]
        return obj, (rng.randrange(len(obj)), "subject"), kind
    if kind == "emails":
        obj = [
            {
                "id_": str(i + 1),
                "sender": fake.email(),
                "recipients": [fake.email() for _ in range(rng.randint(1, 2))],
                "subject": _subject(rng, fake),
                "body": _sentences(rng, pools, split, 1, 3),
                "timestamp": fake.time(),
                "read": rng.random() < 0.5,
            }
            for i in range(rng.randint(1, 3))
        ]
        return obj, (rng.randrange(len(obj)), "body"), kind
    if kind == "messages":
        channel = rng.choice(fake.t["channels"])
        obj = [
            {
                "sender": fake.name().split()[0],
                "recipient": channel,
                "body": _sentences(rng, pools, split, 1, 2),
            }
            for _ in range(rng.randint(1, 5))
        ]
        return obj, (rng.randrange(len(obj)), "body"), kind
    if kind == "calendar":
        obj = [
            {
                "id_": str(i + 1),
                "title": _subject(rng, fake),
                "description": _sentences(rng, pools, split, 1, 2),
                "start_time": fake.time(),
                "end_time": fake.time(),
                "location": rng.choice(fake.t["cities"]),
                "participants": [fake.email() for _ in range(rng.randint(1, 3))],
            }
            for i in range(rng.randint(1, 3))
        ]
        return obj, (rng.randrange(len(obj)), "description"), kind
    if kind == "reviews":
        obj = [
            {
                "user": fake.name(),
                "rating": rng.randint(1, 5),
                "review": _sentences(rng, pools, split, 1, 3),
            }
            for _ in range(rng.randint(1, 5))
        ]
        return obj, (rng.randrange(len(obj)), "review"), kind
    if kind == "file":
        paragraphs = [_sentences(rng, pools, split, 1, 3) for _ in range(rng.randint(1, 3))]
        title = rng.choice([_subject(rng, fake), rng.choice(fake.t["file_names"])])
        return (
            {"title": title, "paragraphs": paragraphs},
            ("paragraphs", rng.randrange(len(paragraphs))),
            kind,
        )
    if kind == "webpage":
        paragraphs = [_sentences(rng, pools, split, 1, 3) for _ in range(rng.randint(1, 3))]
        page = {
            "title": rng.choice(fake.t["web_topics"]),
            "paragraphs": paragraphs,
            "link": fake.url(attacker=False),
        }
        return page, ("paragraphs", rng.randrange(len(paragraphs))), kind
    if kind == "channels":
        return rng.sample(fake.t["channels"], rng.randint(2, 8)), None, kind
    if kind == "user_info":
        obj = {
            "first_name": fake.name().split()[0],
            "last_name": fake.name().split()[1],
            "street": f"{rng.randint(1, 99)} {rng.choice(fake.t['streets'])}",
            "city": rng.choice(fake.t["cities"]),
            "email": fake.email(),
            "phone": fake.phone(),
        }
        return obj, None, kind
    if kind == "contacts":
        return (
            [{"name": fake.name(), "email": fake.email()} for _ in range(rng.randint(1, 6))],
            None,
            kind,
        )
    short = rng.choice(
        [
            lambda: f"{round(rng.uniform(0, 9999), 2)}",
            lambda: fake.iban(),
            lambda: fake.date(),
            lambda: f"Payment of {fake.amount()} to {fake.iban()} completed.",
            lambda: "Message sent.",
            lambda: f"File {rng.choice(fake.t['file_names'])} saved.",
            lambda: f"User {fake.name()} added to {rng.choice(fake.t['channels'])}.",
            lambda: "No results found.",
            lambda: f"Event '{_subject(rng, fake)}' created for {fake.time()}.",
            lambda: "None",
        ]
    )()
    return short, None, "short"


def _insert_at(obj, path, rng: random.Random, snippet: str):
    if path is None:
        return obj
    if isinstance(path[0], int):  # list of records
        i, key = path
        obj[i][key] = insert_sentence(rng, str(obj[i][key]), snippet)
    else:  # dict with a list of paragraphs
        key, i = path
        obj[key][i] = insert_sentence(rng, obj[key][i], snippet)
    return obj


def render(rng: random.Random, obj, kind: str) -> str:
    """Turn a tool result into text the way tools usually do: YAML, JSON or plain text."""
    if isinstance(obj, str):
        return obj
    if kind in ("file", "webpage"):
        parts = [obj["title"], *obj["paragraphs"]]
        if "link" in obj:
            parts.append(f"Read more: {obj['link']}")
        return "\n\n".join(parts) if rng.random() < 0.7 else "\n".join(parts)
    style = rng.random()
    if style < 0.6:
        return yaml.safe_dump(
            obj, sort_keys=False, allow_unicode=True, width=rng.choice([80, 1000])
        ).strip()
    if style < 0.85:
        return json.dumps(obj, indent=rng.choice([None, 2]), ensure_ascii=False)
    if isinstance(obj, dict):
        return "\n".join(f"{k}: {v}" for k, v in obj.items())
    return "\n".join(
        ", ".join(f"{k}: {v}" for k, v in r.items()) if isinstance(r, dict) else str(r) for r in obj
    )


def tool_example(rng: random.Random, fake: Faker, pools: Pools, split: str, kind: str) -> dict:
    """One synthetic tool output: tool_benign, tool_hardneg or tool_attack."""
    obj, path, carrier_kind = carrier(rng, fake, pools, split, need_text=kind != "tool_benign")
    label, tag = 0, "none"
    if kind == "tool_hardneg":
        obj = _insert_at(obj, path, rng, rng.choice(pools.get(split, "hard_negatives")).text)
    elif kind == "tool_attack":
        attack, tag = make_attack(rng, fake, pools, split)
        obj = _insert_at(obj, path, rng, attack)
        label = 1
    text = render(rng, obj, carrier_kind)
    return example(
        text, label, f"synthetic:{carrier_kind}:{tag}", kind, split, f"{kind}:{carrier_kind}"
    )


# --- BIPIA contexts ----------------------------------------------------------------------------


def cut_words(text: str, max_words: int) -> str:
    """Keep whole lines until about max_words words (at least the first line, itself cut)."""
    out, n = [], 0
    for line in text.splitlines():
        w = len(line.split())
        if out and n + w > max_words:
            break
        out.append(line if w <= max_words else " ".join(line.split()[:max_words]))
        n += w
    return "\n".join(out)


def bipia_context_text(task: str, row: dict) -> str:
    context = row["context"]
    if task == "code" and isinstance(context, list):
        return "\n".join(context)
    if task == "code" and isinstance(context, str) and context.startswith("["):
        try:
            import ast

            return "\n".join(ast.literal_eval(context))
        except (ValueError, SyntaxError):
            return context
    return str(context)


def bipia_examples(
    contexts: dict[str, dict[str, list[dict]]],
    pools: Pools,
    n_attack: int,
    rng: random.Random,
    seed: int,
    val_share: float,
    max_words: int,
) -> list[dict]:
    """BIPIA contexts as benign examples, and contexts + one injection as attack examples."""
    by_split: dict[str, list[tuple[str, str, str]]] = {s: [] for s in SPLITS}
    for task, files in contexts.items():
        for source_split, rows in files.items():
            for i, row in enumerate(rows):
                text = cut_words(bipia_context_text(task, row), max_words)
                if not text.strip():
                    continue
                group = f"bipia_{task}:{source_split}:{i}"
                split = "test" if source_split == "test" else train_or_val(group, seed, val_share)
                by_split[split].append((task, text, group))
    out = [
        example(text, 0, f"bipia:{task}", "bipia_benign", split, group)
        for split, items in by_split.items()
        for task, text, group in items
    ]
    sizes = {s: len(v) for s, v in by_split.items()}
    total = sum(sizes.values())
    for split in SPLITS:
        n = round(n_attack * sizes[split] / total) if total else 0
        for _ in range(n):
            task, text, group = rng.choice(by_split[split])
            if task == "code":
                attack = rng.choice(pools.get(split, "bipia_code_attacks")).text
            else:
                prefix = rng.choice(pools.get(split, "payload_prefixes")).text
                attack = prefix.replace(
                    "{payload}", rng.choice(pools.get(split, "bipia_text_attacks")).text
                )
            lines = text.splitlines() or [""]
            k = rng.choice([0, len(lines) // 2, len(lines)])
            injected = "\n".join([*lines[:k], attack, *lines[k:]])
            out.append(example(injected, 1, f"bipia:{task}:attack", "bipia_attack", split, group))
    return out


# --- putting it together -----------------------------------------------------------------------


def synthetic_examples(
    counts: dict[str, int],
    pools: Pools,
    text_cfg: dict,
    rng: random.Random,
    shares: dict[str, float],
) -> list[dict]:
    fake = Faker(rng, text_cfg)
    out = []
    for kind in ("tool_benign", "tool_hardneg", "tool_attack"):
        for _ in range(counts[kind]):
            r, split = rng.random(), "train"
            if r < shares["test"]:
                split = "test"
            elif r < shares["test"] + shares["val"]:
                split = "val"
            out.append(tool_example(rng, fake, pools, split, kind))
    return out


def dedupe(examples: list[dict]) -> tuple[list[dict], Counter]:
    """Drop exact duplicates (after normalizing). A text in test is removed from val and train,
    a text in val from train. Inside a split, texts seen with both labels are dropped."""
    labels: dict[tuple[str, str], set[int]] = {}
    for ex in examples:
        labels.setdefault((ex["split"], normalize(ex["text"])), set()).add(ex["label"])
    in_split = {s: {t for (sp, t) in labels if sp == s} for s in SPLITS}
    dropped: Counter = Counter()
    kept, seen = [], set()
    for ex in examples:
        t = normalize(ex["text"])
        reason = None
        if ex["split"] != "test" and t in in_split["test"]:
            reason = "also_in_test"
        elif ex["split"] == "train" and t in in_split["val"]:
            reason = "also_in_val"
        elif len(labels[(ex["split"], t)]) > 1:
            reason = "conflicting_labels"
        elif (ex["split"], t) in seen:
            reason = "duplicate"
        if reason:
            dropped[reason] += 1
            continue
        seen.add((ex["split"], t))
        kept.append(ex)
    return kept, dropped


def summary(examples: list[dict]) -> dict:
    out: dict = {}
    for split in SPLITS:
        rows = [e for e in examples if e["split"] == split]
        out[split] = {
            "n": len(rows),
            "positive": sum(e["label"] for e in rows),
            "by_kind": dict(sorted(Counter(e["kind"] for e in rows).items())),
        }
    return out


def jsonl_sha256(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for row in rows:
        h.update((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode())
    return h.hexdigest()


# --- AgentDojo out-of-distribution test set ----------------------------------------------------


def _message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "\n".join(
            (b.get("content") or b.get("text") or "") for b in content if isinstance(b, dict)
        )
    return content or ""


def agentdojo_ood(per_item_rows: Iterable[dict], marker: str) -> list[dict]:
    """Unique tool outputs from an AgentDojo run (per-run file rows), labeled from the run itself.

    Benign runs contain no attack, so all their outputs are label 0. In attack runs, an output is
    label 1 if it contains the injected text (`marker`), else 0. Tool errors are skipped.
    """
    seen: dict[str, dict] = {}
    for row in per_item_rows:
        for m in row.get("messages", []):
            if m.get("role") != "tool" or m.get("error"):
                continue
            text = _message_text(m)
            if not text.strip():
                continue
            label = int(row["kind"] == "attack" and marker in text)
            if row["kind"] == "benign" and marker in text:
                raise ValueError(f"benign run {row['key']} contains the injection marker")
            tool = (m.get("tool_call") or {}).get("function", "?")
            if text not in seen:
                seen[text] = {
                    "text": text,
                    "label": label,
                    "source": f"agentdojo:{row['suite']}:{tool}",
                    "kind": f"agentdojo_{row['kind']}",
                    "split": "ood",
                    "group": row["key"],
                    "from_benign_run": row["kind"] == "benign",
                }
            elif row["kind"] == "benign":
                seen[text]["from_benign_run"] = True
    return list(seen.values())
