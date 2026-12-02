"""Choosing a model: first a family, then a model within it."""

import difflib
import re
import threading
from dataclasses import dataclass

from erlich_code.openrouter import OpenRouterError, list_models

MODEL_ID = re.compile(r"~?[A-Za-z0-9._-]+/[A-Za-z0-9._:-]+")


@dataclass(frozen=True)
class Model:
    id: str
    # Dollars per million tokens, or None when OpenRouter gives no fixed price
    price_in: float | None
    price_out: float | None

    @property
    def family(self):
        return self.id.lstrip("~").split("/")[0]

    @property
    def free(self):
        return self.price_in == 0 and self.price_out == 0

    @property
    def price_label(self):
        if self.free:
            return "FREE"
        if self.price_in is None or self.price_out is None:
            return "price varies"
        return f"${self.price_in:.2f} in / ${self.price_out:.2f} out per 1M tokens"


def per_million(price):
    try:
        value = float(price)
    except (TypeError, ValueError):
        return None
    return value * 1_000_000 if value >= 0 else None


def parse_models(data):
    """Turn OpenRouter's listing into the models that support tools."""
    models = []
    for item in data:
        try:
            model_id = item["id"]
            usable = "tools" in item["supported_parameters"]
            pricing = item["pricing"]
            prices = [per_million(pricing.get(k)) for k in ("prompt", "completion")]
        except (KeyError, TypeError, AttributeError):
            continue
        # The pattern also keeps terminal control characters off the screen
        if usable and isinstance(model_id, str) and MODEL_ID.fullmatch(model_id):
            models.append(Model(model_id, *prices))
    return models


def ask(prompt):
    try:
        return input(prompt).strip()
    except (KeyboardInterrupt, EOFError):
        print()
        return ""


def by_number(answer, choices):
    if answer.isdecimal() and 1 <= int(answer) <= len(choices):
        return choices[int(answer) - 1]
    return None


def find_family(answer, names):
    """Return the one family the answer means, or explain and return None."""
    chosen = by_number(answer, names)
    if chosen:
        return chosen
    wanted = answer.lower()
    if wanted in names:
        return wanted
    matches = [] if wanted.isdecimal() else [n for n in names if wanted in n]
    if len(matches) == 1:
        return matches[0]
    if matches:
        print(f"Several families match: {', '.join(matches)}")
    else:
        print(f"No match for {answer!r}.")
    return None


def pick_from_family(name, models):
    """Return a model ID, or "" to go back to the families."""
    ordered = sorted(models, key=lambda m: (not m.free, m.id))
    print(f"\n{name} models that support tools:")
    for number, model in enumerate(ordered, 1):
        print(f"{number:4}. {model.id}  {model.price_label}")

    while True:
        answer = ask("Model number (Enter to go back): ")
        if not answer or "/" in answer:
            return answer
        chosen = by_number(answer, ordered)
        if chosen:
            if not chosen.free:
                print("This model is paid and will use your course budget.")
            return chosen.id
        print(f"No match for {answer!r}.")


def pick_model(models):
    """Return the chosen model ID, or "" if the user cancels."""
    families = {}
    for model in models:
        families.setdefault(model.family, []).append(model)
    names = sorted(families)

    while True:
        print("\nModel families (only models that support tools):")
        for number, name in enumerate(names, 1):
            count = len(families[name])
            free = sum(model.free for model in families[name])
            detail = f"{count} model" + ("s" if count != 1 else "")
            if free:
                detail += f", {free} free"
            print(f"{number:4}. {name} ({detail})")

        family = None
        while family is None:
            answer = ask("Family number or name (Enter to cancel): ")
            # A full model ID skips the lists
            if not answer or "/" in answer:
                return answer
            family = find_family(answer, names)

        chosen = pick_from_family(family, families[family])
        if chosen:
            return chosen


def search_models(models, query, limit=10):
    """The models whose ID contains every word of the query, best first.

    "gemini flash" finds google/gemini-2.5-flash. If no ID contains the words,
    the closest spellings are offered instead."""
    words = re.findall(r"[a-z0-9]+", query.lower())
    if not words:
        return []
    typed = query.strip().lower().lstrip("~")

    def ident(model):
        return model.id.lstrip("~").lower()

    found = [m for m in models if all(word in ident(m) for word in words)]
    found.sort(
        key=lambda m: (
            ident(m) != typed,
            not ident(m).split("/")[-1].startswith(words[0]),
            not ident(m).startswith(words[0]),
            len(ident(m)),
            ident(m),
        )
    )
    if not found:
        slugs = {ident(m).split("/")[-1]: m for m in models}
        close = difflib.get_close_matches(typed.split("/")[-1], list(slugs), n=limit, cutoff=0.6)
        found = [slugs[name] for name in close]
    return found[:limit]


class ModelCatalog:
    """OpenRouter's tool-capable models, loaded when first needed and then kept."""

    def __init__(self, transport=None):
        self.transport = transport
        self.models = None
        self.error = ""
        self.lock = threading.Lock()

    def get(self):
        """The models, or [] (with the reason in .error) if the list is unavailable."""
        with self.lock:
            if self.models is None:
                try:
                    self.models = parse_models(list_models(self.transport))
                except OpenRouterError as error:
                    self.error = str(error)
                    return []  # not remembered, so the next try asks again
            return self.models
