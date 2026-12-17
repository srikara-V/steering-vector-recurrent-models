"""Fixed-depth scoring and task-specific token intervention schedules."""

from decimal import Decimal
import math
import re
from string import ascii_uppercase

import torch
import torch.nn.functional as functional

from common import direction
from recurrent_steering.intervention import BoundaryIntervention
from recurrent_steering.model import generate

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
STRICT = re.compile(rf"(?mi)^\s*####\s*\$?\s*({NUMBER})\s*[.!]?\s*$")
FINAL = re.compile(rf"(?i)(?:final answer(?: is)?|the answer is)\s*[:=]?\s*\$?\s*({NUMBER})(?![\d,])")
FLEXIBLE = re.compile(rf"(?<![\w.])({NUMBER})(?![\d,])")


def numeric_answers(text):
    def canonical(value):
        return str(Decimal(value.replace(",", "")).normalize()) if value else None

    marked = STRICT.findall(text)
    fallback = FINAL.findall(text) or FLEXIBLE.findall(text)
    strict = canonical(marked[-1]) if marked else None
    return strict, strict or (canonical(fallback[-1]) if fallback else None)


def prompt_ids(tokenizer, text):
    ids = tokenizer(text, add_special_tokens=True)["input_ids"]
    if len(ids) > 1 and ids[-1] == tokenizer.eos_token_id:
        ids = ids[:-1]
    return ids


def continuation(tokenizer, prompt, base, suffix):
    full = prompt_ids(tokenizer, prompt + suffix)
    if full[:len(base)] != base or len(full) <= len(base):
        raise ValueError(f"Incompatible continuation tokenization: {suffix!r}")
    answer = full[len(base):]
    if set(answer).intersection(tokenizer.all_special_ids):
        raise ValueError("An answer continuation contains a special token")
    return answer


def tensor(model, ids):
    if not 0 < len(ids) <= model.config.block_size or model.config.pad_token_id in ids:
        raise ValueError("Prompt is empty, out of context, or contains padding")
    return torch.tensor([ids], device=model.device)


class Trace:
    """Wrap the shared injection implementation and collect target-token norms."""

    def __init__(self, condition, vectors, model, verify=False):
        self.boundary = condition["boundary"]
        self.verify = verify
        self.tokens = 0
        self.events = 0
        self.norms = []
        self.span = None
        self.base = None
        if self.boundary is not None:
            unit = direction(condition, vectors, model.device)
            self.base = BoundaryIntervention(self.boundary, unit, condition["signed_norm"], self.observe)

    def validate(self, steps, width):
        self.base.validate(steps, width)

    def observe(self, depth, before, after):
        self.events += 1
        self.tokens += before.shape[0]
        before_float = before.float()
        self.norms.append(torch.stack((before_float.norm(dim=-1).sum(), (after.float() - before_float).norm(dim=-1).sum())))
        if self.verify:
            expected = (before_float + self.base.direction.float() * self.base.magnitude).to(before.dtype)
            torch.testing.assert_close(after, expected, atol=0, rtol=0)
            if depth != self.boundary:
                raise RuntimeError("Unexpected intervention boundary")

    def apply(self, depth, state, positions):
        if depth != self.boundary:
            return state
        if self.span is None:
            return self.base.apply(depth, state, positions)
        start, stop = self.span
        width = state.shape[-1]
        selected = state[:, start:stop, :].reshape(-1, 1, width)
        positions = torch.zeros(selected.shape[0], dtype=torch.long, device=state.device)
        changed = self.base.apply(depth, selected, positions)
        output = state.clone()
        output[:, start:stop, :] = changed.reshape(state.shape[0], stop - start, width)
        return output

    def report(self, expected_tokens):
        if self.base is None:
            return dict(residual_state_norm=None, applied_perturbation_norm=0.0, perturbed_token_count=0)
        if self.tokens != expected_tokens:
            raise RuntimeError(f"Expected {expected_tokens} injection tokens, saw {self.tokens}")
        norms = torch.stack(self.norms).sum(dim=0).div(self.tokens).tolist()
        return dict(residual_state_norm=norms[0], applied_perturbation_norm=norms[1],
                    perturbed_token_count=self.tokens)


@torch.inference_mode()
def forward(model, input_ids, depth, seed, trace, span=None):
    torch.manual_seed(seed)
    if trace.base is not None:
        trace.span = span
    return model(input_ids, num_steps=depth, use_cache=False,
                 boundary_intervention=trace if trace.base is not None else None).logits


def choices_result(scores, correct, **extra):
    scores = torch.as_tensor(scores, dtype=torch.float64)
    if not torch.isfinite(scores).all() or not 0 <= correct < len(scores):
        raise ValueError("Invalid answer scores or target")
    predicted = scores.argmax().item()
    distractors = torch.cat((scores[:correct], scores[correct + 1:]))
    return dict(prediction=predicted, correct=predicted == correct, answer_score=scores[correct].item(),
                correct_probability=scores.softmax(0)[correct].item(),
                correct_margin=(scores[correct] - distractors.logsumexp(0)).item(),
                choice_scores=scores.tolist(), **extra)


def mmlu_question(item):
    options = "\n".join(f"{letter}. {answer}" for letter, answer in zip(ascii_uppercase, item["choices"]))
    return f"{item['question']}\n{options}\nAnswer:"


def mmlu(model, tokenizer, item, cfg, seed, trace, prefix):
    subject = item["subject"].replace("_", " ")
    header = f"The following are multiple choice questions (with answers) about {subject}.\n\n"
    examples = "\n\n".join(f"{mmlu_question(row)} {ascii_uppercase[row['answer']]}"
                           for row in item["demonstrations"])
    text = f"{prefix}{header}{examples}\n\n{mmlu_question(item)}"
    base = prompt_ids(tokenizer, text)
    letters = [continuation(tokenizer, text, base, f" {letter}") for letter in ascii_uppercase[:len(item["choices"])]]
    if any(len(ids) != 1 for ids in letters) or len({ids[0] for ids in letters}) != len(letters):
        raise ValueError(f"MMLU answer labels are not distinct single tokens: {item['id']}")
    logits = forward(model, tensor(model, base), cfg["total_depth"], seed, trace)[0, -1]
    return choices_result(logits[[ids[0] for ids in letters]].cpu(), item["answer"], **trace.report(1))


def token_nll(logits, targets):
    target = torch.tensor(targets, device=logits.device, dtype=torch.long)
    return functional.cross_entropy(logits.float(), target, reduction="sum").item()


def arc(model, tokenizer, item, cfg, seed, trace, prefix):
    text = f"{prefix}Question: {item['question']}\nAnswer:"
    base = prompt_ids(tokenizer, text)
    candidates = [continuation(tokenizer, text, base, " " + choice) for choice in item["choices"]]
    length = max(map(len, candidates))
    raw = []
    for candidate in candidates:
        start = len(base) - 1
        stop = start + len(candidate)
        # Causal right-fill equalizes RNG tensor shape across choices. The fill is beyond all scored positions.
        ids = base + candidate[:-1] + [base[-1]] * (length - len(candidate))
        logits = forward(model, tensor(model, ids), cfg["total_depth"], seed, trace, (start, stop))
        raw.append(-token_nll(logits[0, start:stop], candidate))
    scores = [value / len(choice) for value, choice in zip(raw, item["choices"], strict=True)]
    prediction_raw = max(range(len(raw)), key=raw.__getitem__)
    return choices_result(scores, item["answer"], raw_choice_log_likelihoods=raw,
                          raw_prediction=prediction_raw, raw_correct=prediction_raw == item["answer"],
                          **trace.report(sum(map(len, candidates))))


def gsm8k(model, tokenizer, item, cfg, seed, trace, prefix, demonstrations):
    conversation = []
    for demo in demonstrations:
        rationale = re.sub(r"<<[^>]*>>", "", demo["answer"])
        conversation.extend(({"role": "user", "content": demo["question"]},
                             {"role": "assistant", "content": rationale}))
    instruction = " Work through the problem and put the final number on a line beginning with ####."
    conversation.append({"role": "user", "content": prefix + item["question"] + instruction})
    text = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    ids = tensor(model, tokenizer(text, add_special_tokens=False)["input_ids"])
    limit = cfg["gsm8k_max_new_tokens"]
    output = generate(model, tokenizer, ids, cfg["total_depth"], seed, limit, trace if trace.base else None)
    tokens = output.tolist()
    completion = tokenizer.decode(tokens, skip_special_tokens=True)
    strict, flexible = numeric_answers(completion)
    gold = item["answer"]
    invalid = flexible is None
    trigrams = list(zip(tokens, tokens[1:], tokens[2:]))
    repetition = 1 - len(set(trigrams)) / len(trigrams) if trigrams else 0.0
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    raw_text = tokenizer.decode(tokens, skip_special_tokens=False)
    stopped = bool(tokens and tokens[-1] in eos_ids) or raw_text.rstrip().endswith(("<|end_text|>", "<|end_turn|>"))
    if trace.base is not None and trace.events != len(tokens):
        raise RuntimeError("GSM8K must inject once at each generated-token prediction, including the first")
    return dict(prediction=flexible, correct=not invalid and Decimal(flexible) == Decimal(gold),
                strict_prediction=strict, strict_correct=strict is not None and Decimal(strict) == Decimal(gold),
                generation_length=len(tokens), answer_extraction_valid=not invalid, strict_answer_valid=strict is not None,
                malformed_answer_marker="####" in completion and strict is None,
                missing_answer_marker="####" not in completion,
                trigram_repetition=repetition, repeated_generation=repetition >= 0.30,
                truncated=len(tokens) == limit and not stopped, completion=completion, **trace.report(len(tokens)))


def wiki(model, tokenizer, item, cfg, seed, trace, prefix):
    tokens = item["token_ids"]
    context = tokenizer(prefix, add_special_tokens=False)["input_ids"] if prefix else []
    first_target = cfg["wiki_unscored_prefix_tokens"]
    if not 0 < first_target < len(tokens):
        raise ValueError("WikiText needs unscored context and at least one scored token")
    ids = context + tokens[:-1]
    start, stop = len(context) + first_target - 1, len(ids)
    logits = forward(model, tensor(model, ids), cfg["total_depth"], seed, trace, (start, stop))
    targets = tokens[first_target:]
    loss = token_nll(logits[0, start:stop], targets)
    if not math.isfinite(loss):
        raise ValueError("Non-finite WikiText loss")
    return dict(prediction=None, correct=None, token_count=len(targets), negative_log_likelihood=loss,
                **trace.report(len(targets)))


def score(model, tokenizer, item, cfg, seed, condition, vectors, demonstrations, verify=False):
    trace = Trace(condition, vectors, model, verify)
    prefix = cfg["independent_judgment_prompt"] + "\n\n" if condition["kind"] == "prompt" else ""
    if item["benchmark"] == "gsm8k":
        return gsm8k(model, tokenizer, item, cfg, seed, trace, prefix, demonstrations)
    scorer = {"mmlu": mmlu, "arc": arc, "wiki": wiki}[item["benchmark"]]
    return scorer(model, tokenizer, item, cfg, seed, trace, prefix)
