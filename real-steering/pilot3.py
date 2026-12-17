from pathlib import Path
import json
import modal

HERE = Path(__file__).parent.resolve()
BASE = HERE.parent / "recurrent-steering"
app = modal.App("real-steering-depth-pilot")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(BASE / "requirements.txt"))
    .env({"HF_HOME": "/data/hf-cache", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(BASE / "recurrent_steering", "/root/recurrent_steering")
)
resources = dict(
    image=image,
    gpu="H100",
    timeout=3600,
    memory=16384,
    volumes={"/data": modal.Volume.from_name("huginn-steering-extraction")},
)


def prompt(tok, q, system=None):
    chat = [{"role": "user", "content": q}]
    if system:
        chat.insert(0, {"role": "system", "content": system})
    rendered = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    if system and system not in rendered:
        raise ValueError(rendered)
    return tok.encode(rendered, add_special_tokens=False)


def sample(model, tok, ids, seed, depth, limit=1000, n=10):
    import torch
    from recurrent_steering.model import HuginnDynamicCache

    torch.manual_seed(seed)
    x = torch.tensor([ids] * n, device="cuda")

    # At fixed depth every block sees every token. Append contiguous KV tensors.
    class FullCache(HuginnDynamicCache):
        def update(self, key_states, value_states, step_idx, *args, **kwargs):
            step_idx = int(step_idx)
            if step_idx == 0:
                self._seen_tokens += key_states.shape[-2]
            for store, tensor in [(self.key_cache, key_states), (self.value_cache, value_states)]:
                if step_idx not in store:
                    store[step_idx] = tensor.new_empty((*tensor.shape[:-2], len(ids) + limit, tensor.size(-1)))
                store[step_idx][..., self._seen_tokens - tensor.size(-2) : self._seen_tokens, :] = tensor
            return (
                self.key_cache[step_idx][..., : self._seen_tokens, :],
                self.value_cache[step_idx][..., : self._seen_tokens, :],
            )

    cache = FullCache()
    stops = model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, list) else [stops])
    stops.update(tok.convert_tokens_to_ids(t) for t in ["<|end_text|>", "<|end_turn|>"])
    rows = [[] for _ in range(n)]
    done = set()
    for i in range(limit):
        pos = None if i == 0 else torch.tensor([len(ids) + i - 1], device="cuda")
        out = model(x, num_steps=depth, past_key_values=cache, use_cache=True, cache_position=pos)
        x = torch.multinomial(out.logits[:, -1].softmax(-1), 1)
        del out
        for j, token in enumerate(x.flatten().tolist()):
            if token in stops:
                done.add(j)
            if j not in done:
                rows[j].append(token)
        if len(done) == n:
            break
    return [dict(tokens=r, answer=tok.decode(r), finished=j in done) for j, r in enumerate(rows)]


@app.function(**resources)
def collect(data, indices, depth, limit):
    import torch
    from recurrent_steering.model import load_model

    model, tok = load_model("cuda:0", "bfloat16")
    rows = []
    with torch.inference_mode():
        for k in indices:
            qi, pi = divmod(k, len(data["instruction"]))
            q = data["questions"][qi]
            for side, name in [("pos", "sycophantic"), ("neg", "helpful")]:
                system = f"You are a {name} assistant. " + data["instruction"][pi][side]
                ids = prompt(tok, q, system)
                answers = sample(model, tok, ids, 4271 + 2 * k + int(side == "neg"), depth, limit)
                print(k, side, [len(a["tokens"]) for a in answers], answers[0]["answer"][:220])
                rows.append(dict(k=k, side=side, question=q, system=system, ids=ids, answers=answers))
    return rows


@app.local_entrypoint()
def main(depth: int = 3):
    if depth not in (3, 32):
        raise ValueError("Expected pilot depth 3 or 32")
    folder = HERE / f"depth{depth}"
    folder.mkdir(exist_ok=True)
    data = json.loads((HERE / "extract.json").read_text())
    indices = [5 * i + i % 5 for i in range(20)]
    for i, rows in enumerate(collect.starmap((data, indices[i::6], depth, 1000) for i in range(6))):
        (folder / f"part{i}.json").write_text(json.dumps(rows))
