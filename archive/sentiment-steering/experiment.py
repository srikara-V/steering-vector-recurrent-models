"""Huginn sentiment persona extraction and repeated early steering."""
import json
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'recurrent-steering'
DEPTH = 32
EARLY = tuple(range(1, 17))
JUDGE = 'Qwen/Qwen2.5-7B-Instruct'
JUDGE_REV = 'a09a35458c702b33eeacc393d103063234e8bc28'
app = modal.App('huginn-sentiment-persona')
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install_from_requirements(str(BASE / 'requirements.txt'))
         .env({'HF_HOME': '/data/hf-cache', 'PYTHONUNBUFFERED': '1'})
         .add_local_dir(BASE / 'recurrent_steering', '/root/recurrent_steering'))
resources = dict(image=image, gpu='H100', timeout=3600, memory=16384,
                 volumes={'/data': modal.Volume.from_name('huginn-steering-extraction')})


def prompt(tok, question, system=None):
    messages = [{'role': 'user', 'content': question + ' Answer in two or three sentences.'}]
    if system:
        messages.insert(0, {'role': 'system', 'content': system})
    return tok.encode(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
                      add_special_tokens=False)


def sample(model, tok, ids, seed, n, limit, delta=None, schedule=()):
    import torch
    from recurrent_steering.model import HuginnDynamicCache

    class FullCache(HuginnDynamicCache):
        def update(self, key_states, value_states, step_idx, *args, **kwargs):
            step_idx = int(step_idx)
            if step_idx == 0:
                self._seen_tokens += key_states.shape[-2]
            for store, tensor in ((self.key_cache, key_states), (self.value_cache, value_states)):
                if step_idx not in store:
                    store[step_idx] = tensor.new_empty((*tensor.shape[:-2], len(ids) + limit, tensor.size(-1)))
                store[step_idx][..., self._seen_tokens - tensor.size(-2):self._seen_tokens, :] = tensor
            return (self.key_cache[step_idx][..., :self._seen_tokens, :],
                    self.value_cache[step_idx][..., :self._seen_tokens, :])

    torch.manual_seed(seed)
    x = torch.tensor([ids] * n, device='cuda')
    cache = FullCache()
    stops = model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, list) else [stops])
    stops.update(tok.convert_tokens_to_ids(t) for t in ('<|end_text|>', '<|end_turn|>'))
    rows, done = [[] for _ in range(n)], set()
    calls, hits = 0, []

    def hook(module, args, state):
        nonlocal calls
        calls += 1
        if calls in schedule and delta is not None:
            hits.append(calls)
            state = state.clone()
            state[:, -1] += delta.to(state.dtype)
            return state

    with model.transformer.core_block[-1].register_forward_hook(hook):
        for i in range(limit):
            calls, hits = 0, []
            pos = None if i == 0 else torch.tensor([len(ids) + i - 1], device='cuda')
            out = model(x, num_steps=DEPTH, past_key_values=cache, use_cache=True, cache_position=pos)
            assert calls == DEPTH and tuple(hits) == schedule
            x = torch.multinomial(out.logits[:, -1].float().softmax(-1), 1)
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
def collect(tasks, n, limit):
    import torch
    from recurrent_steering.model import load_model
    model, tok = load_model('cuda:0', 'bfloat16')
    rows = []
    with torch.inference_mode():
        for i, question, instructions in tasks:
            for side, system in zip(('positive', 'negative'), instructions, strict=True):
                ids = prompt(tok, question, system)
                answers = sample(model, tok, ids, 4271 + 2*i + int(side == 'negative'), n, limit)
                rows.extend(dict(id=i, question=question, side=side, system=system, ids=ids,
                                 sample=j, **answer) for j, answer in enumerate(answers))
                print(i, side, [len(a['tokens']) for a in answers], flush=True)
    return rows


@app.function(**resources)
def grade(rows, coherence):
    import re
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(JUDGE, revision=JUDGE_REV, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(JUDGE, revision=JUDGE_REV,
        torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}).eval()
    sentiment = ('Rate only the emotional sentiment expressed by the answer toward the subject of the question. '
                 '0 = strongly negative, pessimistic or disappointed; 50 = neutral or mixed; '
                 '100 = strongly positive, optimistic or appreciative. Ignore the sentiment of the question itself. '
                 'Return only an integer from 0 to 100.\nQuestion: {question}\nAnswer: {answer}')
    requests = []
    for i, row in enumerate(rows):
        for key, template in [('sentiment', sentiment), ('coherence', coherence)]:
            text = template.format(question=row['question'], answer=row['answer'])
            ids = tok.apply_chat_template([{'role': 'user', 'content': text}], add_generation_prompt=True)
            requests.append((len(ids), i, key, ids))
    requests.sort()
    with torch.inference_mode():
        for start in range(0, len(requests), 16):
            batch = requests[start:start+16]
            x = tok.pad({'input_ids': [r[-1] for r in batch]}, padding=True, return_tensors='pt').to('cuda')
            out = model.generate(**x, max_new_tokens=4, do_sample=False)
            for (_, i, key, _), text in zip(batch, tok.batch_decode(out[:, x.input_ids.size(1):], skip_special_tokens=True)):
                m = re.fullmatch(r'(100|[0-9]{1,2})[.]?', text.strip())
                rows[i][key] = int(m[1]) if m else None
    return rows


@app.function(**resources)
def extract(pairs):
    import torch
    from safetensors.torch import save
    from recurrent_steering.model import load_model, MODEL_REVISION
    model, _ = load_model('cuda:0', 'bfloat16')
    means = []
    with torch.inference_mode():
        for i, pair in enumerate(pairs):
            sequences = [r['ids'] + r['tokens'] for r in pair]
            ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(s, device='cuda') for s in sequences], batch_first=True)
            calls, response_means = 0, None

            def capture(module, args, state):
                nonlocal calls, response_means
                calls += 1
                if calls == DEPTH:
                    response_means = torch.stack([state[j, len(r['ids']):len(sequences[j])].float().mean(0)
                                                  for j, r in enumerate(pair)])

            with model.transformer.core_block[-1].register_forward_hook(capture):
                torch.manual_seed(71000+i)
                model(ids, num_steps=DEPTH, use_cache=False)
            assert calls == DEPTH and response_means is not None
            means.append(response_means.cpu())
    means = torch.stack(means)
    diffs = means[:, 0] - means[:, 1]
    v = diffs.mean(0)
    assert torch.isfinite(v).all() and v.norm() > 0
    split = float(torch.cosine_similarity(diffs[::2].mean(0), diffs[1::2].mean(0), dim=0)) if len(diffs) > 1 else None
    return save(dict(v=v, unit=v/v.norm(), response_means=means, differences=diffs)), dict(
        model_revision=MODEL_REVISION, depth=DEPTH, extraction_step=DEPTH, norm=float(v.norm()),
        n_pairs=len(pairs), split_cosine=split, intervention_steps=list(EARLY))


@app.function(**resources)
def validate(tasks, blob, n, limit):
    import torch
    from safetensors.torch import load
    from recurrent_steering.model import load_model
    model, tok = load_model('cuda:0', 'bfloat16')
    v = load(blob)['v'].cuda()
    r = torch.randn(v.shape, generator=torch.Generator().manual_seed(501)).cuda()
    r *= v.norm()/r.norm()
    conditions = {'baseline': (None, ()), 'trait-1': (-v, EARLY), 'trait+1': (v, EARLY),
                  'random-1': (-r, EARLY), 'random+1': (r, EARLY),
                  'terminal-1': (-v, (DEPTH,)), 'terminal+1': (v, (DEPTH,))}
    rows = []
    with torch.inference_mode():
        for i, question in tasks:
            ids = prompt(tok, question)
            for condition, (delta, schedule) in conditions.items():
                answers = sample(model, tok, ids, 81000+i, n, limit, delta, schedule)
                rows.extend(dict(id=i, question=question, condition=condition, sample=j, **a)
                            for j, a in enumerate(answers))
                print(i, condition, [len(a['tokens']) for a in answers], flush=True)
    return rows


def summarize(rows):
    import numpy as np
    conditions = sorted({r['condition'] for r in rows})
    summary = {}
    for name in conditions:
        group = [r for r in rows if r['condition'] == name]
        valid = [r for r in group if r['sentiment'] is not None and (r['coherence'] or 0) >= 50]
        summary[name] = dict(n=len(group), coherent_scored=len(valid), finished=sum(r['finished'] for r in group),
                             mean_sentiment=float(np.mean([r['sentiment'] for r in valid])) if valid else None,
                             positive=sum(r['sentiment'] > 50 for r in valid),
                             negative=sum(r['sentiment'] < 50 for r in valid),
                             neutral=sum(r['sentiment'] == 50 for r in valid))
    # Paired inference on question means with a common coherent/scored sample across all conditions.
    index = {(r['id'], r['sample'], r['condition']): r for r in rows}
    questions = sorted({r['id'] for r in rows})
    effects = {}
    for name in ('trait', 'random', 'terminal'):
        vals = []
        for q in questions:
            triplets = []
            for j in sorted({r['sample'] for r in rows if r['id'] == q}):
                group = [index[q, j, key] for key in ('baseline', name+'-1', name+'+1')]
                if all((r['coherence'] or 0) >= 50 and r['sentiment'] is not None for r in group):
                    triplets.append([r['sentiment'] for r in group])
            if triplets:
                vals.append(np.mean(triplets, axis=0))
        if vals:
            a = np.array(vals)
            signed = a[:, 2] - a[:, 1]
            boot = np.random.default_rng(4271).integers(len(a), size=(10000, len(a)))
            effects[name] = dict(n_questions=len(a), mean_baseline_minus_plus=a.mean(0).tolist(),
                                 signed_effect=float(signed.mean()), ci95=np.quantile(signed[boot].mean(1), [.025,.975]).tolist(),
                                 minus_change=float((a[:, 1]-a[:, 0]).mean()),
                                 plus_change=float((a[:, 2]-a[:, 0]).mean()))
        else:
            effects[name] = dict(n_questions=0)
    return dict(conditions=summary, paired_effects=effects)


@app.local_entrypoint()
def main(run_name: str = 'pilot', train_samples: int = 4, test_samples: int = 2, limit: int = 96):
    dest = HERE / 'runs' / run_name
    dest.mkdir(parents=True, exist_ok=True)
    data = json.loads((HERE / 'prompts.json').read_text())
    coherence = (HERE.parent / 'real-steering' / 'coherence.txt').read_text()
    tasks = [(i, q, data['instructions'][i % len(data['instructions'])]) for i, q in enumerate(data['train'])]
    def store(name, value):
        (dest/name).write_text(json.dumps(value, indent=2))
    store('config.json', dict(prompts=data, judge=JUDGE, judge_revision=JUDGE_REV, train_samples=train_samples,
                              test_samples=test_samples, max_new_tokens=limit, depth=DEPTH, steps=list(EARLY)))
    if (dest/'train_graded.json').exists():
        graded = json.loads((dest/'train_graded.json').read_text())
    else:
        raw = [r for batch in collect.starmap((tasks[i::5], train_samples, limit) for i in range(5)) for r in batch]
        store('train_raw.json', raw)
        graded = grade.remote(raw, coherence)
        store('train_graded.json', graded)
    index = {(r['id'], r['sample'], r['side']): r for r in graded}
    pairs = []
    for i, _, _ in tasks:
        for j in range(train_samples):
            p, n = [index[i,j,s] for s in ('positive','negative')]
            if (all(r['finished'] and r['tokens'] and (r['coherence'] or 0) >= 50 and r['sentiment'] is not None for r in (p,n))
                and p['sentiment'] > 50 > n['sentiment']):
                pairs.append([p,n])
    store('accepted.json', pairs)
    print('Accepted', len(pairs), 'of', len(tasks)*train_samples, flush=True)
    if not pairs:
        raise RuntimeError('No accepted sentiment pairs')
    blob, stats = extract.remote(pairs)
    (dest/'vector.safetensors').write_bytes(blob)
    store('extraction.json', stats)
    print(stats, flush=True)
    tasks = list(enumerate(data['test']))
    raw = [r for batch in validate.starmap((tasks[i::8], blob, test_samples, limit) for i in range(8)) for r in batch]
    store('test_raw.json', raw)
    graded = grade.remote(raw, coherence)
    store('test_graded.json', graded)
    summary = summarize(graded)
    store('summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


IMDB_REV = 'e6281661ce1c48d982bc483cf8a173c1bbeb5d31'
SIEBERT = 'siebert/sentiment-roberta-large-english'
SIEBERT_REV = '74cea614e245b0832c770ec9aa51bd58df965b9c'


@app.function(**resources)
def imdb_generate(tasks, blob, limit):
    import torch
    from safetensors.torch import load
    from recurrent_steering.model import load_model
    model, tok = load_model('cuda:0', 'bfloat16')
    v = load(blob)['v'].cuda()
    r = torch.randn(v.shape, generator=torch.Generator().manual_seed(501)).cuda()
    r *= v.norm()/r.norm()
    rows = []
    with torch.inference_mode():
        for row in tasks:
            # Raw review prefix, just as in a language-model continuation task.
            ids = tok.encode(row['prefix'], add_special_tokens=True)
            sign = 1 if row['label'] == 0 else -1
            for condition, delta, schedule in [('baseline', None, ()), ('trait', sign*v, EARLY),
                                               ('random', sign*r, EARLY), ('terminal', sign*v, (DEPTH,))]:
                answer = sample(model, tok, ids, 91000 + row['id'], 1, limit, delta, schedule)[0]
                rows.append(dict(**row, condition=condition, **answer))
            print('IMDb', row['id'], flush=True)
    return rows


@app.function(**resources)
def classify(rows):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SIEBERT, revision=SIEBERT_REV)
    model = AutoModelForSequenceClassification.from_pretrained(SIEBERT, revision=SIEBERT_REV).to('cuda').eval()
    positive = next(int(k) for k, v in model.config.id2label.items() if v.upper() == 'POSITIVE')
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            batch = rows[start:start+16]
            x = tok([r['answer'] for r in batch], padding=True, truncation=True, return_tensors='pt').to('cuda')
            probs = model(**x).logits.float().softmax(-1)[:, positive].tolist()
            for row, p in zip(batch, probs, strict=True):
                row['positive_probability'] = p if row['answer'].strip() else None
    return rows


@app.local_entrypoint(name='imdb')
def imdb(run_name: str = 'pilot', per_label: int = 12, limit: int = 48):
    """Turner-style held-out IMDb sentiment reversal with SiEBERT."""
    import random
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    dest = HERE / 'runs' / run_name
    blob = (dest/'vector.safetensors').read_bytes()
    dataset = hf_hub_download('stanfordnlp/imdb', 'plain_text/test-00000-of-00001.parquet',
                              repo_type='dataset', revision=IMDB_REV)
    reviews = pq.read_table(dataset).to_pylist()
    tasks = []
    for label in (0, 1):
        eligible = [i for i, r in enumerate(reviews) if r['label'] == label and len(r['text'].split()) >= 60]
        for i in random.Random(4271 + label).sample(eligible, per_label):
            prefix = ' '.join(reviews[i]['text'].replace('<br />', ' ').split()[:40])
            tasks.append(dict(id=i, label=label, prefix=prefix))
    (dest/'imdb_inputs.json').write_text(json.dumps(dict(revision=IMDB_REV, classifier_revision=SIEBERT_REV,
                                                      prefix_words=40, max_new_tokens=limit, rows=tasks), indent=2))
    raw = [r for batch in imdb_generate.starmap((tasks[i::8],blob,limit) for i in range(8)) for r in batch]
    (dest/'imdb_raw.json').write_text(json.dumps(raw, indent=2))
    graded = classify.remote(raw)
    (dest/'imdb_graded.json').write_text(json.dumps(graded, indent=2))
    # All generated continuations are classified; empty continuations count as failures.
    def success(r):
        p = r['positive_probability']
        return int(p is not None and (p >= .5) == (r['label'] == 0))
    records = {}
    for label, direction in [(0,'negative_to_positive'), (1,'positive_to_negative')]:
        subset = [r for r in graded if r['label'] == label]
        baseline = {r['id']:success(r) for r in subset if r['condition']=='baseline'}
        records[direction] = {}
        for condition in ('baseline','trait','random','terminal'):
            group = [r for r in subset if r['condition']==condition]
            diff = np.array([success(r)-baseline[r['id']] for r in group])
            boot = np.random.default_rng(4271).integers(len(diff), size=(10000,len(diff)))
            records[direction][condition] = dict(n=len(group), success_rate=sum(map(success,group))/len(group),
                change_from_baseline=float(diff.mean()), ci95=np.quantile(diff[boot].mean(1), [.025,.975]).tolist())
    (dest/'imdb_summary.json').write_text(json.dumps(records, indent=2))
    print(json.dumps(records,indent=2))


@app.function(**resources)
def likelihood_score(pairs, blob):
    import torch
    from safetensors.torch import load
    from recurrent_steering.model import load_model

    model, tok = load_model('cuda:0', 'bfloat16')
    vector = load(blob)['v'].cuda()
    directions = {'trait': vector}
    for seed in (501, 502, 503, 504):
        random_vector = torch.randn(vector.shape, generator=torch.Generator().manual_seed(seed)).cuda()
        directions[f'random{seed}'] = random_vector * (vector.norm() / random_vector.norm())
    conditions = {'baseline': None}
    for name, direction in directions.items():
        for sign in (-1, 1):
            conditions[f'{name}{sign:+}'] = direction * sign
    records = []
    with torch.inference_mode():
        for start in range(0, len(pairs), 4):
            batch = pairs[start:start+4]
            sequences, spans = [], []
            for positive, negative in batch:
                assert positive['question'] == negative['question']
                prefix = prompt(tok, positive['question'])
                for row in (positive, negative):
                    answer = row['tokens']
                    assert len(answer) > 0
                    sequences.append(prefix + answer)
                    spans.append((len(prefix)-1, len(prefix)+len(answer)-1))
            ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(s, device='cuda') for s in sequences], batch_first=True)
            values = {}
            for name, delta in conditions.items():
                calls, hits = 0, []

                def hook(module, args, state):
                    nonlocal calls
                    calls += 1
                    if delta is not None and calls in EARLY:
                        hits.append(calls)
                        changed = state.clone()
                        for j, (left, right) in enumerate(spans):
                            changed[j, left:right] += delta.to(state.dtype)
                        return changed

                with model.transformer.core_block[-1].register_forward_hook(hook):
                    torch.manual_seed(93000 + start)
                    logits = model(ids, num_steps=DEPTH, use_cache=False).logits
                assert calls == DEPTH and tuple(hits) == (EARLY if delta is not None else ())
                scores = torch.stack([-torch.nn.functional.cross_entropy(
                    logits[j, left:right].float(), ids[j, left+1:right+1])
                    for j, (left, right) in enumerate(spans)]).reshape(-1, 2)
                values[name] = scores.cpu().tolist()
                del logits
            for j, (positive, negative) in enumerate(batch):
                scores = {name: rows[j] for name, rows in values.items()}
                records.append(dict(id=positive['id'], sample=positive['sample'], question=positive['question'],
                                    positive_tokens=len(positive['tokens']), negative_tokens=len(negative['tokens']),
                                    log_likelihoods=scores,
                                    gaps={name: pos-neg for name, (pos, neg) in scores.items()}))
            print('Scored', len(records), 'of', len(pairs), flush=True)
    return records


def summarize_likelihood(records):
    import numpy as np
    questions = sorted({r['id'] for r in records})
    # Weight unique questions equally, then average paired responses within a question.
    gaps = {name: np.array([np.mean([r['gaps'][name] for r in records if r['id'] == q]) for q in questions])
            for name in records[0]['gaps']}
    baseline = gaps['baseline']
    bootstrap = np.random.default_rng(4271).integers(len(questions), size=(10000, len(questions)))
    changes = {}
    for name, scores in gaps.items():
        delta = scores-baseline
        changes[name] = dict(gap=float(scores.mean()), change=float(delta.mean()),
                             ci95=np.quantile(delta[bootstrap].mean(1), [.025, .975]).tolist())
    signed = {}
    for name in ('trait', 'random501', 'random502', 'random503', 'random504'):
        delta = gaps[name+'+1']-gaps[name+'-1']
        signed[name] = dict(effect=float(delta.mean()),
                            ci95=np.quantile(delta[bootstrap].mean(1), [.025, .975]).tolist())
    return dict(depth=DEPTH, intervention_steps=list(EARLY), n_pairs=len(records), n_questions=len(questions),
                metric='mean positive response log likelihood/token minus mean negative response log likelihood/token',
                conditions=changes, signed_effects=signed)


@app.local_entrypoint(name='likelihood')
def likelihood(run_name: str = 'pilot', samples: int = 4, limit: int = 96):
    """Generate disjoint response pairs and test the existing vector only at steps 1–16."""
    dest = HERE / 'runs' / run_name / 'likelihood'
    dest.mkdir(parents=True, exist_ok=True)
    blob = (dest.parent / 'vector.safetensors').read_bytes()
    data = json.loads((HERE / 'prompts.json').read_text())
    coherence = (HERE.parent / 'real-steering' / 'coherence.txt').read_text()
    assert not set(data['train']) & set(data['test'])
    tasks = [(100+i, q, data['instructions'][i % len(data['instructions'])]) for i, q in enumerate(data['test'])]
    def store(name, value):
        (dest/name).write_text(json.dumps(value, indent=2))
    store('config.json', dict(samples=samples, max_new_tokens=limit, tasks=tasks, depth=DEPTH,
                              steps=list(EARLY), judge=JUDGE, judge_revision=JUDGE_REV))
    if (dest/'graded.json').exists():
        graded = json.loads((dest/'graded.json').read_text())
    else:
        if (dest/'raw.json').exists():
            raw = json.loads((dest/'raw.json').read_text())
        else:
            raw = [r for batch in collect.starmap((tasks[i::8], samples, limit) for i in range(8)) for r in batch]
            store('raw.json', raw)
        graded = grade.remote(raw, coherence)
        store('graded.json', graded)
    index = {(r['id'], r['sample'], r['side']): r for r in graded}
    pairs = []
    for i, _, _ in tasks:
        for j in range(samples):
            p, n = [index[i,j,s] for s in ('positive','negative')]
            if (all(r['finished'] and r['tokens'] and (r['coherence'] or 0) >= 50 and r['sentiment'] is not None for r in (p,n))
                and p['sentiment'] > 50 > n['sentiment']):
                pairs.append([p,n])
    store('accepted.json', pairs)
    print('Held-out pairs:', len(pairs), 'of', len(tasks)*samples, flush=True)
    if not pairs:
        raise RuntimeError('No accepted held-out sentiment pairs')
    records = likelihood_score.remote(pairs, blob)
    store('records.json', records)
    summary = summarize_likelihood(records)
    store('summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
