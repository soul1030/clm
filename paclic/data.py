"""Pinned sources, shared BPE vocabulary, 4 paired WebNLG corpora, MMLU."""
import hashlib
import json
import random
import shutil
import sys
import urllib.request
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'iroha'))
from text_cleaner import clean_text

SOURCES = json.loads((HERE / 'sources.json').read_text())
TAGS = ["<subj>", "</subj>", "<pred>", "</pred>", "<obj>", "</obj>",
        "<text>", "</text>", "<triples>", "</triples>"]
# Separator of RDF Multi and end of a question. WikiText-2 alone may leave them out of the vocabulary.
SYMBOLS = ["|", "?"]
SHUFFLE_SEED = 42
DOMAINS = {"high_school_geography": "in", "global_facts": "in",
           "formal_logic": "out", "astronomy": "out"}
CATEGORIES = {"airport", "city", "building", "monument"}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()

def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)

def get(cache, name):
    spec = SOURCES[name]
    out = cache / (name + '.parquet')
    if out.exists():
        if sha(out) != spec['sha256']:
            raise ValueError(f"Checksum mismatch: {out}")
        return out
    tmp = out.with_suffix('.part')
    errors = []
    for rev in [spec['revision'], 'main']:
        url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{rev}/{spec['path']}"
        try:
            print('Downloading', name, flush=True)
            with urllib.request.urlopen(url, timeout=180) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f)
            if sha(tmp) != spec['sha256']:
                raise ValueError('unexpected SHA-256')
            tmp.replace(out)
            return out
        except (OSError, ValueError) as e:
            errors.append(str(e))
    raise RuntimeError(f"{name} failed. Place verified file at {out}. {errors}")

def wiki_rows(paths, limit=None):
    n = 0
    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(4096, columns=['text']):
            for s in batch.column(0).to_pylist():
                s = clean_text(s or '')
                if s:
                    yield s
                    n += 1
                    if limit and n >= limit:
                        return

def formats(triples, refs):
    # One record per WebNLG entry. Keep the full graph when a text describes several facts.
    triples = [[part.strip().strip('"').replace('_',' ') for part in t.split(' | ')] for t in triples]
    tagged = ' '.join(f'<subj> {s} </subj> <pred> {p} </pred> <obj> {o} </obj>' for s,p,o in triples)
    pipes = ' ; '.join(' | '.join(t) for t in triples)
    first, all_text = refs[0], ' '.join(refs)
    return {'A1': first, 'A2': all_text, 'B': f'{tagged} <text> {first} </text>',
            'B2': f'<triples> {pipes} </triples> <text> {all_text} </text>'}

def web(path):
    rows = []
    stats = dict(entries=0, triple_occurrences=0, references=0)
    graphs = set()
    for rec in pq.read_table(path).to_pylist():
        if rec['category'].lower() not in CATEGORIES:
            continue
        triples = rec['modified_triple_sets']['mtriple_set'][0]
        refs = [' '.join(t.split()) for t in rec['lex']['text'] if t and t.strip()]
        if not triples or not refs:
            raise ValueError('Empty WebNLG graph or reference')
        graphs.add(tuple(sorted(triples)))
        stats['entries'] += 1
        stats['triple_occurrences'] += len(triples)
        stats['references'] += len(refs)
        rows.append(formats(triples,refs))
    stats['unique_graphs'] = len(graphs)
    # The source lists entries about one subject together. Shuffle once, as the original
    # prepare_finetune_data.py does, and keep the same order in all four formats.
    random.Random(SHUFFLE_SEED).shuffle(rows)
    return {key: [row[key] for row in rows] for key in ['A1','A2','B','B2']}, stats, graphs

def encode(sp, lines, path):
    batch = []
    def write():
        arr = sp.encode(batch, out_type=int, add_eos=True, num_threads=4)
        np.fromiter((n for row in arr for n in row), dtype="<u2").tofile(f)
        batch.clear()
    with path.open('wb') as f:
        for line in lines:
            batch.append(line)
            if len(batch) == 2048:
                write()
        if batch:
            write()
    return path.stat().st_size // 2

def pipeline():
    return {name: sha(HERE/name) for name in ['data.py','iroha/text_cleaner.py']}

def verify(output, pilot):
    meta = json.loads((output/'manifest.json').read_text())
    if meta['pilot'] != pilot or meta['pipeline'] != pipeline() or meta['sources'] != sha(HERE/'sources.json'):
        raise ValueError('Different data pipeline or profile. Use a new data directory.')
    for k, expected in meta['files'].items():
        if sha(output/k) != expected:
            raise ValueError('Changed input: '+k)
    return meta

def prepare(output, cache, pilot=False):
    if (output/'manifest.json').exists():
        return verify(output,pilot)
    output.mkdir(exist_ok=True,parents=True)
    cache.mkdir(exist_ok=True,parents=True)
    src = {k:get(cache,k) for k in SOURCES if not (pilot and k == 'wiki103-train-1')}
    meta = dict(pilot=pilot,pipeline=pipeline(),sources=sha(HERE/'sources.json'),
                counts={},web={},mmlu={}, files={})
    tok = output/'shared.model'
    # In-memory model writer prevents different absolute paths from changing the identity.
    with tok.open("wb") as w:
        spm.SentencePieceTrainer.train(sentence_iterator=wiki_rows([src['wiki2-train-0']]),
             model_writer=w, vocab_size=8000, model_type='bpe', num_threads=1, pad_id=0, unk_id=1,
             bos_id=2, eos_id=3, user_defined_symbols=TAGS+SYMBOLS, character_coverage=0.9995,
             shuffle_input_sentence=False, minloglevel=2)
    sp = spm.SentencePieceProcessor(model_file=str(tok))
    if (len(sp), sp.eos_id(), sp.pad_id()) != (8000,3,0):
        raise ValueError('Tokenizer ID mismatch')
    if any(sp.unk_id() in sp.encode(c) for c in SYMBOLS):
        raise ValueError('Separator or question mark is unknown to the tokenizer')
    for key in ['wiki2','wiki103']:
        for split in ['train','validation']:
            name = key+'-'+split
            files = [src[k] for k in sorted(src) if k.startswith(name+'-')]
            print('Encoding', name, flush=True)
            meta['counts'][name] = encode(sp,wiki_rows(files, 1024 if pilot else None),output/(name+'.bin'))
    seen = set()
    for split in ('train','dev'):
        lines, stats, graphs = web(src['web-'+split])
        if split=='dev':
            stats['graph_overlap_train']=len(graphs & seen)
        seen.update(graphs)
        meta['web'][split] = stats
        for fmt, texts in lines.items():
            name=fmt+'-'+split
            meta['counts'][name] = encode(sp,texts,output/(name+'.bin'))
    with (output/'questions.jsonl').open('w',encoding='utf8') as f:
        for subset, domain in DOMAINS.items():
            rows=pq.read_table(src[subset]).to_pylist()
            meta['mmlu'][subset]=len(rows)
            for i,r in enumerate(rows):
                assert len(r['choices'])==4 and r['answer'] in range(4)
                f.write(json.dumps(dict(id=f'{subset}-{i}',domain=domain,
                    q=r['question'].replace('\n',' ').strip(), options=r['choices'], answer=r['answer']))+'\n')
    if list(meta['mmlu'].values()) != [198,100,126,152]:
        raise ValueError('Unexpected MMLU split')
    for name in ['shared.model','questions.jsonl']+[k+'.bin' for k in meta['counts']]:
        meta['files'][name] = sha(output/name)
    dump(output/'manifest.json',meta)
    print(json.dumps(meta['web']),meta['mmlu'])
    return meta

if __name__ == '__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]),'--pilot' in sys.argv)
