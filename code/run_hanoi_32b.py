import concurrent.futures, hashlib, json, pathlib, time, urllib.parse, urllib.request

def stage(checkpoint, revision):
    base = 'https://huggingface.co/api/models/' + checkpoint + '/revision/' + revision + '?blobs=true'
    with urllib.request.urlopen(base, timeout=45) as response:
        files = json.load(response)['siblings']
    local = pathlib.Path('/scratch/checkpoint')
    local.mkdir(exist_ok=True)
    needed = { 'config.json', 'generation_config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json' }
    selected = [f for f in files if f['rfilename'] in needed or f['rfilename'].endswith('.safetensors')]
    assert {f['rfilename'] for f in selected if not f['rfilename'].endswith('.safetensors')} == needed
    assert len(selected) == 13

    def transfer(item):
        name, size = item['rfilename'], item['size']
        hfile = f'https://huggingface.co/{checkpoint}/resolve/{revision}/{name}'
        query = urllib.parse.urlencode(dict(Revision='master', FilePath=name))
        mirror = f'https://www.modelscope.cn/api/v1/models/{checkpoint}/repo?{query}'
        expected = item.get('lfs', {}).get('sha256') or item['blobId']
        solid = bool(item.get('lfs', {}).get('sha256'))
        output = local / name
        partial = output.with_suffix(output.suffix + '.part')
        error = None
        for url in ([mirror,hfile,mirror] if solid else [hfile,mirror,hfile]):
            digest = hashlib.sha256() if solid else hashlib.sha1(f'blob {size}\0'.encode())
            try:
                with urllib.request.urlopen(url, timeout=90) as src, partial.open('wb') as dst:
                    if src.headers.get('Content-Type','').startswith('text/html'):
                        raise ValueError('Unexpected HTML when fetching a model file')
                    count = 0
                    while data := src.read(4*1024*1024):
                        count += len(data)
                        if count > size:
                            raise ValueError('Artifact larger than pinned manifest')
                        digest.update(data)
                        dst.write(data)
                    if count != size or digest.hexdigest() != expected:
                        raise ValueError('Pinned model file size or checksum mismatch')
                partial.replace(output)
                print('HANOI_FILE_VERIFIED', name, count, flush=True)
                return
            except (OSError, ValueError) as exc:
                error = exc
                time.sleep(3)
        raise RuntimeError(f'Could not verify {name}: {error}')

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(transfer, selected))
    print('HANOI_CHECKPOINT_COMPLETE', flush=True)
    return str(local)

import base64, gzip, json, urllib.request
import torch, vllm
from vllm import LLM, SamplingParams

source = 'https://raw.githubusercontent.com/ascarola17/tower-of-hanoi-figure6/ca7f17d85764cbbfd4c26d2320701354b572c9bb/data/hosted-apple-prompt/prompts/'

def read(name):
    with urllib.request.urlopen(source + name, timeout=30) as handle:
        return handle.read().decode('utf-8').rstrip('\n')

def emit(name, data):
    payload = base64.b64encode(gzip.compress(json.dumps(data, ensure_ascii=False).encode())).decode()
    for index, offset in enumerate(range(0, len(payload), 3500)):
        print(f'HANOIDATA|{name}|{index:03}|{payload[offset:offset+3500]}', flush=True)

checkpoint = 'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B'
system = read('system.txt')
users = {n: read(f'n{n:02d}.txt') for n in (3, 5, 6)}
revision = "711ad2ea6aa40cfca18895e8aca02ab92df1a746"
weights = stage(checkpoint, revision)
print('HANOI_LOADING ' + revision, flush=True)
model = LLM(model=weights, tokenizer=weights, dtype='bfloat16', max_model_len=65024,
            max_num_seqs=3, gpu_memory_utilization=.95, enforce_eager=True, disable_log_stats=True)
tokenizer = model.get_tokenizer()
emit('settings', dict(checkpoint=checkpoint, revision=revision, dtype='bfloat16', quantization=None,
     hardware=torch.cuda.get_device_name(0), vllm_version=vllm.__version__, temperature=1.0, top_p=1.0,
     generation_cap=64000, max_model_len=65024, sizes=[3,5,6], trials_per_size=3, prompt_source=source))
for n, user in users.items():
    rendered = tokenizer.apply_chat_template([{'role':'system','content':system},{'role':'user','content':user}],
                                             tokenize=False, add_generation_prompt=True)
    if system not in rendered or user not in rendered:
        raise RuntimeError('Model chat template dropped one of the published prompt roles.')
    seeds = [202612010 + n*10 + t for t in (1,2,3)]
    inputs = [{'prompt_token_ids':tokenizer.encode(rendered, add_special_tokens=False)} for _ in seeds]
    outputs = model.generate(inputs, [SamplingParams(temperature=1., top_p=1., max_tokens=64000, seed=s)
                                      for s in seeds], use_tqdm=False)
    for t, (result, seed) in enumerate(zip(outputs, seeds), 1):
        answer = result.outputs[0]
        emit(f'n{n:02d}_t{t:02d}', dict(disks=n,trial=t,seed=seed,finish_reason=answer.finish_reason,
             prompt_tokens=len(result.prompt_token_ids), completion_tokens=len(answer.token_ids), text=answer.text))
        print(f'HANOI_TRIAL {n}/{t} {answer.finish_reason} {len(answer.token_ids)}', flush=True)
print('HANOI_ALL_NINE', flush=True)
