import concurrent.futures, csv, json, pathlib, subprocess, urllib.error, urllib.request
root = pathlib.Path.home() / 'hanoi-vertex-run'
model = 'deepseek-ai/deepseek-v4.1-flash-1017-maas'
url = 'https://aiplatform.googleapis.com/v1/projects/tower-of-hanoi-replication/locations/global/endpoints/openapi/chat/completions'
trials = [(n,t,f'prompts/n{n:02d}.txt',f'responses/n{n:02d}_t{t:02d}.txt') for n in (3,5,6) for t in (1,2,3)]
with (root/'trials.csv').open('w', newline='') as f:
    w = csv.writer(f); w.writerow(['disks','trial','prompt_file','response_file']); w.writerows(trials)
for n in (3,5,6):
    disks=list(range(n,0,-1))
    (root/f'prompts/n{n:02d}.txt').write_text(f'''Solve this Tower of Hanoi puzzle. The pegs are numbered 0, 1, and 2.
Disk 1 is the smallest. Each stack is listed from bottom to top.
Move one disk at a time. You may move only the top disk of a peg.
Never put a larger disk on a smaller disk.

Example: For [[1], [], []] to [[], [], [1]], the solution is
moves = [[1, 0, 2]]
Each move is [disk, source peg, destination peg].

Initial configuration: {[disks, [], []]}
Goal configuration: {[[], [], disks]}

Return the full list as moves = [[disk, source, destination], ...].
Use integer disk and peg numbers, and include every move explicitly.
''')
(root/'local_config.json').write_text(json.dumps(dict(model=model, temperature=.6, generation_cap=12288, trials=9, disk_counts=[3,5,6], seed='API default'), indent=2))
def run(row):
    n,t,prompt,output=row
    out=root/output
    if out.exists():
        return
    token=subprocess.check_output(['gcloud','auth','print-access-token'],text=True).strip()
    body=dict(model=model,max_tokens=12288,temperature=.6,messages=[dict(role='user',content=(root/prompt).read_text())])
    req=urllib.request.Request(url,json.dumps(body).encode(),{'Authorization':'Bearer '+token,'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=450) as resp:
            payload=json.load(resp)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'Vertex HTTP {e.code}: {e.read(1000).decode(errors="replace")}') from None
    choice=payload['choices'][0]
    out.with_suffix('.json').write_text(json.dumps(payload,indent=2)+'\n')
    out.write_text(choice['message'].get('content') or '')
    print(f'Saved {n} disks, sample {t}: {choice.get("finish_reason")}; tokens {payload.get("usage",{}).get("completion_tokens")}',flush=True)
run(trials[0])
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(run,trials[1:]))
print('ALL_NINE_FINISHED',flush=True)
