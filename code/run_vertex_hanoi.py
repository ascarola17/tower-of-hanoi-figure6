"""Run and score the nine matched Hanoi trials via a managed Vertex endpoint."""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hanoi import score


MODEL = 'deepseek-ai/deepseek-v4.1-flash-1017-maas'
CAP = 12_288
TEMPERATURE = 0.6
DISKS = (3, 5, 6)


def request_trial(url, token, prompt):
    body = {
        'model': MODEL, 'max_tokens': CAP, 'temperature': TEMPERATURE,
        'messages': [{'role': 'user', 'content': prompt}],
    }
    req = Request(url, json.dumps(body).encode(), {
        'Authorization': f'Bearer {token}', 'Content-Type': 'application/json',
    })
    try:
        with urlopen(req, timeout=600) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f'Vertex returned {error.code}: {error.read(1600).decode(errors="replace")}') from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--project', default='tower-of-hanoi-replication')
    args = parser.parse_args()
    run = args.destination
    (run / 'prompts').mkdir(parents=True, exist_ok=True)
    (run / 'responses').mkdir(exist_ok=True)
    with (args.baseline / 'trials.csv').open(encoding='utf-8-sig', newline='') as source:
        trials = [row for row in csv.DictReader(source) if int(row['disks']) in DISKS]
    assert [(int(r['disks']), int(r['trial'])) for r in trials] == [(n, t) for n in DISKS for t in (1, 2, 3)]
    for row in trials:
        name = row['prompt_file']
        (run / name).write_bytes((args.baseline / name).read_bytes())
    with (run / 'trials.csv').open('w', encoding='utf-8', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=trials[0].keys())
        writer.writeheader()
        writer.writerows(trials)
    config = {'model': MODEL, 'provider': 'Google Cloud Model Garden', 'location': 'global',
              'temperature': TEMPERATURE, 'generation_cap': CAP, 'trials': len(trials),
              'disk_counts': DISKS, 'seed': 'managed API default'}
    (run / 'local_config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    url = (f'https://aiplatform.googleapis.com/v1/projects/{args.project}/locations/global/'
           'endpoints/openapi/chat/completions')
    for row in trials:
        out = run / row['response_file']
        if out.exists():
            continue
        token = subprocess.check_output(['gcloud', 'auth', 'print-access-token'], text=True).strip()
        response = request_trial(url, token, (run / row['prompt_file']).read_text(encoding='utf-8'))
        choice = response['choices'][0]
        out.with_suffix('.json').write_text(json.dumps(response, indent=2) + '\n', encoding='utf-8')
        out.write_text(choice['message'].get('content') or '', encoding='utf-8')
        print(f'{out.stem}: {choice["finish_reason"]}', flush=True)
        score(run)


if __name__ == '__main__':
    main()
