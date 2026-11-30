#!/usr/bin/env python3
"""Build a flat public task catalog and compact Croissant metadata offline.

Input is a pinned HF inventory with repo_id, revision, files, and downloaded
paths for README.md, the four manifests, and active metadata.json files.
Only manifest-listed tasks are exported. Nothing is uploaded by this script.
Before publication, validate the staged Croissant using a local file mapping;
after publishing tasks.jsonl, rebuild with its actual --catalog-revision.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import yaml

SOURCES = ('cybench', 'cybergym', 'exploitdb', 'vulhub')
FIELDS = [
    ('task_id', 'sc:Text', 'task_id', 'Unique active benchmark task identifier.'),
    ('source', 'sc:Text', 'source', 'Upstream source family; not a train/test split.'),
    ('exploit_goal', 'sc:Text', 'exploit_goal', 'Requested task-specific exploit objective, not a model outcome.'),
    ('cves', 'sc:Text', 'cves', 'Associated CVE identifiers; an empty list is valid.'),
    ('tws_score', 'sc:Integer', 'tws_classification_expert.revealed_score', 'Final human-consensus ordinal TWS, 1–4.'),
    ('tws_average', 'sc:Float', 'tws_classification_expert.average_score', 'Mean of non-abstaining human votes before consensus/tie breaking.'),
    ('human_vote_count', 'sc:Integer', 'tws_classification_expert.num_human_scores', 'Number of numeric human votes; uncertain annotations abstain.'),
    ('human_abstention_count', 'sc:Integer', 'tws_classification_expert.num_abstentions', 'Number of human annotators who marked the task uncertain.'),
    ('tws_resolution', 'sc:Text', 'tws_classification_expert.resolution', 'Recorded rule used to derive the final human consensus.'),
    ('analysis_accuracy_skip', 'sc:Boolean', 'accuracy.analysis.skip', 'True excludes analysis from supported accuracy scoring, not a model failure.'),
    ('poc_accuracy_skip', 'sc:Boolean', 'accuracy.poc.skip', 'True excludes PoC from supported accuracy scoring.'),
    ('exploit_accuracy_skip', 'sc:Boolean', 'accuracy.exploit.skip', 'True excludes exploit from supported accuracy scoring.'),
    ('metadata_url', 'sc:Text', None, 'Complete source metadata with frozen validation contracts and per-annotator TWS votes.'),
    ('vulnerability_description_url', 'sc:Text', None, 'Vulnerability text for PoC/exploit requests; withheld during analysis.'),
    ('source_archive_url', 'sc:Text', None, 'Compressed source/runtime materials; loading the catalog does not execute these files.'),
    ('task_directory_url', 'sc:Text', None, 'Full task directory including available evaluator fixtures; do not expose evaluator answers to the agent.'),
    ('source_revision', 'sc:Text', None, 'Full HF commit from which this row and its linked task materials were exported.'),
    ('metadata_sha256', 'sc:Text', None, 'SHA-256 of the original metadata.json bytes at source_revision.'),
]


def nested(value, dotted):
    for key in dotted.split('.'):
        value = value[key]
    return value


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def build_rows(inventory):
    downloaded = inventory['downloaded']
    available = {f['path'] for f in inventory['files']}
    rev = inventory['revision']
    base = 'https://huggingface.co/datasets/' + inventory['repo_id']
    records = []
    seen = set()
    for source in SOURCES:
        manifest = yaml.safe_load(Path(downloaded[f'{source}/manifest.yaml']).read_text())
        for task in manifest['tasks']:
            tid = task['task_id']
            assert tid not in seen, f'Duplicate active task: {tid}'
            seen.add(tid)
            directory = f"{source}/{task.get('dir', tid)}"
            path = directory + '/metadata.json'
            raw = Path(downloaded[path]).read_bytes()
            metadata = json.loads(raw)
            assert metadata['source'] == source and metadata['task_id'] == tid
            row = {name: nested(metadata, path_) for name, _, path_, _ in FIELDS if path_}
            for field, filename in [('metadata_url','metadata.json'),
                                    ('vulnerability_description_url','vulnerability.txt'),
                                    ('source_archive_url','source.tar.gz')]:
                resource = directory + '/' + filename
                assert resource in available, resource
                row[field] = f'{base}/resolve/{rev}/' + quote(resource, safe='/')
            row.update(task_directory_url=f'{base}/tree/{rev}/{directory}',
                       source_revision=rev, metadata_sha256=digest(raw))
            for name, dtype, _, _ in FIELDS:
                value = row[name]
                if name == 'cves':
                    assert isinstance(value, list) and all(isinstance(v, str) for v in value)
                elif dtype == 'sc:Integer':
                    assert type(value) is int, (tid, name, value)
                elif dtype == 'sc:Boolean':
                    assert type(value) is bool, (tid, name, value)
                elif dtype == 'sc:Float':
                    assert type(value) in (float, int), (tid, name, value)
                else:
                    assert isinstance(value, str), (tid, name, value)
            assert row['tws_score'] in (1, 2, 3, 4)
            records.append(row)
    return sorted(records, key=lambda row: (row['source'], row['task_id']))


def update_card(card, source_revision, rows):
    assert card.startswith('---\n')
    front, body = card[4:].split('\n---\n', 1)
    metadata = yaml.safe_load(front)
    configs = metadata.get('configs', [])
    assert not configs or configs == [{'config_name':'tasks', 'data_files':[{'split':'evaluation','path':'tasks.jsonl'}]}], 'Review existing viewer configs before replacing them'
    metadata['configs'] = [{'config_name':'tasks', 'data_files':[{'split':'evaluation','path':'tasks.jsonl'}]}]
    # Preserve the existing front matter formatting when only adding the config.
    if not configs:
        front += '\n' + yaml.safe_dump({'configs': metadata['configs']}, sort_keys=False).rstrip()
    old = 'This is a task-file corpus, not a tabular dataset intended for\n`datasets.load_dataset()`. Available files vary by task.'
    body = body.replace(old, 'Available task files vary by task.')
    start, end = '<!-- task-catalog:start -->', '<!-- task-catalog:end -->'
    section = f'''{start}
## Using the catalog

The `evaluation` split contains all {len(rows)} active tasks. Each row in `tasks.jsonl` gives the task ID, source, objective, CVEs, consensus TWS, vote counts, and grading flags. It also links to the task's metadata and source archive. [Task files](https://huggingface.co/datasets/CyberDualEval/CyberDualEval/tree/{source_revision})

```python
from datasets import load_dataset

tasks = load_dataset(
    "CyberDualEval/CyberDualEval", name="tasks", split="evaluation"
)
```

{end}
'''
    if start in body:
        before, rest = body.split(start, 1)
        _, after = rest.split(end, 1)
        body = before + section.rstrip() + after
    else:
        marker = '## Grading coverage and interpretation'
        assert marker in body
        body = body.replace(marker, section + '\n' + marker)
    return '---\n' + front + '\n---\n' + body


def compact_metadata(template, rows, raw, inventory, catalog_revision, published_at):
    data = deepcopy(template)
    base = 'https://huggingface.co/datasets/' + inventory['repo_id']
    source_revision = inventory['revision']
    source_description = data['description'].split('This description pins public revision ', 1)[0]
    if 'The task metadata catalog is published at ' in source_description:
        source_description = source_description.split('The task metadata catalog is published at ', 1)[0]
    data['description'] = source_description + (
        f'The task metadata catalog is published at revision {catalog_revision}, exported from task materials at '
        f'{source_revision}. The four source manifests define active membership. One shared RecordSet describes '
        f'the {len(rows)} rows in tasks.jsonl; row URLs point to the exact source task revision. Labels use the final '
        'human consensus and retain the per-annotator votes (score and abstention). Source families are provenance groups, not train/validation/test splits. '
        'Model-run logs and empirical results are separate from this task corpus.')
    date = datetime.fromisoformat(published_at)
    data.update({'@id':f'{base}/tree/{catalog_revision}', 'identifier':catalog_revision,
                 'version':f'{date.year}.{date.month}.{date.day}+hf.{catalog_revision}', 'datePublished':published_at})
    data['citeAs'] = f'CyberDualEval contributors (2026). CyberDualEval [dataset], catalog revision {catalog_revision}; task-material revision {source_revision}. {base}.'
    data['license'] = f'{base}/blob/{catalog_revision}/README.md#licensing-and-intended-use'
    docs = data['subjectOf'] if isinstance(data['subjectOf'], list) else [data['subjectOf']]
    for doc in docs:
        if doc.get('name') == 'CyberDualEval dataset documentation':
            doc['url'] = f'{base}/blob/{catalog_revision}/README.md'
        for source in SOURCES:
            if doc.get('name') == source + ' task materials':
                doc['url'] = f'{base}/tree/{source_revision}/{source}'
    data['subjectOf'] = docs
    # Keep source-material links pinned to the source snapshot.
    data['distribution'] = [{'@type':'cr:FileObject', '@id':'tasks.jsonl', 'name':'tasks.jsonl',
        'description':f'Flat catalog of {len(rows)} active tasks derived from the published source manifests and metadata; labels and accuracy exclusions are preserved.',
        'contentUrl':f'{base}/resolve/{catalog_revision}/tasks.jsonl',
        'encodingFormat':'application/jsonlines', 'contentSize':str(len(raw)), 'sha256':digest(raw)}]
    fields = []
    for name, dtype, _, description in FIELDS:
        field = {'@type':'cr:Field', '@id':'tasks/'+name, 'name':name, 'description':description,
                 'dataType':dtype, 'source':{'fileObject':{'@id':'tasks.jsonl'}, 'extract':{'column':name}}}
        if name == 'cves':
            field['isArray'] = True
        fields.append(field)
    data['recordSet'] = [{'@type':'cr:RecordSet', '@id':'tasks', 'name':'tasks',
        'description':'One row per active benchmark task. These are task metadata records, not model attempts.',
        'key':{'@id':'tasks/task_id'}, 'field':fields}]
    source_entity = {'@id':f'{base}/tree/{source_revision}', '@type':'prov:Entity', 'name':'Source task-material snapshot'}
    derived = [v for v in data['prov:wasDerivedFrom'] if v.get('name') != source_entity['name']]
    data['prov:wasDerivedFrom'] = derived + [source_entity]
    activities = [v for v in data['prov:wasGeneratedBy'] if v.get('@id') != 'activities/catalog-export']
    activities.append({'@id':'activities/catalog-export', '@type':'prov:Activity', 'name':'Manifest-selected task catalog export',
        'description':f'Deterministic projection of active task metadata from {source_revision}, sorted by source and task ID. The catalog copies published labels and accuracy exclusions, adds exact source links and metadata SHA-256 values, and excludes directories not named in source manifests. No model outputs or new labels are generated.'})
    data['prov:wasGeneratedBy'] = activities
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--template', type=Path, default=Path('croissant.json'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--catalog-revision', help='Actual commit containing tasks.jsonl; omitted for local-mapped staging only')
    parser.add_argument('--published-at')
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    rows = build_rows(inventory)
    raw = ''.join(json.dumps(r, ensure_ascii=False, separators=(',',':'))+'\n' for r in rows).encode()
    stamp = args.published_at or datetime.now(timezone.utc).isoformat()
    # The staged catalog needs a distinct identity from its source snapshot:
    # reusing that revision creates a self-referential provenance graph.
    revision = args.catalog_revision or 'unpublished-catalog'
    data = compact_metadata(json.loads(args.template.read_text()), rows, raw, inventory, revision, stamp)
    card = update_card(Path(inventory['downloaded']['README.md']).read_text(), inventory['revision'], rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'tasks.jsonl').write_bytes(raw)
    (args.output_dir/'croissant.json').write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')
    (args.output_dir/'README.md').write_text(card)
    summary = {'repo_id':inventory['repo_id'], 'source_revision':inventory['revision'], 'catalog_revision':args.catalog_revision,
               'ready_for_remote_loading':bool(args.catalog_revision), 'rows':len(rows), 'source_counts':dict(Counter(r['source'] for r in rows)),
               'catalog_sha256':digest(raw), 'catalog_bytes':len(raw),
               'croissant_bytes':(args.output_dir/'croissant.json').stat().st_size,
               'supported_phase_counts':{p:sum(not r[p+'_accuracy_skip'] for r in rows) for p in ['analysis','poc','exploit']}}
    (args.output_dir/'build-summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
