import json
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import pandas as pd

# CHECK 1: Join validation
records = []
with open('data/marc_gold_standard.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

df = pd.read_csv('data/marc_gold_standard_review.csv', encoding='utf-8')
jsonl_ids = set(int(r['trace_id']) for r in records)
csv_ids   = set(int(x) for x in df['trace_id'].dropna())
matched   = jsonl_ids & csv_ids

print("CHECK 1 — Join validation")
print(f"  JSONL traces : {len(records)}")
print(f"  CSV rows     : {len(df)}")
print(f"  Matched IDs  : {len(matched)}")
print(f"  Unmatched    : {len(jsonl_ids - csv_ids)} JSONL only, {len(csv_ids - jsonl_ids)} CSV only")
print()

# CHECK 2: First trace inspection
r0  = records[0]
tid0 = int(r0['trace_id'])
row0 = df[df['trace_id'] == tid0].iloc[0]
print(f"CHECK 2 — First trace (trace_id={tid0})")
print(f"  mas_name     : {r0['mas_name']}")
print(f"  stratify_grp : {r0.get('stratify_group','N/A')}")
print(f"  char_length  : {r0['char_length']}")
print(f"  CSV label    : {repr(row0['human_verified_label'])}")
print(f"  CSV onset    : {repr(row0['human_onset_turn_t'])}")
print(f"  CSV notes    : {repr(row0['human_notes'])}")
print()

# CHECK 3: author_annotate.py import check
print("CHECK 3 — author_annotate.py import")
try:
    import ast
    with open('author_annotate.py', 'r', encoding='utf-8') as f:
        source = f.read()
    ast.parse(source)
    print("  ✓ author_annotate.py parses without syntax errors")
except SyntaxError as e:
    print(f"  ✗ SYNTAX ERROR: {e}")
except Exception as e:
    print(f"  ✗ ERROR: {e}")
print()

# CHECK 4: peer_annotate.py import check
print("CHECK 4 — peer_annotate.py import")
try:
    with open('peer_annotate.py', 'r', encoding='utf-8') as f:
        source = f.read()
    ast.parse(source)
    print("  ✓ peer_annotate.py parses without syntax errors")
except SyntaxError as e:
    print(f"  ✗ SYNTAX ERROR: {e}")
except Exception as e:
    print(f"  ✗ ERROR: {e}")
print()

# CHECK 5: export_peer_package.py import check
print("CHECK 5 — export_peer_package.py import")
try:
    with open('export_peer_package.py', 'r', encoding='utf-8') as f:
        source = f.read()
    ast.parse(source)
    print("  ✓ export_peer_package.py parses without syntax errors")
except SyntaxError as e:
    print(f"  ✗ SYNTAX ERROR: {e}")
except Exception as e:
    print(f"  ✗ ERROR: {e}")
