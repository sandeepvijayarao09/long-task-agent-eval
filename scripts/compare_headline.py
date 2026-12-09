"""Fail if a replayed report's headline numbers differ from the committed ones."""
import json
import sys

a = json.load(open(sys.argv[1]))["headline"]
b = json.load(open(sys.argv[2]))["headline"]
if a != b:
    print("headline mismatch\ncommitted:", json.dumps(a, indent=1), "\nreplayed:", json.dumps(b, indent=1))
    sys.exit(1)
print("replayed headline matches the committed report:", json.dumps(b))
