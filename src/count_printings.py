import csv
from collections import defaultdict

def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

cards = read("data/cards.csv")
labels = read("test/labels.csv")
oracle = {c["scryfall_id"]: c["oracle_id"] for c in cards}
printings = defaultdict(set)
for c in cards:
    printings[c["oracle_id"]].add((c["set"], c["collector_number"]))

multi = [r for r in labels if len(printings[oracle[r["scryfall_id"]]]) > 1]
print(f"{len(multi)} of {len(labels)} photos show a card with 2+ printings")
for r in multi:
    print(r["photo"], "|", r["name"], "|", len(printings[oracle[r["scryfall_id"]]]), "printings")