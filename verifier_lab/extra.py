from prepare import *
for ds in ('train','test','dev','natlang'):
 for x in json.load(open('data/'+ds+'.json')):
  seen.add(tuple(sorted(x['text'])))
for split in ['train','dev']:
 d=pw('nl',split)
 pathlib.Path(f'data/nl{split}.json').write_text(json.dumps(d))
