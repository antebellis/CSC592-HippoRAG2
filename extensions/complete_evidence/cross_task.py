"""Paired local transfer tests on the paper's sampled corpora."""
import argparse
from cross_fetch import ROOT
from local_embed import DATA, encode, read

SETS = ('popqa', 'nq_rear', 'narrativeqa_dev_10_doc', '2wikimultihopqa', 'hotpotqa', 'lveval')


def inputs(name):
    folder = DATA if (DATA / (name + '.json')).exists() else ROOT
    docs = read(folder / (name + '_corpus.json'))
    questions = read(folder / (name + '.json'))
    return [p['title'] + '\n' + p['text'] for p in docs], questions


def embed(name, gpu=False):
    docs, qs = inputs(name)
    target = ROOT / (name + '.npz')
    if not target.exists():
        encode(docs, [q['question'] for q in qs], target, gpu)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    for name in args.names or SETS:
        print(name, flush=True)
        embed(name, args.gpu)
