"""Cache only the missing public paper datasets outside version control."""
import concurrent.futures
from urllib.request import urlopen
from local_embed import OUT, read

ROOT = OUT / 'cross'
URL = 'https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/5ec05b38deecc3318bb432c69865959c56058990/'


def fetch(name):
    path = ROOT / name
    if not path.exists():
        for attempt in range(3):
            try:
                tmp = path.with_suffix('.part')
                with urlopen(URL + name, timeout=100) as response:
                    tmp.write_bytes(response.read())
                if not isinstance(read(tmp), list):
                    raise ValueError(name)
                tmp.replace(path)
                break
            except Exception as exc:
                print(name, exc, flush=True)
    print(name, path.stat().st_size, flush=True)


if __name__ == '__main__':
    ROOT.mkdir(exist_ok=True, parents=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, [name + suffix + '.json'
                             for name in ('popqa', 'nq_rear', 'narrativeqa_dev_10_doc', 'lveval')
                             for suffix in ('', '_corpus')]))
