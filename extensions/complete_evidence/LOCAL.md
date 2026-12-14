# Local experiments

I used Windows 11, Python 3.13 and an RTX 3080 Ti. Retrieval runs on the CPU. For QA, use an NVIDIA driver compatible with CUDA 12.4. Allow about 10 GB for the local setup, plus space for additional datasets and cached answers.

## 1. Install and test

Run PowerShell from the repository root on `extension/local-experiments`. The [local requirements](requirements.txt) pin the four Python packages. The root requirements belong to the upstream project.

```powershell
$ext = "extensions/complete_evidence"
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r "$ext/requirements.txt"
& $py -m unittest discover -s $ext
```

## 2. Build the rankings

```powershell
& $py "$ext/local_setup.py"
& $py "$ext/local_embed.py"
& $py "$ext/connectivity.py"
```

Setup downloads and verifies BGE-small-en-v1.5, Llama 3.1 8B Instruct Q5_K_M and llama.cpp b13171. The MuSiQue graph uses the authors’ saved Llama extractions in `outputs/musique/`. Keep those files. The script writes the rankings and retrieval scores to `.unity/local/`.

## 3. Answer questions

Leave this server running in a second PowerShell window at the repository root.

```powershell
.\.unity\local\runtime\llama-server.exe -m .unity/local/llama-q5.gguf -ngl 99 -c 16384 -np 1 --host 127.0.0.1 --port 18592 --alias llama31-8b-q5km --no-webui
```

Once the server is listening, return to the first window.

```powershell
& $py "$ext/local_qa.py" --size 1000
& $py "$ext/local_report.py"
```

Use `--size 100` for a pilot. Check `.unity/local/qa-1000-results.csv` for the full run. The optional NV-Embed comparison needs the original Unity predictions, which are outside Git.

## Run notes

- LV-Eval exceeded the 4,096-token limit with three parallel slots. The command above gives one request the full context.
- Repeating a run reuses answers by prompt hash. Use a fresh cache if you change model weights. Keep the server alias and port consistent with `local_qa.py`.
- If the embedding order check fails, rerun embedding and ranking in that order. Passage indices must match the corpus.

[Full seven-dataset run and sensitivity tests](local_results/SENSITIVITY.md) · [MuSiQue results](local_results/RESULTS.md)
