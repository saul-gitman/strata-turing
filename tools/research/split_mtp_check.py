#!/usr/bin/env python3
"""Before/after GPU check for the split engine's missing MTP update at the end of a reply.

Builds strata-split-2 from the fix commit and from its parent, then sends both the same requests over the
engine's own stdin/stdout protocol. It never stops other programs: if a GPU is busy, it exits.

  python3 split_mtp_check.py --native MODEL --mtp MTP_DIR --tokenizer tokenizer.json --cuda /usr/local/cuda-13.0

Engine settings (CUDA_VISIBLE_DEVICES, LD_LIBRARY_PATH, FNX_*) are taken from the shell and recorded in the report.
Needs: git, cmake, ninja, nvcc, pip install 'tokenizers<1'. Output: WORK/report.md, WORK/results.json, WORK/*.log
"""
import argparse, json, os, queue, subprocess, sys, threading, time
from pathlib import Path

QUESTIONS = [
    "Write a Python function that merges two sorted lists. Explain each step.",
    "Write a C++ ring buffer class with push, pop and size.",
    "Explain how a jet engine produces thrust, in numbered steps.",
    "Write a bash script that backs up a folder and keeps the last seven copies.",
]
FOLLOW = "Now write the same answer again with one more worked example, then list three mistakes to avoid."


class EngineError(Exception):
    pass


class Engine:
    def __init__(self, exe, a, log):
        cmd = [str(exe), "--serve", "--native", a.native, "--mtp", a.mtp,
               "--draft-vocab", a.draft_vocab or str(Path(a.mtp) / "draft_vocab.bin"),
               "--max-context", str(a.max_context), "--spec", str(a.spec), "--lookup", "0",
               "--conversation-cache-mib", "0", "--batch", "1"]
        self.cmd, self.log, self.timeout = cmd, open(log, "a"), a.timeout
        self.log.write("$ " + " ".join(cmd) + "\n")
        self.log.flush()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        try:
            while not self._line(a.load_timeout).startswith("READY"):
                pass
        except EngineError:
            self.close()
            raise

    def _read(self):
        for line in self.p.stdout:
            self.q.put(line.strip())
        self.q.put(None)

    def _line(self, timeout):
        try:
            s = self.q.get(timeout=timeout)
        except queue.Empty:
            raise EngineError(f"no output for {timeout} s")
        if s is None:
            raise EngineError(f"engine exited with code {self.p.wait()}")
        if s.startswith("ERR"):
            raise EngineError(s)
        return s

    def gen(self, ids, max_new):
        try:
            self.p.stdin.write(f"GEN {max_new} temperature=0 {','.join(map(str, ids))}\n")
            self.p.stdin.flush()
        except OSError as e:
            raise EngineError(f"engine is gone: {e}")
        toks = []
        while True:
            s = self._line(self.timeout).split()
            if s[:1] == ["T"]:
                toks.append(int(s[1]))
            elif s[:1] == ["DONE"]:
                return {"tokens": toks, "prompt_ms": float(s[3]), "decode_ms": float(s[4]), "finish": s[5],
                        "accepted": int(s[6]), "offered": int(s[7]), "reused": int(s[8])}

    def close(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
                self.p.wait(60)
            except (OSError, subprocess.TimeoutExpired):
                self.p.kill()   # our own child only
                self.p.wait()
        self.log.close()


def run_case(e, enc, case, question):
    """One first reply that ends in the way `case` names, then a warm follow-up and the same follow-up read cold."""
    ask = "Reply with only the word OK." if case == "eos" else question
    prompt = enc(f"<|im_start|>user\n{ask}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    ids = list(prompt)
    if case == "one_token_x16":      # each request ends after one token, so each leaves one cell behind
        for i in range(16):
            r = e.gen(ids, 1)
            if i and r["reused"] != len(ids) - 1:
                raise RuntimeError(f"expected {len(ids) - 1} reused tokens, got {r['reused']}")
            ids += r["tokens"]
            if r["finish"] == "stop":
                break
    else:
        r = e.gen(ids, 64 if case == "length_64" else 512)
        ids += r["tokens"]
        want = "stop" if case == "eos" else "length"
        if r["finish"] != want:
            return {"skipped": f"first reply ended with {r['finish']}, wanted {want}"}
    held = len(ids) - 1
    end = "" if r["finish"] == "stop" else "<|im_end|>"
    follow = ids + enc(f"{end}\n<|im_start|>user\n{FOLLOW}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    warm = e.gen(follow, 256)
    if warm["reused"] != held:
        raise RuntimeError(f"warm follow-up reused {warm['reused']} tokens, expected {held}: the test would prove nothing")
    e.gen(enc("Unrelated text that replaces the conversation."), 1)
    cold = e.gen(follow, 256)
    if cold["reused"] != 0:
        raise RuntimeError(f"cold control reused {cold['reused']} tokens, expected 0")
    return {"warm": warm, "cold": cold, "same_text": warm["tokens"] == cold["tokens"]}


def sh(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def out(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def build(a, name, sha):
    src, b = a.work / f"src-{name}", a.work / f"build-{name}"
    if not src.exists():
        sh(["git", "-C", a.repo, "worktree", "add", "--detach", src, sha])
    if out("git", "-C", str(src), "rev-parse", "HEAD") != sha or out("git", "-C", str(src), "status", "--porcelain"):
        sys.exit(f"{src} is not a clean checkout of {sha}; remove it or use another --work")
    env = dict(os.environ, PATH=f"{a.cuda}/bin:{os.environ['PATH']}")
    env.setdefault("NVCC_APPEND_FLAGS", "--split-compile=2")
    sh(["cmake", "-G", "Ninja", "-S", src / "engine", "-B", b, "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_NATIVE_EXPERTS=ON", "-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_BUILD_SPLIT=ON", "-DSTRATA_SPLIT_CARDS=2",
        f"-DSTRATA_SPLIT_ARCH={a.arch}", f"-DCMAKE_CUDA_ARCHITECTURES={a.arch}", "-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared",
        f"-DCMAKE_CUDA_COMPILER={a.cuda}/bin/nvcc", f"-DCUDAToolkit_ROOT={a.cuda}"], env=env)
    sh(["cmake", "--build", b, "--target", "strata-split-2", "-j", a.jobs], env=env)
    return b / "src" / "split" / "strata-split-2"


def acc(rows, which):
    off = sum(r[which]["offered"] for r in rows)
    return 100 * sum(r[which]["accepted"] for r in rows) / off if off else float("nan")


def report(a, shas, results, gpus):
    cases = list(dict.fromkeys(r["case"] for r in results))
    L = ["# Split MTP end-of-reply check", "", f"- Baseline: `{shas['base']}`", f"- Patched: `{shas['fix']}`", f"- GPUs: {gpus}",
         f"- OS: {' '.join(os.uname()[i] for i in (0, 2, 4))}", f"- Command: `{' '.join(sys.argv)}`",
         "- Engine environment: `" + (" ".join(f"{k}={v}" for k, v in sorted(os.environ.items())
                                         if k.startswith("FNX_") or k == "CUDA_VISIBLE_DEVICES") or "none") + "`",
         f"- Lookup drafts off, greedy, spec {a.spec}, one slot. Run order: {a.order}", "",
         "| First reply | Build | Runs | Errors | Warm draft acceptance | Cold control | Warm = cold text |", "|---|---|---:|---:|---:|---:|---:|"]
    for c in cases:
        for b in ("base", "fix"):
            rs = [r for r in results if r["case"] == c and r["build"] == b and "skipped" not in r]
            ok = [r for r in rs if "error" not in r]
            L.append(f"| {c} | {b} | {len(rs)} | {len(rs) - len(ok)} | {acc(ok, 'warm'):.1f}% | {acc(ok, 'cold'):.1f}% | "
                     f"{sum(r['same_text'] for r in ok)}/{len(ok)} |")
    L += ["", "Read it like this: the bug shows if baseline errors, or if its warm acceptance is clearly below its own cold control,",
          "and the patched build does not do the same. Similar rows mean the bug was NOT reproduced. Small gaps can be noise.", ""]
    L += [f"- error, {r['build']} / {r['case']} / question {r['question']}: `{r['error']}`" for r in results if "error" in r]
    L += [f"- skipped, {r['build']} / {r['case']} / question {r['question']}: {r['skipped']}" for r in results if "skipped" in r]
    (a.work / "report.md").write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L) + f"\n\nSaved in {a.work}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--native", required=True)
    p.add_argument("--mtp", required=True)
    p.add_argument("--draft-vocab")
    p.add_argument("--tokenizer", required=True, help="the model's tokenizer.json")
    p.add_argument("--cuda", default="/usr/local/cuda-13.0")
    p.add_argument("--repo", default=".", help="a clone that holds the fix commit")
    p.add_argument("--fix", default="fix/split-mtp-terminal-window")
    p.add_argument("--work", type=Path, default=Path.home() / "split-mtp-check")
    p.add_argument("--arch", default="75")
    p.add_argument("--jobs", default="4")
    p.add_argument("--spec", type=int, default=6)
    p.add_argument("--max-context", type=int, default=16384)
    p.add_argument("--order", default="ABBA", help="A = baseline, B = patched")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--load-timeout", type=int, default=1800)
    p.add_argument("--exe-base", help="skip the build (testing this script)")
    p.add_argument("--exe-fix")
    a = p.parse_args()
    if not a.order or set(a.order) - set("AB"):
        p.error("--order takes only A and B")
    if bool(a.exe_base) != bool(a.exe_fix):
        p.error("--exe-base and --exe-fix go together")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    if enc("<|im_end|>") != [248046]:
        sys.exit("this tokenizer does not match the engine: <|im_end|> must be token 248046")
    a.work = a.work.expanduser().resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    if a.exe_fix:
        shas, exes, gpus = {"base": "given", "fix": "given"}, {"base": a.exe_base, "fix": a.exe_fix}, "not checked"
    else:
        fix = out("git", "-C", a.repo, "rev-parse", a.fix + "^{commit}")
        shas = {"base": out("git", "-C", a.repo, "rev-parse", fix + "^"), "fix": fix}
        exes = {n: build(a, n, shas[n]) for n in ("base", "fix")}
        busy = out("nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader")
        if busy:
            sys.exit("The builds are done, but a GPU is in use. Stop these yourself, then run this again:\n" + busy)
        gpus = out("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader").replace("\n", "; ")
    results = []
    for n, letter in enumerate(a.order):
        name = "base" if letter == "A" else "fix"
        log, e = a.work / f"{n + 1}-{name}.log", None
        for case in ("one_token_x16", "length_64", "eos"):
            for qi, question in enumerate(QUESTIONS[:1] if case == "eos" else QUESTIONS):
                if e is None:
                    print(f"run {n + 1}/{len(a.order)}: loading {name}", flush=True)
                    e = Engine(exes[name], a, log)      # a failure to load stops the check: it is not the bug
                row = {"pass": n + 1, "build": name, "case": case, "question": qi + 1}
                try:
                    row.update(run_case(e, enc, case, question))
                except EngineError as ex:
                    row["error"] = str(ex)
                    e.close()
                    e = None
                except BaseException:
                    e.close()
                    raise
                results.append(row)
                (a.work / "results.json").write_text(json.dumps({"shas": shas, "results": results}, indent=1))
                print(f"  {case} q{qi + 1}: {row.get('error') or row.get('skipped') or 'ok'}", flush=True)
        if e:
            e.close()
            time.sleep(5)
    report(a, shas, results, gpus)


if __name__ == "__main__":
    main()
