"""Check live and committed prompt progress on one GPU: ENGINE MODEL.basalt [ENGINE ARGS...]."""
import subprocess
import sys


def main(engine, model, *extra):
    # Three full chunks and the token consumed by the first decode window.
    total = 49153
    cmd = [engine, "--model", model, "--serve", "--max-context", "65536", "--max-running", "1",
           "--prompt-cache", "0", "--kv", "int8", "--spec", "4", *extra]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) as proc:
        last = live = committed = 0
        first_live = first_pass = reused = None
        for line in proc.stdout:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "READY":
                print("GEN 1 temperature=0 " + ",".join(["42"] * total), file=proc.stdin, flush=True)
            elif fields[0] in ("PP", "PL"):
                pos = int(fields[1])
                assert reused is None and int(fields[2]) == total and last <= pos < total, line
                last = pos
                if fields[0] == "PL":
                    live += 1
                    if first_live is None:
                        first_live = pos
                else:
                    committed = pos
                    if first_pass is None:
                        first_pass = pos
            elif fields[0] == "REUSED":
                reused = int(fields[1])
            elif fields[0] in ("ERR", "FATAL"):
                raise RuntimeError(line)
            elif fields[0] == "DONE":
                assert int(fields[1]) == 1 and int(fields[2]) == total and reused == 0, line
                break
        else:
            raise RuntimeError("engine exited before DONE")
        proc.communicate("QUIT\n")
        assert proc.returncode == 0
    assert committed == total - 1 and first_live is not None and 0 < first_live < first_pass, (first_live, first_pass, committed)
    print(f"{live} live updates, first at {first_live}, first pass at {first_pass}, committed {committed}")


if __name__ == "__main__":
    main(*sys.argv[1:])
