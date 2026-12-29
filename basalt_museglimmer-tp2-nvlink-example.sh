#!/usr/bin/env bash
# Basalt TP2 — Muse-Glimmer 1.5 30B NVFP4 (.basalt pack) across two Turing cards, tensor-parallel.
#
#   ./basalt_museglimmer-tp2.sh [start|up|restart|stop|status|log]
#
# The engine is this checkout's bin/basalt-tp2-museglimmer (src/models/museglimmer), which reads the pack's NVFP4
# planes directly; the API server is Basalt's serve/ package behind tools/tp2_engine.py. The model's tokenizer comes
# from the pack itself, packed into a metadata .basalt file for the server. Defaults: GPUs 2,3 and port 8096; override
# GPUS/PORT for the target machine.
#
# Paths can be overridden from the environment:
#   BASALT    this Basalt checkout (default: the directory holding this script)
#   PACK      the Muse-Glimmer .basalt pack (required)
#   ENGINE    the TP2 executable (default: bin/basalt-tp2-museglimmer)
#
#   PORT=8096           API port
#   GPUS=2,3            TP2 cards
#   MAX_CONTEXT=262144  context size
#   MODEL_NAME          the name the API reports
#   CACHE               config, logs and packs (default: $HOME/.cache/basalt)
#   WARMUP=0            skip the start-up warm-up request
#   SPEC=7              DFlash 2 draft lookahead (0 turns the drafter off)
#   VISION=3            the vision sidecar's GPU (off: no image input); it reads the pack's v.* tensors directly
#
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

# When the script runs from inside the checkout, BASALT defaults to its own directory; set BASALT explicitly when the
# script lives elsewhere.
BASALT="${BASALT:-$(dirname "$SELF")}"
PY="${PY:-python3}"
# Model pack: point PACK at the Muse-Glimmer 1.5 30B NVFP4 .basalt pack.
PACK="${PACK:-/path/to/Muse-Glimmer-1.5-30B-NVFP4.basalt}"

ENGINE="${ENGINE:-$BASALT/bin/basalt-tp2-museglimmer}"
ENGINE_SHIM="${ENGINE_SHIM:-$BASALT/tools/tp2_engine.py}"
META_HELPER="${META_HELPER:-$BASALT/tools/tp2_meta_pack.py}"
VISION_BIN="${VISION_BIN:-$BASALT/bin/basalt-vision-tp2-museglimmer}"

PORT="${PORT:-8096}"
GPUS="${GPUS:-0,1}"
# 1048576 = the model's full context. The 13 full-attention layers then hold a 3.7 GiB int8 KV cache per rank.
# Lower it (e.g. 262144) if the card needs headroom for other work.
MAX_CONTEXT="${MAX_CONTEXT:-1048576}"
MODEL_NAME="${MODEL_NAME:-muse-glimmer-1.5-30b-nvfp4-tp2}"
SPEC="${SPEC:-7}"
DRAFT_MIN_JOINT_P="${DRAFT_MIN_JOINT_P:-0.25}" # adaptive 3/5/7 joint-prob gate (0 = off)
DRAFT="${DRAFT:-dflash2}"
LOOKUP="${LOOKUP:-7}"            # context-lookup max drafts per round (0 = off; 8-gram match)
LOOKUP_NGRAM="${LOOKUP_NGRAM:-8}"
VISION="${VISION:-1}"            # the vision sidecar's GPU number, or off

# Conversation / prompt cache (engine side, same flags as upstream basalt):
#   CONV_CACHE_MIB      RAM budget for parked conversations (this launcher defaults to 2048 MiB; upstream's engine
#                       default is 0 = off, where one displaced conversation is still kept in RAM one at a time)
#   CONV_CACHE_SLOTS    most parked conversations in that budget (default 4)
#   CONV_DISK_MIB       disk budget for parked conversations (default 0 = off)
#   PROMPT_CACHE        checkpoints a conversation keeps (default 6; 0 = none)
#   PROMPT_EVERY        stride checkpoints inside a long prompt (default 0 = off; Glimmer needs a multiple of 2048)
#   PROMPT_CACHE_ROOT   checkpoint the system prompt's end when at least this long (default 2048; 0 = never)
#   CHECKPOINT_POOL_MIB checkpoint ring memory kept across conversations (default 4096)
CONV_CACHE_MIB="${CONV_CACHE_MIB:-2048}"
CONV_CACHE_SLOTS="${CONV_CACHE_SLOTS:-4}"
CONV_DISK_MIB="${CONV_DISK_MIB:-0}"
CONV_DISK_DIR="${CONV_DISK_DIR:-}"
CONV_MIN_TOKENS="${CONV_MIN_TOKENS:-0}"
CONV_DISK_MIN_TOKENS="${CONV_DISK_MIN_TOKENS:-8192}"
CONV_EVICTION="${CONV_EVICTION:-lru}"
PROMPT_CACHE="${PROMPT_CACHE:-6}"
PROMPT_EVERY="${PROMPT_EVERY:-0}"
PROMPT_CACHE_ROOT="${PROMPT_CACHE_ROOT:-2048}"
CHECKPOINT_POOL_MIB="${CHECKPOINT_POOL_MIB:-4096}"

# Engine-side debug/AB knobs (inherited from the environment; not launcher variables):
#   GL_NO_GRAPH=1        disable CUDA graph replay entirely
#   GL_GRAPH_VERIFY=1    use plan-keyed graphs for draft-verify widths and deep contexts too. Byte-exact, but the
#                        full-model graph's launch costs ~0.5 ms/call on this 52-layer TP2 setup and measures slower
#                        than eager, so only rows==1 in the fast regime graphs by default
#   GL_ATTN_NO_PAIR=1    fall back to the old one-row-per-block decode attention (no verification-row KV sharing)
#   GL_ATTN_NO_TC=1      fall back from 64-key RPC=4/8 tensor-core FlashDecoding to the older 32-key kernel
#   GL_DFLASH_NO_TP2=1   keep DFlash2 drafter MLP gate/up on GPU 0 only (disable TP2 split)
#   GL_NO_LOOKUP=1       disable context-lookup n-gram drafting
#   GL_NO_ADAPT_SPEC=1   disable adaptive 3/5/7 draft width
#   GL_DRAFT_MIN_JOINT_P override joint-probability confidence cutoff (default 0.25)
#   GL_NO_PEER_FLAGS=1   use CUDA events instead of device-side peer flags when capturing multi-row graphs
#   GL_DUMP_HIDDEN=FILE  append each forward chunk's final hidden state (both ranks) for byte-exact comparisons

CACHE="${CACHE:-$HOME/.cache/basalt}"
CONV_DISK_DIR="${CONV_DISK_DIR:-$CACHE/glimmer-tp2-$PORT-conversations}"
TOK_DIR="${TOK_DIR:-$CACHE/glimmer-tokenizer}"
CONFIG="${CONFIG:-$CACHE/museglimmer-tp2-$PORT.json}"
META_PACK="${META_PACK:-$CACHE/museglimmer-tp2-$PORT-meta.basalt}"
META_STAMP="${META_STAMP:-$CACHE/museglimmer-tp2-$PORT-meta.stamp}"
ENGINE_LOG_FILE="${ENGINE_LOG_FILE:-$CACHE/museglimmer-tp2-$PORT-engine-logpath}"
ENGINE_LOG="$(cat "$ENGINE_LOG_FILE" 2>/dev/null || true)"
SERVER_LOG="${SERVER_LOG:-$CACHE/museglimmer-tp2-$PORT-server.log}"
PIDFILE="${PIDFILE:-$CACHE/museglimmer-tp2-$PORT-server.pid}"

die() { echo "basalt_museglimmer-tp2: $*" >&2; exit 1; }
running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

# The pack's own tokenizer sections, as the directory tp2_meta_pack.py takes.
extract_tokenizer() {
    [ -f "$TOK_DIR/vocab.json" ] && [ -f "$TOK_DIR/chat_template.jinja" ] && return 0
    mkdir -p "$TOK_DIR"
    "$PY" - "$PACK" "$TOK_DIR" "$BASALT" <<'PYEOF'
import sys
sys.path.insert(0, sys.argv[3] + "/tools")
from model_file import ModelFile
from pathlib import Path
pack, out = sys.argv[1], Path(sys.argv[2])
m = ModelFile(pack)
for name in ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja"):
    (out / name).write_bytes(m.read("tokenizer/" + name))
PYEOF
}

check() {
    mkdir -p "$CACHE"
    [ -x "$ENGINE" ] || die "TP2 engine missing: $ENGINE (build with -DBASALT_MUSEGLIMMER_TP2=ON)"
    [ -x "$ENGINE_SHIM" ] || die "TP2 engine adapter missing: $ENGINE_SHIM"
    [ -f "$META_HELPER" ] || die "metadata pack helper missing: $META_HELPER"
    [ -f "$BASALT/serve/server.py" ] || die "Basalt server missing: $BASALT/serve/server.py"
    [ -f "$PACK" ] || die "Muse-Glimmer pack missing: $PACK"
    if [ "$VISION" != off ]; then
        [ -x "$VISION_BIN" ] || die "vision sidecar missing: $VISION_BIN (build basalt-vision-tp2-museglimmer)"
    fi
    extract_tokenizer
}

write_config() {
    mkdir -p "$CACHE"
    local stamp="format=vision-source-sampling;pack=$PACK;mtime=$(stat -c %Y "$PACK");size=$(stat -c %s "$PACK");name=$MODEL_NAME;vision=$VISION"
    if [ ! -f "$META_PACK" ] || [ ! -f "$META_STAMP" ] || [ ! -f "$ENGINE_LOG_FILE" ] \
        || [ "$(cat "$META_STAMP" 2>/dev/null)" != "$stamp" ]; then
        META_ARGS=(--tokenizer "$TOK_DIR" --name "$MODEL_NAME" --arch museglimmer --chat-protocol museglimmer
                   --sampling-from "$PACK" --out "$META_PACK")
        [ "$VISION" = off ] || META_ARGS+=(--vision-source "$PACK")
        ENGINE_LOG="$("$PY" "$META_HELPER" "${META_ARGS[@]}")"
        printf '%s\n' "$ENGINE_LOG" > "$ENGINE_LOG_FILE"
        printf '%s\n' "$stamp" > "$META_STAMP"
    else
        ENGINE_LOG="$(cat "$ENGINE_LOG_FILE")"
    fi
    "$PY" - "$CONFIG" "$META_PACK" "$PACK" "$MODEL_NAME" "$MAX_CONTEXT" "$GPUS" "$SPEC" "$DRAFT" "$LOOKUP" "$LOOKUP_NGRAM" "$DRAFT_MIN_JOINT_P" "$VISION" "$VISION_BIN" \
        "$CONV_CACHE_MIB" "$CONV_CACHE_SLOTS" "$CONV_DISK_MIB" "$CONV_DISK_DIR" "$CONV_MIN_TOKENS" \
        "$CONV_DISK_MIN_TOKENS" "$CONV_EVICTION" "$PROMPT_CACHE" "$PROMPT_EVERY" "$PROMPT_CACHE_ROOT" \
        "$CHECKPOINT_POOL_MIB" <<'PYEOF'
import json, sys
(out, meta_pack, pack, model_name, ctx, gpus, spec, draft, lookup, lookup_ngram, min_jp, vision, vision_bin,
 conv_mib, conv_slots, disk_mib, disk_dir, conv_min_tokens, disk_min_tokens, conv_eviction,
 prompt_cache, prompt_every, prompt_root, checkpoint_pool) = sys.argv[1:]
engine = {"native": pack, "max-context": int(ctx), "spec": int(spec),
          "conversation-cache-mib": int(conv_mib),
          "conversation-cache-slots": int(conv_slots),
          "conversation-cache-disk-mib": int(disk_mib),
          "conversation-cache-min-tokens": int(conv_min_tokens),
          "conversation-cache-disk-min-tokens": int(disk_min_tokens),
          "conversation-cache-eviction": conv_eviction,
          "prompt-cache": int(prompt_cache),
          "prompt-cache-every": int(prompt_every),
          "prompt-cache-root": int(prompt_root),
          "checkpoint-pool-mib": int(checkpoint_pool)}
if int(disk_mib) > 0:
    engine["conversation-cache-dir"] = disk_dir
if int(spec) > 0:
    engine["draft"] = draft
    engine["draft-model"] = pack
    engine["lookup"] = int(lookup)
    engine["lookup-ngram"] = int(lookup_ngram)
    if float(min_jp) > 0.0:
        engine["draft-min-joint-p"] = float(min_jp)
entry = {
    "model": meta_pack,
    "alias": model_name,
    "gpu": [int(g) for g in gpus.split(",") if g.strip()],
    "gpu-mode": "tensor",
    "grammar": False,
}
if vision != "off":
    entry["vision"] = vision
    entry["vision-exe"] = vision_bin
cfg = {
    "version": 2,
    "engine": engine,
    "models": [entry],
}
with open(out, "w") as f:
    json.dump(cfg, f, indent=2)
PYEOF
}

launch_server() {
    write_config >/dev/null
    : > "$SERVER_LOG"
    mkdir -p "$(dirname "$ENGINE_LOG")"
    : > "$ENGINE_LOG"
    cd "$BASALT"
    # answer-room 0: Muse-Glimmer reasons inside its own addressed messages; the server's auto reserve would cut a
    # thinking budget into them and force a wrap-up the model does not take. An explicit request budget still applies.
    nohup env \
        BASALT_TP2_BIN="$ENGINE" \
        BASALT_TP2_GRAMMAR=0 \
        "$PY" -m serve.server \
        --engine-bin "$ENGINE_SHIM" \
        --config "$CONFIG" \
        --host 127.0.0.1 \
        --port "$PORT" \
        --answer-room "${ANSWER_ROOM:-0}" \
        >> "$SERVER_LOG" 2>&1 &
    echo $! > "$PIDFILE"
}

wait_ready_status() {
    for i in $(seq 1 240); do
        running || return 2
        status="$(curl -fsS -m 5 "http://127.0.0.1:$PORT/v1/status" 2>/dev/null || true)"
        if [ -n "$status" ]; then
            loaded="$("$PY" -c 'import json,sys; print(json.load(sys.stdin).get("loaded"))' <<<"$status" 2>/dev/null || true)"
            if [ "$loaded" = "True" ]; then
                echo "basalt_museglimmer-tp2: ready at http://127.0.0.1:$PORT/v1  (pid $(cat "$PIDFILE"))"
                return 0
            fi
        fi
        sleep 2
    done
    return 1
}

wait_ready() {
    echo "basalt_museglimmer-tp2: starting ($MODEL_NAME) on GPUs $GPUS, ctx $MAX_CONTEXT..."
    echo "basalt_museglimmer-tp2: server log $SERVER_LOG"
    echo "basalt_museglimmer-tp2: engine log $ENGINE_LOG"
    if ! wait_ready_status; then
        if ! running; then
            echo
            echo "basalt_museglimmer-tp2: server stopped; last lines of $SERVER_LOG:" >&2
            tail -30 "$SERVER_LOG" >&2 || true
            echo "basalt_museglimmer-tp2: last lines of $ENGINE_LOG:" >&2
            tail -30 "$ENGINE_LOG" >&2 || true
            rm -f "$PIDFILE"
            die "server stopped during startup"
        fi
        die "not ready after 8 minutes; see $SERVER_LOG and $ENGINE_LOG"
    fi
    if [ "${WARMUP:-1}" != 0 ]; then
        "$PY" - "$PORT" "$MODEL_NAME" <<'PYWARM' >/dev/null 2>&1 || true
import json, sys, urllib.request
port, model = sys.argv[1], sys.argv[2]
body = {"model": model, "temperature": 0, "max_tokens": 16,
        "messages": [{"role": "user", "content": "Say ok."}]}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
urllib.request.urlopen(req, timeout=300).read()
PYWARM
        echo "basalt_museglimmer-tp2: warm-up done (WARMUP=0 skips)"
    fi
}

stop_server() {
    if running; then
        kill "$(cat "$PIDFILE")" 2>/dev/null || true
        for i in $(seq 1 30); do running || break; sleep 1; done
        running && kill -9 "$(cat "$PIDFILE")" 2>/dev/null || true
        echo "basalt_museglimmer-tp2: stopped"
    else
        echo "basalt_museglimmer-tp2: not running"
    fi
    rm -f "$PIDFILE"
}

case "${1:-start}" in
start)
    check
    if running; then die "already running (pid $(cat "$PIDFILE")); use 'stop' or 'restart' first"; fi
    if curl -fsS -m 2 "http://127.0.0.1:$PORT/v1/status" >/dev/null 2>&1; then
        die "something already answers on http://127.0.0.1:$PORT/v1 (not tracked by $PIDFILE)"
    fi
    launch_server
    wait_ready
    ;;
up)
    check
    if running; then die "already running (pid $(cat "$PIDFILE")); use 'stop' or 'restart' first"; fi
    launch_server
    ( wait_ready_status ) &
    READY_PID=$!
    trap 'kill "$READY_PID" 2>/dev/null || true; echo; echo "basalt_museglimmer-tp2: stopping ..."; "$SELF" stop >/dev/null 2>&1; exit 0' INT TERM
    echo "basalt_museglimmer-tp2: starting ($MODEL_NAME) on GPUs $GPUS (Ctrl-C stops)"
    echo "basalt_museglimmer-tp2: server log $SERVER_LOG, engine log $ENGINE_LOG"
    tail -n 50 -f "$SERVER_LOG" "$ENGINE_LOG"
    ;;
restart)
    stop_server
    check
    launch_server
    wait_ready
    ;;
stop)
    stop_server
    ;;
status)
    curl -fsS -m 10 "http://127.0.0.1:$PORT/v1/status" 2>/dev/null || echo "basalt_museglimmer-tp2: nothing answers on 127.0.0.1:$PORT"
    ;;
log)
    [ -n "${ENGINE_LOG:-}" ] || ENGINE_LOG="$(cat "$ENGINE_LOG_FILE" 2>/dev/null || true)"
    if [ -n "$ENGINE_LOG" ]; then
        tail -n 50 -f "$SERVER_LOG" "$ENGINE_LOG"
    else
        tail -n 50 -f "$SERVER_LOG"
    fi
    ;;
*)
    echo "usage: $0 [start|up|restart|stop|status|log]" >&2
    exit 2
    ;;
esac
