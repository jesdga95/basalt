#!/usr/bin/env bash
# Basalt TP2 NVLink P2P - Qwen4-35B-A3B (all 40 layers tensor-parallel across GPUs 0,1 over NVLink)
#
#   ./basalt_qwen4-tp2-nvlink-example.sh [start|up|restart|stop|status|log]
#
# The engine is Basalt's own bin/basalt-tp2 and the API server is Basalt's serve/ package.  No other checkout or
# front end is used; the server gets a metadata/tokenizer (+ vision projector) .basalt pack and an adapter around
# the TP2 engine.
#
# Paths can be overridden from the environment:
#   BASALT    this Basalt checkout (default: the directory holding this script)
#   BASE      required: the directory holding split-native-*.gguf, tokenizer/ and mtp-bf16/
#   ENGINE    the TP2 executable (default: bin/basalt-tp2)
#
#   QUANT=iq4nl|iq3s   (default: iq4nl; iq4nl keeps ~1 GiB of experts in RAM at 1M ctx)
#   VISION=1|0         images on|off (default: 1; the basalt-vision-tp2 sidecar)
#   VISION_GPU=-1      encoder card: -1 = CPU (default), 0 or a GPU number = that GPU
#   GRAMMAR=0|1        grammar enforcement (default: 0, off; set 1 for JSON Schema/tools)
#   DRAFT=dflash2|mtp|none  (drafter kind, default dflash2)
#   DRAFT_MODEL        (required when DRAFT=dflash2: path to DF2P .pack)
#   DRAFT_VOCAB        (draft vocabulary file; defaults to $MTP_DIR/draft_vocab.bin)
#   SPEC=7             (draft depth, default 7 for dflash2, 3 for mtp)
#   LOOKUP=15          (n-gram lookup draft depth, default 15)
#   MAX_CONTEXT=1048576
#   BATCH=1            server batch slots (default 1; grammar is enforced in batch slots too)
#   PORT=8095          API port
#   GPUS=0,1           TP2 cards
#   CONV_CACHE_MIB=4096
#   CACHE              config, logs and packs (default: $HOME/.cache/basalt)
#   THINKING_LOOP_COVERAGE=0.7  repeated-reasoning share that closes thinking (0 = off)
#   TEMPERATURE=1.0             server default temperature for requests that leave it out
#   TOP_P=0.95                  server default top_p
#   TOP_K=20                    server default top_k
#   MIN_P=0.0                   server default min_p
#   PRESENCE_PENALTY=0.0        server default presence_penalty
#   REPEAT_PENALTY=1.05         server default repetition_penalty (1 = off)
#   FNX_L39_ZERO_HEADS=1  zero blk.39.attn_output heads 9 & 12 at load to curb 180K+ thinking loops (0 = off)
#
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

BASALT="${BASALT:-$(dirname "$SELF")}"
PY="${PY:-python3}"
BASE="${BASE:-/path/to/Qwen4-35B-A3B}"

ENGINE="${ENGINE:-$BASALT/bin/basalt-tp2}"
ENGINE_SHIM="${ENGINE_SHIM:-$BASALT/tools/tp2_engine.py}"
META_HELPER="${META_HELPER:-$BASALT/tools/tp2_meta_pack.py}"

QUANT="${QUANT:-iq4nl}"   # iq4nl | iq3s
case "$QUANT" in
  iq3s)
    NATIVE="${NATIVE:-$BASE/split-native-iq3s-q8ple.gguf}"
    MODEL_NAME="${MODEL_NAME:-qwen4-35b-a3b-iq3s-tp2-nvlink}"
    DEF_EXPERT_RAM_GIB="0"
    ;;
  iq4nl)
    NATIVE="${NATIVE:-$BASE/split-native-iq4nl-q8ple.gguf}"
    MODEL_NAME="${MODEL_NAME:-qwen4-35b-a3b-iq4nl-tp2-nvlink}"
    DEF_EXPERT_RAM_GIB="1.0"
    ;;
  *)
    echo "basalt_qwen4-tp2-nvlink: QUANT must be iq3s or iq4nl (got: $QUANT)" >&2
    exit 1
    ;;
esac

TOKENIZER="${TOKENIZER:-$BASE/tokenizer}"
MTP_DIR="${MTP_DIR:-$BASE/mtp-bf16/rt-lr288-v2}"
DRAFT="${DRAFT:-dflash2}"
DRAFT_MODEL="${DRAFT_MODEL:-$BASE/dflash-Qwen4-35B-A3B-q4_0.pack}"
DRAFT_VOCAB="${DRAFT_VOCAB:-$MTP_DIR/draft_vocab.bin}"
EXPERT_PROFILE="${EXPERT_PROFILE:-$BASE/expert-profile-q4lite-uniform-raw.bin}"

PORT="${PORT:-8095}"
GPUS="${GPUS:-0,1}"
MAX_CONTEXT="${MAX_CONTEXT:-1048576}"
# Up to the K/V pool's own pages, all routed experts fit in VRAM. Longer contexts reserve a
# host expert budget up front instead of letting the arena lend the experts later.
if [[ "$QUANT" == iq4nl && "$MAX_CONTEXT" -le 700000 ]]; then
    DEF_EXPERT_RAM_GIB="0"
fi
if [ "$DRAFT" = "dflash2" ]; then
    SPEC="${SPEC:-7}"
else
    SPEC="${SPEC:-3}"
fi
LOOKUP="${LOOKUP:-15}"
CONV_CACHE_MIB="${CONV_CACHE_MIB:-4096}"
BATCH="${BATCH:-1}"
GRAMMAR="${GRAMMAR:-0}"
THINKING_LOOP_COVERAGE="${THINKING_LOOP_COVERAGE:-0.7}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
MIN_P="${MIN_P:-0.0}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.0}"
REPEAT_PENALTY="${REPEAT_PENALTY:-1.05}"

# NVLink P2P and prefill tuning defaults
EXPERT_RAM_GIB="${EXPERT_RAM_GIB:-$DEF_EXPERT_RAM_GIB}"
PF_PASS="${PF_PASS:-4}"
PF_HCSPLIT_F16="${PF_HCSPLIT_F16:-1}"
PFX_ATTN_I8="${PFX_ATTN_I8:-1}"
SKIP_BAR1_CHECK="${SKIP_BAR1_CHECK:-1}"
MTP_EXPERTS="${MTP_EXPERTS:-q4_0}"
L39_ZERO_HEADS="${FNX_L39_ZERO_HEADS:-1}"

# Image input uses Basalt's own encoder sidecar and the model's mmproj.
VISION="${VISION:-1}"
VISION_GPU="${VISION_GPU:--1}"
VISION_BIN="${VISION_BIN:-$BASALT/bin/basalt-vision-tp2}"
VISION_MMPROJ="${VISION_MMPROJ:-$BASE/mmproj-F16.gguf}"
if [ "$VISION" = 0 ] || [ "$VISION" = off ]; then
    VISION_MODE=""
elif [ "$VISION" = 1 ]; then
    case "$VISION_GPU" in
        -1|"") VISION_MODE="cpu" ;;
        *) VISION_MODE="$VISION_GPU" ;;
    esac
else
    VISION_MODE="$VISION"
fi
VISION_LABEL="${VISION_MODE:-off}"
if [ -n "$VISION_MODE" ] && [ "$VISION_MODE" != "cpu" ]; then
    VISION_LABEL="gpu$VISION_MODE"
fi

CACHE="${CACHE:-$HOME/.cache/basalt}"
CONFIG="${CONFIG:-$CACHE/qwen4-tp2-$PORT.json}"
META_PACK="${META_PACK:-$CACHE/qwen4-tp2-$PORT-meta.basalt}"
ENGINE_LOG_FILE="${ENGINE_LOG_FILE:-$CACHE/qwen4-tp2-$PORT-engine-logpath}"
ENGINE_LOG="$(cat "$ENGINE_LOG_FILE" 2>/dev/null || true)"
SERVER_LOG="${SERVER_LOG:-$CACHE/qwen4-tp2-$PORT-server.log}"
PIDFILE="${PIDFILE:-$CACHE/qwen4-tp2-$PORT-server.pid}"

die() { echo "basalt_qwen4-tp2-nvlink: $*" >&2; exit 1; }
running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

check() {
    mkdir -p "$CACHE"
    [ -x "$ENGINE" ] || die "TP2 engine missing: $ENGINE (build with -DBASALT_TP2=ON)"
    [ -x "$ENGINE_SHIM" ] || die "TP2 engine adapter missing: $ENGINE_SHIM"
    [ -f "$META_HELPER" ] || die "metadata pack helper missing: $META_HELPER"
    [ -f "$BASALT/serve/server.py" ] || die "Basalt server missing: $BASALT/serve/server.py"
    [ -f "$NATIVE" ] || die "split-native GGUF missing: $NATIVE"
    if [ "$DRAFT" = "dflash2" ]; then
        [ -f "$DRAFT_MODEL" ] || die "DFlash2 pack missing: $DRAFT_MODEL"
        [ -f "$DRAFT_VOCAB" ] || die "draft vocab missing: $DRAFT_VOCAB"
    elif [ "$DRAFT" = "mtp" ]; then
        [ -d "$MTP_DIR" ] || die "MTP dir missing: $MTP_DIR"
    fi
    [ -f "$EXPERT_PROFILE" ] || die "expert profile missing: $EXPERT_PROFILE"
    [ -d "$TOKENIZER" ] || die "tokenizer missing: $TOKENIZER"
    case "$GRAMMAR" in
        0|1) ;;
        *) die "GRAMMAR must be 0 or 1 (got: $GRAMMAR)" ;;
    esac
    if [ -n "$VISION_MODE" ]; then
        case "$VISION_MODE" in
            cpu) ;;
            *[!0-9]*) die "VISION: use off, 1 (with VISION_GPU), cpu or a GPU number (got: $VISION_MODE)" ;;
        esac
        [ -x "$VISION_BIN" ] || die "vision encoder missing: $VISION_BIN (build basalt-vision-tp2)"
        [ -f "$VISION_MMPROJ" ] || die "mmproj missing: $VISION_MMPROJ"
    fi
}

write_config() {
    mkdir -p "$CACHE"
    meta_args=(--tokenizer "$TOKENIZER" --name "$MODEL_NAME" --sampling-from "$NATIVE" --out "$META_PACK")
    if [ -n "$VISION_MODE" ]; then
        meta_args+=(--mmproj "$VISION_MMPROJ")
    fi
    ENGINE_LOG="$("$PY" "$META_HELPER" "${meta_args[@]}")"
    printf '%s\n' "$ENGINE_LOG" > "$ENGINE_LOG_FILE"
    "$PY" - "$CONFIG" "$META_PACK" "$NATIVE" "$DRAFT" "$MTP_DIR" "$DRAFT_MODEL" "$DRAFT_VOCAB" "$MODEL_NAME" "$MAX_CONTEXT" "$SPEC" "$LOOKUP" "$CONV_CACHE_MIB" "$BATCH" "$GPUS" "$VISION_MODE" "$VISION_BIN" "$GRAMMAR" <<'PYEOF'
import json, sys
(out, meta_pack, native, draft, mtp_dir, draft_model, draft_vocab, model_name, ctx, spec, lookup, conv_mib, batch, gpus, vision_mode, vision_bin, grammar) = sys.argv[1:]
cfg = {
    "version": 2,
    "engine": {
        "native": native,
        "draft": draft,
        "max-context": int(ctx),
        "spec": int(spec),
        "lookup": int(lookup),
        "conversation-cache-mib": int(conv_mib),
    },
    "models": [{
        "model": meta_pack,
        "alias": model_name,
        "gpu": [int(g) for g in gpus.split(",") if g.strip()],
        "gpu-mode": "tensor",
        "grammar": bool(int(grammar)),
    }],
}
if draft == "dflash2":
    cfg["engine"]["draft-model"] = draft_model
    cfg["engine"]["draft-vocab"] = draft_vocab
elif draft == "mtp":
    cfg["engine"]["mtp"] = mtp_dir
if int(batch) != 1:
    cfg["models"][0]["max-running"] = int(batch)
if vision_mode:
    cfg["models"][0]["vision"] = vision_mode
    cfg["models"][0]["vision-exe"] = vision_bin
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
    nohup env \
        BASALT_TP2_BIN="$ENGINE" \
        BASALT_TP2_GRAMMAR="$GRAMMAR" \
        FNX_SKIP_BAR1_CHECK="$SKIP_BAR1_CHECK" \
        FNX_EXPERT_RAM_GIB="$EXPERT_RAM_GIB" \
        FNX_PF_PASS="$PF_PASS" \
        FNX_PF_HCSPLIT_F16="$PF_HCSPLIT_F16" \
        FNX_PFX_ATTN_I8="$PFX_ATTN_I8" \
        FNX_MTP_EXPERTS="$MTP_EXPERTS" \
        FNX_EXPERT_PROFILE="$EXPERT_PROFILE" \
        FNX_L39_ZERO_HEADS="$L39_ZERO_HEADS" \
        "$PY" -m serve.server \
        --engine-bin "$ENGINE_SHIM" \
        --config "$CONFIG" \
        --host 127.0.0.1 \
        --port "$PORT" \
        --thinking-loop-coverage "$THINKING_LOOP_COVERAGE" \
        --temperature "$TEMPERATURE" \
        --top-p "$TOP_P" \
        --top-k "$TOP_K" \
        --min-p "$MIN_P" \
        --presence-penalty "$PRESENCE_PENALTY" \
        --repetition-penalty "$REPEAT_PENALTY" \
        >> "$SERVER_LOG" 2>&1 &
    echo $! > "$PIDFILE"
}

wait_ready_status() {
    for i in $(seq 1 180); do
        running || return 2
        status="$(curl -fsS -m 5 "http://127.0.0.1:$PORT/v1/status" 2>/dev/null || true)"
        if [ -n "$status" ]; then
            loaded="$("$PY" -c 'import json,sys; print(json.load(sys.stdin).get("loaded"))' <<<"$status" 2>/dev/null || true)"
            if [ "$loaded" = "True" ]; then
                echo "basalt_qwen4-tp2-nvlink: ready at http://127.0.0.1:$PORT/v1  (pid $(cat "$PIDFILE"))"
                return 0
            fi
        fi
        sleep 2
    done
    return 1
}

wait_ready() {
    echo "basalt_qwen4-tp2-nvlink: starting ($QUANT, images=${VISION_LABEL}, grammar=$GRAMMAR) on GPUs $GPUS, ctx $MAX_CONTEXT..."
    echo "basalt_qwen4-tp2-nvlink: server log $SERVER_LOG"
    echo "basalt_qwen4-tp2-nvlink: engine log $ENGINE_LOG"
    if ! wait_ready_status; then
        if ! running; then
            echo
            echo "basalt_qwen4-tp2-nvlink: server stopped; last lines of $SERVER_LOG:" >&2
            tail -30 "$SERVER_LOG" >&2 || true
            echo "basalt_qwen4-tp2-nvlink: last lines of $ENGINE_LOG:" >&2
            tail -30 "$ENGINE_LOG" >&2 || true
            rm -f "$PIDFILE"
            die "server stopped during startup"
        fi
        die "not ready after 6 minutes; see $SERVER_LOG and $ENGINE_LOG"
    fi
    if [ "${WARMUP:-1}" != 0 ]; then
        "$PY" - "$PORT" "$MODEL_NAME" <<'PYWARM' >/dev/null 2>&1 || true
import json, sys, urllib.request
port, model = sys.argv[1], sys.argv[2]
body = {"model": model, "temperature": 0, "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "Say ok."}]}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
urllib.request.urlopen(req, timeout=300).read()
PYWARM
        echo "basalt_qwen4-tp2-nvlink: warm-up done (WARMUP=0 skips)"
    fi
}

stop_server() {
    if running; then
        kill "$(cat "$PIDFILE")" 2>/dev/null || true
        for i in $(seq 1 30); do running || break; sleep 1; done
        running && kill -9 "$(cat "$PIDFILE")" 2>/dev/null || true
        echo "basalt_qwen4-tp2-nvlink: stopped"
    else
        echo "basalt_qwen4-tp2-nvlink: not running"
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
    trap 'kill "$READY_PID" 2>/dev/null || true; echo; echo "basalt_qwen4-tp2-nvlink: stopping ..."; "$SELF" stop >/dev/null 2>&1; exit 0' INT TERM
    echo "basalt_qwen4-tp2-nvlink: starting ($QUANT, images=${VISION_LABEL}, grammar=$GRAMMAR) on GPUs $GPUS (Ctrl-C stops)"
    echo "basalt_qwen4-tp2-nvlink: server log $SERVER_LOG, engine log $ENGINE_LOG"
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
    curl -fsS -m 10 "http://127.0.0.1:$PORT/v1/status" 2>/dev/null || echo "basalt_qwen4-tp2-nvlink: nothing answers on 127.0.0.1:$PORT"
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
