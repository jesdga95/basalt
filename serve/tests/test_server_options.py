"""Exercise server command-line conversions independently of the flag table."""
import pytest

from serve import config


@pytest.fixture(scope="module")
def parser():
    return config.build_parser()


@pytest.mark.parametrize("key, value", [
    ("model", "model.basalt"), ("engine-bin", "engine"), ("alias", "small"), ("config", "server.json"),
    ("vision-exe", "encoder"), ("vision-cache-mib", 32), ("host", "localhost"), ("port", 8081),
    ("listen-fd", 5), ("web-host", "localhost"), ("web-port", 8082), ("gpu", "2,0"), ("gpu-mode", "pool"),
    ("gpu-share", "3,1"), ("tokenizer", "vocab"), ("more-samplers", "on"), ("gbnf-grammar", "off"),
    ("api-key", "example"), ("api-key-file", "example.txt"), ("session-headers", "X-Session,X-Client"),
    ("max-payload-mib", 16), ("log-colors", "off"), ("idle-unload", 1.5), ("model-cache-mib", 256),
    ("max-loaded-models", 3), ("max-queue", 4), ("queue-timeout", 0.75), ("idle-sleep", 5.5),
    ("temperature", 0.0), ("top-p", 0.75), ("top-k", -1), ("min-p", 0.25), ("presence-penalty", -1.5),
    ("frequency-penalty", 0.5), ("repetition-penalty", 1.25), ("penalty-last-n", 4096), ("seed", 2**64 - 1),
    ("tfs", 0.625), ("typical", 0.75), ("top-a", 0.5), ("xtc-threshold", 0.5), ("xtc-probability", 1.0),
    ("dynatemp-min", 0.5), ("dynatemp-max", 1.5), ("dynatemp-exponent", 2.0), ("smoothing-factor", 0.125),
    ("smoothing-curve", 2.5), ("thinking-temperature", 0.625), ("min-free-vram-mib", 4096),
    ("reasoning-budget-tokens", 0), ("reasoning-wrap-up", "bare"), ("thinking-loop-tokens", 0),
    ("thinking-max-codeblocks", 3), ("video-max-tokens", 64), ("video-max-tokens", 262144),
    ("answer-room", 0), ("answer-room", "auto"), ("totals-file", "counts.json"), ("health-loading", "503"),
    ("cost-in", 1.25), ("cost-out", 3.5), ("cost-cache-write", 2.0), ("cost-cache-hit", 0.125),
])
def test_typed_value(parser, key, value):
    args = parser.parse_args([f"--{key}", str(value)])
    result = getattr(args, key.replace("-", "_"))
    assert type(result) is type(value)
    assert result == value


@pytest.mark.parametrize("key", [
    "mock-engine", "media-cache", "image-remote-only", "open", "fit-max-tokens", "debug",
    "request-lines", "lazy", "terse", "force-call-on-reopen", "totals-reset",
])
def test_switch_changes_only_its_own_setting(parser, key):
    expected = vars(parser.parse_args([]))
    name = key.replace("-", "_")
    assert expected[name] is False
    expected[name] = True
    assert vars(parser.parse_args(["--" + key])) == expected


@pytest.mark.parametrize("key", ["pool-spread", "grammar"])
def test_explicit_boolean_overrides_are_ordered(parser, key):
    on, off = "--" + key, "--no-" + key
    assert getattr(parser.parse_args([off, on]), key.replace("-", "_")) is True
    assert getattr(parser.parse_args([on, off]), key.replace("-", "_")) is False


@pytest.mark.parametrize("key, first, second", [
    ("image-url-host", "one.example:8080", "two.example"),
    ("image-dir", "one", "two"), ("script", "a.py", "b.py"),
    ("allowed-host", "one.example", "two.example"),
    ("cors-origin", "https://one.example", "https://two.example"),
])
def test_repeat_preserves_order_and_stays_local_to_the_parse(parser, key, first, second):
    option = "--" + key
    name = key.replace("-", "_")
    assert getattr(parser.parse_args([option, first, option, second]), name) == [first, second]
    assert getattr(parser.parse_args([option, second]), name) == [second]


def test_pool_keeps_card_order_and_normalises_text(parser):
    args = parser.parse_args(["--gpu", "2,0", "--max-running", " 1, 64 ", "--kv-pool", " 3M ",
                              "--vision", "02", "--reasoning-effort", "HiGh"])
    assert (args.gpu, args.max_running, args.kv_pool) == ("2,0", (1, 64), "3M")
    assert (args.vision, args.reasoning_effort) == ("2", "high")


@pytest.mark.parametrize("key, value", [
    ("max-running", "1,0"), ("max-running", "1,"), ("max-running", "65"), ("kv-pool", "3.5M"),
    ("kv-pool", "1m"), ("reasoning-budget-tokens", "-1"), ("answer-room", "1.5"),
    ("seed", str(2**64)), ("seed", str(-(2**63) - 1)), ("top-k", "1.0"), ("top-p", "0"),
    ("penalty-last-n", "4097"), ("xtc-threshold", "0.5001"), ("temperature", "nan"),
    ("video-max-tokens", "63"), ("video-max-tokens", "262145"), ("cost-cache-hit", "inf"),
    ("cost-out", "-0.01"), ("cost-in", "nan"), ("cost-cache-write", "1e400"),
])
def test_invalid_value_names_its_option(parser, key, value, capsys):
    with pytest.raises(SystemExit) as error:
        parser.parse_args(["--" + key, value])
    assert error.value.code == 2
    assert "--" + key in capsys.readouterr().err.splitlines()[-1]
