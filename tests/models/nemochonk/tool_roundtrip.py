"""Exercise the local chat, Responses and Messages endpoints with real generation and inert tools.

Start Basalt with the Nano pack. All answers are checked against known inputs.
Only two fixed in-memory lookups are dispatched. Generated commands never run.
"""
import argparse
import json
import urllib.error
import urllib.request


def schema(**properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def tool(name, doc, **parameters):
    return {"type": "function", "function": {"name": name, "description": doc, "parameters": schema(**parameters)}}


STRING = {"type": "string"}
LOOKUP = tool("lookup_stock", "Liefert den aktuellen Lagerbestand für genau eine Artikelnummer.", sku=STRING)
BIN = tool("find_bin", "Liefert den Lagerplatz für genau einen Bestandsschlüssel.", key=STRING)
PACK = tool("preview_parcel", "Berechnet unverbindlich die Paketgröße. Es wird nichts versendet.",
            items={"type": "array", "items": schema(sku=STRING, qty={"type": "integer"})},
            fragile={"type": "boolean"}, city=STRING)


def named(name):
    return {"type": "function", "function": {"name": name}}


def user(text):
    return {"role": "user", "content": text}


def stream_message(response):
    calls, text, finish, done = {}, [], None, False
    for raw in response:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            break
        item = json.loads(data)
        assert not item.get("error"), item.get("error")
        for choice in item["choices"]:
            delta = choice.get("delta", {})
            finish = choice.get("finish_reason") or finish
            text.append(delta.get("content") or "")
            for c in delta.get("tool_calls", []):
                part = calls.setdefault(c["index"], {"type": "function", "id": "",
                                                      "function": {"name": "", "arguments": ""}})
                if c.get("id"):
                    assert not part["id"] or part["id"] == c["id"]
                    part["id"] = c["id"]
                for key in ("name", "arguments"):
                    part["function"][key] += c.get("function", {}).get(key) or ""
    assert done and finish, "incomplete event stream"
    assert sorted(calls) == list(range(len(calls))), "discontinuous tool call indices"
    msg = {"role": "assistant", "content": "".join(text)}
    if calls:
        msg["tool_calls"] = [calls[i] for i in sorted(calls)]
    return msg, finish


class Suite:
    def __init__(self, base):
        self.base = base.rstrip("/")
        self.client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with self.client.open(self.base+"/models", timeout=15) as r:
            self.model = json.load(r)["data"][0]["id"]

    def chat(self, messages, tools, choice="auto", stream=False, effort="none", limit=320):
        args = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": choice, "stream": stream,
                "reasoning_effort": effort, "temperature": 0, "max_tokens": limit}
        if effort != "none":
            args["reasoning_budget_tokens"] = 96
        req = urllib.request.Request(self.base+"/chat/completions", data=json.dumps(args).encode(),
                                     headers={"Content-Type": "application/json"})
        with self.client.open(req, timeout=300) as r:
            if stream:
                msg, finish = stream_message(r)
            else:
                result = json.load(r)["choices"][0]
                msg, finish = result["message"], result["finish_reason"]
        calls = msg.get("tool_calls") or []
        assert msg.get("role") == "assistant"
        assert finish == ("tool_calls" if calls else "stop"), (finish, len(calls))
        assert not any(t in (msg.get("content") or "") for t in ("[TOOL_CALLS]", "[ARGS]", "[THINK]"))
        ids = [c.get("id") for c in calls]
        assert len(set(ids)) == len(ids) and all(ids), ids
        results = []
        for c in calls:
            assert c["type"] == "function" and isinstance(c["function"]["arguments"], str)
            data = json.loads(c["function"]["arguments"])
            assert isinstance(data, dict)
            results.append((c["function"]["name"], data))
        return msg, results

    def chain(self):
        msgs = [user("Ermittle zuerst den Bestandsschlüssel für Artikel K-739 mit lookup_stock. "
                     "Rufe danach für den zurückgegebenen Schlüssel find_bin auf. "
                     "Antworte zum Schluss nur mit dem Lagerplatz.")]
        tools = [LOOKUP, BIN]
        for idx, (expected, answer) in enumerate([
            (("lookup_stock", {"sku": "K-739"}), {"key": "NACHT-573", "stock": 11}),
            (("find_bin", {"key": "NACHT-573"}), {"bin": "MOHN-418"}),
        ]):
            msg, calls = self.chat(msgs, tools, stream=idx == 1, effort="low")
            assert calls == [expected], calls
            msgs.extend([msg, {"role":"tool", "tool_call_id":msg["tool_calls"][0]["id"],
                               "content":json.dumps(answer)}])
        msg, calls = self.chat(msgs, tools, stream=True, effort="low")
        assert not calls and "MOHN-418" in msg["content"], (calls,msg["content"])

    def nested(self):
        msg, calls = self.chat([user('Paketvorschau nach München, zerbrechlich, mit 2 Stück Ü-47 und '
                                     '5 Stück B-19. Verwende genau einen Aufruf mit beiden Posten in dieser Reihenfolge.')],
                               [LOOKUP, PACK], named("preview_parcel"), stream=True)
        assert calls == [("preview_parcel", {"city":"München", "fragile":True, "items":[
            {"sku":"Ü-47","qty":2}, {"sku":"B-19","qty":5}]})], calls
        args = calls[0][1]
        assert args["fragile"] is True and all(type(i["qty"]) is int for i in args["items"])

    def required(self):
        _, calls = self.chat([user("Prüfe den Bestand der Artikelnummer FL-802.")], [BIN, LOOKUP], "required")
        assert calls == [("lookup_stock", {"sku":"FL-802"})], calls

    def parallel(self):
        tools = [LOOKUP]
        msgs = [user("Rufe lookup_stock zweimal parallel in derselben Antwort auf, für A-317 und B-619. "
                     "Berechne nach beiden Ergebnissen die Summe der Bestände.")]
        msg, calls = self.chat(msgs, tools, stream=True)
        assert len(calls) == 2 and all(name == "lookup_stock" for name, _ in calls), calls
        assert sorted(arg["sku"] for _,arg in calls) == ["A-317","B-619"], calls
        msgs.append(msg)
        for tc, (_, arg) in zip(msg["tool_calls"], calls):
            msgs.append({"role":"tool", "tool_call_id":tc["id"], "content":json.dumps(
                {"sku":arg["sku"], "stock":{"A-317":26, "B-619":17}[arg["sku"]]})})
        final, calls = self.chat(msgs, tools)
        assert not calls and "43" in final["content"], (calls,final["content"])

    def no_call(self):
        for mode in ("none","auto"):
            msg, calls = self.chat([user("Was ist 18 + 5? Antworte nur mit der Zahl.")], [LOOKUP], mode)
            assert not calls and "23" in msg["content"], (mode,calls,msg["content"])

    def invalid(self):
        try:
            self.chat([user("Prüfe den Bestand.")],[LOOKUP],named("missing_function"))
        except urllib.error.HTTPError as e:
            assert e.code == 400, e.code
        else:
            raise AssertionError("unknown forced function accepted")

    def post(self, path, body):
        body.update(model=self.model,temperature=0)
        req=urllib.request.Request(self.base+path,data=json.dumps(body).encode(),
                                   headers={"Content-Type":"application/json"})
        with self.client.open(req,timeout=300) as r:
            return json.load(r)

    def responses(self):
        req = {"input":"Prüfe den Lagerbestand von Artikel J-710 mit lookup_stock.",
               "tools":[{"type":"function",**LOOKUP["function"]}],
               "tool_choice":{"type":"function","name":"lookup_stock"},
               "max_output_tokens":384, "reasoning":{"effort":"low"}}
        result = self.post("/responses",req)
        calls = [x for x in result["output"] if x["type"]=="function_call"]
        assert len(calls)==1 and calls[0]["name"]=="lookup_stock" and calls[0]["call_id"]
        assert json.loads(calls[0]["arguments"]) == {"sku":"J-710"}

    def anthropic(self):
        fn = LOOKUP["function"]
        req = {"messages":[user("Prüfe den Bestand der Artikelnummer AZ-144.")],
               "tools":[{"name":fn["name"], "description":fn["description"], "input_schema":fn["parameters"]}],
               "tool_choice":{"type":"tool","name":"lookup_stock"},"max_tokens":384}
        result = self.post("/messages",req)
        calls = [x for x in result["content"] if x["type"]=="tool_use"]
        assert result["stop_reason"]=="tool_use" and len(calls)==1 and calls[0]["id"]
        assert calls[0]["name"]=="lookup_stock" and calls[0]["input"] == {"sku":"AZ-144"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080/v1")
    opts = parser.parse_args()
    suite = Suite(opts.base)
    failures = []
    for case in ("invalid","required","nested","parallel","chain","no_call","responses","anthropic"):
        try:
            getattr(suite,case)()
            print("PASS",case,flush=True)
        except Exception as e:
            failures.append(case)
            print("FAIL",case,type(e).__name__,str(e)[:320],flush=True)
    if failures:
        raise SystemExit("Failed: "+", ".join(failures))
