"""Anthropic's web_search server tool, searched by the DeepSeek Search API. A request that carries a web_search_*
tool is offered the search as a tool of the model's own; a call of it runs here, between the model's passes, and
its results go back into the model's context and out to the client as Anthropic's server_tool_use and
web_search_tool_result blocks, never as a tool_use the client would have to run itself."""
from __future__ import annotations

import json
import urllib.error
import urllib.request

SEARCH_URL = "https://api.deepseek.com/v1/tools/search"
TYPE_PREFIX = "web_search_"          # the tool's type: web_search_20250305 and the versions after it
RESULT_COUNT = 5                     # the results one search returns: the best ranked, for the context and client
QUERY_MAX = 128                      # the Search API's query limit, in characters
TURN_MAX = 20                        # the searches one request runs when its tool names no max_uses
TIMEOUT_S = 60                       # one search's HTTP timeout
BEAT_S = 2.0                         # the stream yields a heartbeat this often while a search runs
TITLE_MAX = 2000                     # a result title's length a client accepts
ANSWER_NOW = "Do not search again. Answer now from what you have."   # the turn's last instruction to the model

MODEL_TOOL = {"name": "web_search",
              "description": "Search the web for information that is not in your training data or may have "
                             "changed: news, prices, releases, documentation, current events. Answer from the "
                             "results it returns.",
              "parameters": {"type": "object",
                             "properties": {"query": {"type": "string",
                                                      "description": "The search query: a few precise words."}},
                             "required": ["query"]}}


def is_server_tool(tool) -> bool:
    """Whether a request tool entry is Anthropic's web_search server tool (any of its versions)."""
    return isinstance(tool, dict) and isinstance(tool.get("type"), str) and tool["type"].startswith(TYPE_PREFIX)


def search_tool_of(req: dict) -> dict | None:
    """The request's web_search server tool as the search's settings, or None when it carries none. ValueError for
    the shapes Anthropic refuses: both domain lists at once, domains that are not strings, or a max_uses that is
    not a whole number of 1 or more."""
    tools = req.get("tools")
    if not isinstance(tools, list):
        return None
    for tool in tools:
        if not is_server_tool(tool):
            continue
        allowed, blocked = tool.get("allowed_domains"), tool.get("blocked_domains")
        if allowed is not None and blocked is not None:
            raise ValueError("web_search: allowed_domains and blocked_domains cannot both be given")
        for name, value in (("allowed_domains", allowed), ("blocked_domains", blocked)):
            if value is not None and (not isinstance(value, list)
                                      or not all(isinstance(d, str) and d.strip() for d in value)):
                raise ValueError(f"web_search: {name} must be a list of domains")
        max_uses = tool.get("max_uses")
        if max_uses is not None and (isinstance(max_uses, bool) or not isinstance(max_uses, int) or max_uses < 1):
            raise ValueError("web_search: max_uses must be a whole number of 1 or more")
        name = tool.get("name")
        return {"name": name if isinstance(name, str) and name else "web_search", "max_uses": max_uses,
                "allowed": allowed or [], "blocked": blocked or []}
    return None


def model_tool(search: dict) -> dict:
    """The tool the model is offered in place of the request's web_search server tool."""
    return {**MODEL_TOOL, "name": search["name"]}


def search_query(query: str, search: dict) -> str:
    """The query as the Search API takes it: the model's own, with the tool's domain lists as its operators."""
    q = query.strip()
    if search["allowed"]:
        q += " " + " OR ".join("site:" + d.strip() for d in search["allowed"])
    if search["blocked"]:
        q += " " + " ".join("-site:" + d.strip() for d in search["blocked"])
    return q


def deepseek_search(key: str, query: str) -> tuple[list[dict], str | None]:
    """One Search API call: (results, error code), the code Anthropic's web_search_tool_result carries. A result
    without a URL is dropped; anything but a 200 with a results list is the error."""
    body = json.dumps({"query": query, "count": RESULT_COUNT}).encode()
    request = urllib.request.Request(SEARCH_URL, data=body, headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            data = json.loads(response.read().decode())
    except urllib.error.HTTPError as e:
        return [], _code_of(e.code)
    except (urllib.error.URLError, OSError, ValueError):
        return [], "unavailable"
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        return [], "unavailable"
    return [r for r in results if isinstance(r, dict) and isinstance(r.get("url"), str) and r["url"]], None


def _code_of(status: int) -> str:
    """Anthropic's web_search error code for a Search API status."""
    if status == 429:
        return "too_many_requests"
    if status == 400:
        return "invalid_tool_input"
    return "unavailable"


def result_block(tool_use_id: str, results: list[dict]) -> dict:
    """The web_search_tool_result block of a search's results. An item's encrypted_content carries the result as
    readable text, not Anthropic's encrypted form: a client that sends the block back restores the results from
    it, and Claude Code reads text that is not Anthropic-encrypted as a result's snippet."""
    content = []
    for r in results:
        item = {"type": "web_search_result", "url": str(r.get("url") or "")[:8192],
                "title": str(r.get("title") or "")[:TITLE_MAX]}
        text = _blob(r)
        if text:
            item["encrypted_content"] = text
        content.append(item)
    return {"type": "web_search_tool_result", "tool_use_id": tool_use_id, "content": content}


def error_block(tool_use_id: str, code: str) -> dict:
    """The web_search_tool_result block of a search that did not run."""
    return {"type": "web_search_tool_result", "tool_use_id": tool_use_id,
            "content": {"type": "web_search_tool_result_error", "error_code": code}}


def _blob(r: dict) -> str:
    """One result's encrypted_content: what it is beyond its title and URL, and what it says."""
    parts = [str(r[k]) for k in ("site_name", "date") if r.get(k)]
    summary = str(r.get("summary") or r.get("snippet") or "").strip()
    if summary:
        parts.append(summary)
    return "\n".join(parts)


def results_text(results: list[dict]) -> str:
    """A search's results as the tool response the model reads after its call."""
    if not results:
        return "No results."
    out = []
    for i, r in enumerate(results, 1):
        line = f"[{i}] " + str(r.get("title") or "").strip()
        for key in ("url", "date"):
            if r.get(key):
                line += f"\n{r[key]}"
        summary = str(r.get("summary") or r.get("snippet") or "").strip()
        if summary:
            line += f"\n{summary}"
        out.append(line.rstrip())
    return "\n".join(out)


def replay_text(content) -> str:
    """A web_search_tool_result block's content, sent back by a client, as the tool response the model reads:
    each item's title, URL and the readable text it carries."""
    if isinstance(content, dict):
        code = content.get("error_code") if content.get("type") == "web_search_tool_result_error" else None
        return f"Web search failed: {code}." if code else "No results."
    out = []
    for i, item in enumerate(content if isinstance(content, list) else [], 1):
        if not isinstance(item, dict):
            continue
        line = f"[{i}] " + str(item.get("title") or "").strip()
        if item.get("url"):
            line += f"\n{item['url']}"
        text = item.get("encrypted_content")
        if isinstance(text, str) and text.strip():
            line += "\n" + text.strip()
        out.append(line.rstrip())
    return "\n".join(out) if out else "No results."