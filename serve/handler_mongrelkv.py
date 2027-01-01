"""MongrelKV resident page registration and deletion routes for the HTTP handler."""
from __future__ import annotations

import base64
from urllib.parse import parse_qs, unquote, urlsplit

from serve.api.mongrelkv import tenant_from_headers


def mongrelkv_routes(router):
    """The mixin over make_handler's router for /v1/mongrelkv/pages routes."""

    class MongrelKvRoutes:
        def _mongrelkv_register_page(self, req: dict):
            if not isinstance(req, dict):
                raise ValueError("mongrel_kv: request body must be a JSON object")
            b64 = req.get("page_b64") or req.get("page_base64")
            if not isinstance(b64, str) or not b64:
                raise ValueError("mongrel_kv: page_b64 is required")
            try:
                raw = base64.b64decode(b64.encode("ascii"), validate=True)
            except Exception:
                raise ValueError("mongrel_kv: invalid RFC 4648 base64 payload") from None
            hdr_tenant = tenant_from_headers(self.headers)
            raw_bt = req.get("tenant_id")
            body_tenant = "" if raw_bt is None else raw_bt
            if not isinstance(body_tenant, str):
                raise ValueError("mongrel_kv: tenant_id must be a string")
            if hdr_tenant and body_tenant and hdr_tenant != body_tenant:
                raise ValueError("mongrel_kv: X-Tenant-Id conflicts with tenant_id")
            tenant = hdr_tenant or body_tenant
            dialect = str(getattr(getattr(self.svc, "dialect", None), "name", "") or "").lower()
            entry = self.svc.mongrel_kv_pages.register(
                raw, tenant_id=tenant, config=getattr(self.svc, "mongrel_kv", None),
                handle=req.get("handle"), dialect_name=dialect,
            )
            self._json(200, {
                "handle": entry.handle, "format": entry.page_format, "sha256": entry.sha256,
                "crc32": f"{entry.crc32:08x}", "n_tokens": entry.n_tokens, "bytes": len(entry.raw_bytes),
            })

        def _mongrelkv_delete_page(self, path: str):
            handle = unquote(path[len("/v1/mongrelkv/pages/"):])
            q_model = (parse_qs(urlsplit(self.path).query).get("model") or [None])[0] or self.headers.get("X-Model")
            svc = router.service_for(q_model) if q_model else router.shown()
            if svc is None:
                return self._unknown_model(path, q_model)
            if not getattr(svc, "mongrel_kv", None) or not svc.mongrel_kv.allow_inline:
                return self._json(400, {"error": {"type": "invalid_request_error",
                                                   "message": "mongrel_kv: resident page cache disabled"}})
            try:
                tenant = tenant_from_headers(self.headers)
            except ValueError as e:
                return self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            if not svc.mongrel_kv_pages.delete(tenant, handle):
                return self._json(404, {"error": {"type": "invalid_request_error", "message": "page handle not found"}})
            return self._json(200, {"deleted": True, "handle": handle})

    return MongrelKvRoutes
