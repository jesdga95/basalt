"""Static self-signed ECDSA P-256 test certificate/key pairs (SANs: localhost, 127.0.0.1, ::1; valid 2025-2049)."""
from __future__ import annotations

import itertools

# Two distinct test-only self-signed pairs so tests needing a mismatched key or two-cert chain never reuse a key.
_PAIRS: tuple[tuple[bytes, bytes], ...] = (
    (
        b"-----BEGIN CERTIFICATE-----\n"
        b"MIIBrjCCAVSgAwIBAgIQKrUO4MPhCu8s2rKEaTWCtTAKBggqhkjOPQQDAjAWMRQw\n"
        b"EgYDVQQDEwtCYXNhbHQgVGVzdDAeFw0yNTAxMDEwMDAwMDBaFw00OTEyMzEyMzU5\n"
        b"NTlaMBYxFDASBgNVBAMTC0Jhc2FsdCBUZXN0MFkwEwYHKoZIzj0CAQYIKoZIzj0D\n"
        b"AQcDQgAETsRwz3MKEIOc9KhUfWoO/9ux61ne715VfA71fKVUJ7Ke0wlwHBf3Jt8n\n"
        b"0lYMrWni87Ku/h7+LwDdDw9IJZ1hrKOBgzCBgDAMBgNVHRMBAf8EAjAAMA4GA1Ud\n"
        b"DwEB/wQEAwIFoDATBgNVHSUEDDAKBggrBgEFBQcDATAdBgNVHQ4EFgQUu8gYpAaj\n"
        b"dxbT7lL/dZaCMX4xnAgwLAYDVR0RBCUwI4IJbG9jYWxob3N0hwR/AAABhxAAAAAA\n"
        b"AAAAAAAAAAAAAAABMAoGCCqGSM49BAMCA0gAMEUCIQCZh1iEqbmtMFFJijbO0DHH\n"
        b"eo6lWdtNEySeA6e9yIhd9wIgZY1BOvL8BkUcgoG5WoXZQ5TiSGgEiZoASHiwI2SJ\n"
        b"Kgk=\n"
        b"-----END CERTIFICATE-----\n",
        b"-----BEGIN PRIVATE KEY-----\n"
        b"MIGTAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBHkwdwIBAQQgBNjidFwC7Nt8avad\n"
        b"cvMrN7koV8bagFCUi2YcVOHqJX+gCgYIKoZIzj0DAQehRANCAAROxHDPcwoQg5z0\n"
        b"qFR9ag7/27HrWd7vXlV8DvV8pVQnsp7TCXAcF/cm3yfSVgytaeLzsq7+Hv4vAN0P\n"
        b"D0glnWGs\n"
        b"-----END PRIVATE KEY-----\n",
    ),
    (
        b"-----BEGIN CERTIFICATE-----\n"
        b"MIIBrzCCAVSgAwIBAgIQVV0HnmGIbv1mh8o+yMWt9TAKBggqhkjOPQQDAjAWMRQw\n"
        b"EgYDVQQDEwtCYXNhbHQgVGVzdDAeFw0yNTAxMDEwMDAwMDBaFw00OTEyMzEyMzU5\n"
        b"NTlaMBYxFDASBgNVBAMTC0Jhc2FsdCBUZXN0MFkwEwYHKoZIzj0CAQYIKoZIzj0D\n"
        b"AQcDQgAENqq8CpdHJCWF2eVN9IM7rYgVQwC/pJ254BfFNufIB7SEt81BQmYZ2NiQ\n"
        b"rJawSH84E9u8C29kV/3qv+mM8SiL9qOBgzCBgDAMBgNVHRMBAf8EAjAAMA4GA1Ud\n"
        b"DwEB/wQEAwIFoDATBgNVHSUEDDAKBggrBgEFBQcDATAdBgNVHQ4EFgQU9uCtjNlT\n"
        b"iJJyxI8h+iMzMi9fAVYwLAYDVR0RBCUwI4IJbG9jYWxob3N0hwR/AAABhxAAAAAA\n"
        b"AAAAAAAAAAAAAAABMAoGCCqGSM49BAMCA0kAMEYCIQDCb9HqBnr2rww2YxcHwCZm\n"
        b"YHpsb8vESxSP/Lj2VGeqigIhAPkxOTIOTjXjCYBMn+IIRK5MpBEbvmzEJrIL9S4S\n"
        b"O7Zc\n"
        b"-----END CERTIFICATE-----\n",
        b"-----BEGIN PRIVATE KEY-----\n"
        b"MIGTAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBHkwdwIBAQQg+ZZ6zlGgAcKvSqWl\n"
        b"Ombr5hvN9aqCC8QcuzoTVGxm3qSgCgYIKoZIzj0DAQehRANCAAQ2qrwKl0ckJYXZ\n"
        b"5U30gzutiBVDAL+knbngF8U258gHtIS3zUFCZhnY2JCslrBIfzgT27wLb2RX/eq/\n"
        b"6YzxKIv2\n"
        b"-----END PRIVATE KEY-----\n",
    ),
)
_NEXT = itertools.count()


def generate_self_signed_cert(dns_names=("localhost",), ip_addrs=("127.0.0.1", "::1")) -> tuple[bytes, bytes]:
    """Return a self-signed (cert_pem, key_pem) test fixture pair; consecutive calls return distinct pairs."""
    return _PAIRS[next(_NEXT) % len(_PAIRS)]
