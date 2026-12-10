"""Require explicit external-transfer consent for non-loopback inference."""
import ipaddress
from urllib.parse import urlsplit


def validate_inference_url(url: str) -> None:
    from local_rag.permissions import load_permissions
    parsed = urlsplit(url)
    if parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('Inference endpoint must be an HTTP(S) URL without credentials')
    host = parsed.hostname.lower()
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host == 'localhost'
    if not local and not load_permissions().get('external_llm'):
        raise PermissionError('External AI access is off. Enable external data transfer before using a non-local model endpoint.')
