"""Prefer a direct connection, then retry transport failures with the caller's proxy."""

from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener, getproxies


def open_public(request, timeout=90):
    try:
        return build_opener(ProxyHandler({})).open(request, timeout=timeout)
    except HTTPError as error:
        if error.code not in (403, 407, 429, 502, 503, 504) or not getproxies():
            raise
    except (URLError, TimeoutError, ConnectionError):
        if not getproxies():
            raise
    return build_opener().open(request, timeout=timeout)
