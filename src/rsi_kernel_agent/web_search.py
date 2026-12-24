"""Opt-in web transport. Only public technical queries and source claims cross this boundary."""
import asyncio
import json
from hashlib import sha256
from html.parser import HTMLParser
from http.client import HTTPSConnection, HTTPException
import ipaddress
import re
import socket
from urllib.parse import urlencode, urljoin, urlsplit, urldefrag
import xml.etree.ElementTree as ET

from .discovery import _MAX_READS, _public_url, _MAX_SOURCE_CHARS

_INDEX = 'https://docs.jax.dev/en/latest/pallas/index.html'
_FEED = 'https://www.bing.com/search?'
_SEARCH_HOSTS = {'www.bing.com', 'cn.bing.com'}
_SOURCES = {'docs.jax.dev', 'arxiv.org', 'openxla.org', 'cloud.google.com'}
_AUX = {'api.openalex.org'}
_MAX_BYTES = 2 * 1024 * 1024


def _checked(url, hosts):
    parts = urlsplit(_public_url(url))
    if (parts.scheme != 'https' or parts.netloc not in hosts or len(url) > 2048
            or any(c.isspace() or ord(c) < 32 for c in url) or '\\' in url):
        raise ValueError('Unsupported public endpoint')
    return parts


def _fetch(url):
    """Pin a public DNS answer for the socket, retain hostname verification and TLS SNI."""
    hosts = _SEARCH_HOSTS if urlsplit(url).hostname in _SEARCH_HOSTS else _AUX if urlsplit(url).hostname in _AUX else _SOURCES
    for _ in range(3):
        parts = _checked(url, hosts)
        host = parts.hostname
        ips = [ipaddress.ip_address(a[4][0]) for a in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)]
        if not ips or not all(ip.is_global and not ip.is_multicast for ip in ips):
            raise ValueError('Non-public DNS response')
        address = str(min(ips, key=lambda ip: ip.version))
        conn = HTTPSConnection(host, timeout=10)
        try:
            with socket.create_connection((address, 443), timeout=10) as sock:
                conn.sock = conn._context.wrap_socket(sock, server_hostname=host)
                target = parts.path or '/'
                if parts.query:
                    target += '?' + parts.query
                conn.request('GET', target, headers={'User-Agent': 'RSI-Knowledge/1.0', 'Accept-Encoding': 'identity'})
                with conn.getresponse() as response:
                    if response.status in (301, 302, 303, 307, 308) and hosts == _SEARCH_HOSTS:
                        url = urljoin(url, response.getheader('Location') or '')
                        continue
                    if response.status != 200 or response.getheader('Content-Encoding', 'identity') != 'identity':
                        raise ValueError(f'HTTP {response.status}')
                    expected = response.length
                    body = response.read(_MAX_BYTES + 1)
                    if len(body) > _MAX_BYTES or (expected is not None and len(body) != expected):
                        raise ValueError('Oversize or incomplete response')
                    return body
        finally:
            conn.close()
    raise ValueError('Too many search redirects')


class _Text(HTMLParser):
    def __init__(self, raw):
        super().__init__()
        self.links, self.title, self.body, self.main = {}, [], [], []
        self.ignore, self.in_main, self.in_title, self.href = 0, False, False, None
        self.feed(raw.decode('utf-8-sig'))
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style', 'nav', 'footer', 'noscript', 'svg'):
            self.ignore += 1
        if tag in ('main', 'article') or dict(attrs).get('role') == 'main':
            self.in_main = True
        if tag == 'title':
            self.in_title = True
        if tag == 'a':
            self.href = dict(attrs).get('href')

    def handle_endtag(self, tag):
        if tag in ('script', 'style', 'nav', 'footer', 'noscript', 'svg'):
            self.ignore = max(0, self.ignore - 1)
        if tag in ('main', 'article'):
            self.in_main = False
        if tag == 'title':
            self.in_title = False
        if tag == 'a':
            self.href = None

    def handle_data(self, data):
        if self.href and data.strip():
            self.links.setdefault(self.href, data.strip())
        if self.ignore:
            return
        if self.in_title:
            self.title.append(data)
        else:
            self.body.append(data)
            if self.in_main:
                self.main.append(data)


def _terms(text):
    return set(re.findall(r'[a-z0-9]{3,}', text.lower())) - {'jax', 'pallas', 'tpu', 'the', 'and'}


class _Abstract(HTMLParser):
    """Accept one complete arXiv abstract. Inline tags do not delimit a quote."""
    def __init__(self, raw):
        super().__init__()
        self.depth = self.ignore = 0
        self.parts, self.title = [], []
        self.in_title = self.closed = False
        self.feed(raw.decode('utf-8-sig'))
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style', 'noscript'):
            self.ignore += 1
        if self.ignore:
            return
        if tag == 'title':
            self.in_title = True
        if tag == 'blockquote':
            if 'abstract' in (dict(attrs).get('class') or '').split():
                if self.depth or self.closed:
                    raise ValueError('Ambiguous abstract')
                self.depth = 1
            elif self.depth:
                self.depth += 1

    def handle_endtag(self, tag):
        if tag in ('script', 'style', 'noscript'):
            self.ignore = max(0, self.ignore - 1)
        if self.ignore:
            return
        if tag == 'title':
            self.in_title = False
        if tag == 'blockquote' and self.depth:
            self.depth -= 1
            self.closed = self.depth == 0

    def handle_data(self, data):
        if self.ignore:
            return
        if self.in_title:
            self.title.append(data)
        if self.depth:
            self.parts.append(data)


def _abstract_page(raw):
    page = _Abstract(raw)
    content = ' '.join(' '.join(page.parts).split())
    if not page.closed or not content.removeprefix('Abstract:').strip():
        raise ValueError('Missing or incomplete abstract')
    return ' '.join(' '.join(page.title).split()), content


class PublicWebSearch:
    """Search Bing RSS, OpenAlex and the live Pallas table of contents. Cache within one host run."""
    def __init__(self, *, fetch=_fetch):
        self.fetch = fetch
        self.index = None
        self.pages = {}

    def _docs(self, query):
        if self.index is None:
            raw = self.fetch(_INDEX)
            self.index = (_Text(raw).links, sha256(raw).hexdigest())
        terms = _terms(query)
        ranked = {}
        for path, title in self.index[0].items():
            if not re.fullmatch(r'tpu/[a-z0-9_]+\.html', path):
                continue
            score = len(terms & _terms(title + ' ' + path))
            if score:
                ranked[urljoin(_INDEX, path)] = (score, title)
        return [dict(url=url, title=ranked[url][1], origin='jax_index')
                for url in sorted(ranked, key=lambda u: (-ranked[u][0], u))], self.index[1]

    def _openalex(self, query):
        url = 'https://api.openalex.org/works?' + urlencode({
            'search': query, 'per_page': 20,
            'select': 'title,locations',
        })
        raw = self.fetch(url)
        data = json.loads(raw)
        rows = []
        seen = set()
        for work in data.get('results', []):
            title = work.get('title')
            for location in work.get('locations') or []:
                landing = (location or {}).get('landing_page_url') or ''
                landing = landing.replace('http://arxiv.org/', 'https://arxiv.org/')
                if re.fullmatch(r'https://arxiv\.org/abs/[0-9]{4}\.[0-9]{4,5}', landing):
                    if landing not in seen and type(title) is str and title.strip():
                        rows.append(dict(url=landing, title=title[:300], origin='openalex'))
                        seen.add(landing)
                    break
        return rows, sha256(raw).hexdigest()

    def _rss(self, query):
        raw = self.fetch(_FEED + urlencode({'format': 'rss', 'q': query}))
        if b'<!DOCTYPE' in raw.upper():
            raise ValueError('Unexpected DTD')
        feed = ET.fromstring(raw)
        if feed.tag != 'rss' or feed.find('channel') is None:
            raise ValueError('Invalid feed')
        rows = []
        for item in feed.findall('channel/item')[:40]:
            title = (item.findtext('title') or '').strip()
            url = urldefrag((item.findtext('link') or '').strip())[0]
            try:
                _checked(url, _SOURCES)
            except ValueError:
                continue
            excerpt = (item.findtext('description') or '')[:500]
            if title and _terms(query) & _terms(title + ' ' + excerpt):
                rows.append(dict(url=url, title=title[:300], excerpt=excerpt, origin='bing_rss'))
        return rows, sha256(raw).hexdigest()

    def _read(self, url):
        _checked(url, _SOURCES)
        if url not in self.pages:
            raw = self.fetch(url)
            if urlsplit(url).hostname == 'arxiv.org' and urlsplit(url).path.startswith('/abs/'):
                title, content = _abstract_page(raw)
                scope = 'abstract'
            else:
                page = _Text(raw)
                title = ' '.join(' '.join(page.title).split())
                content = ' '.join(' '.join(page.main or page.body).split())
                scope = 'extracted_text'
            if not title or not content or len(content) > _MAX_SOURCE_CHARS or len(raw) > _MAX_BYTES:
                raise ValueError('No bounded article')
            n = len(content)
            self.pages[url] = dict(status='available', url=url, title=title[:300], content=content,
                                   revision=sha256(raw).hexdigest(), locator=f'chars:0:{n}',
                                   coverage=dict(scope=scope, read_chars=n, expected_chars=n, complete=True))
        return self.pages[url]

    async def __call__(self, operation, args):
        if operation == 'read':
            try:
                return await asyncio.to_thread(self._read, args['url'])
            except (OSError, HTTPException, ValueError) as error:
                return dict(status='unavailable', reason='Page read failed: ' + type(error).__name__)
        query, limit = args['query'], args['limit']
        if operation != 'search' or not 0 < len(query.strip()) <= 1000 or not 1 <= limit <= _MAX_READS:
            raise ValueError('Unsupported public query')
        replies = await asyncio.gather(asyncio.to_thread(self._docs, query),
                                       asyncio.to_thread(self._openalex, query),
                                       asyncio.to_thread(self._rss, query),
                                       return_exceptions=True)
        rows, engines = {}, {}
        for engine, reply in zip(('jax_index', 'openalex', 'bing_rss'), replies):
            if isinstance(reply, Exception):
                engines[engine] = dict(status='unavailable', reason=type(reply).__name__)
                continue
            results, digest = reply
            engines[engine] = dict(status='available', sha256=digest, matches=len(results))
            for row in results:
                rows.setdefault(row['url'], row)
        failures = sum(e['status'] != 'available' for e in engines.values())
        if failures == len(engines):
            return dict(status='unavailable', reason='Web searches failed', engines=engines)
        return dict(status='available', results=list(rows.values())[:limit], engines=engines, partial=bool(failures))
