//! Outbound networking: direct TLS or an HTTP CONNECT proxy.
//!
//! Connections are established under a validated policy, not a hardcoded
//! path. With no proxy configured the client connects directly; with a
//! proxy URL it tunnels through HTTP CONNECT, sending a
//! `Proxy-Authorization` header only when the URL carries credentials.
//! A malformed proxy URL is a configuration error: it fails fast with an
//! actionable message instead of being retried until a deadline.
//!
//! A proxy may forward the destination's first bytes in the same TCP
//! segment as its CONNECT response. Those bytes are the start of the
//! tunnel (for TLS, the ServerHello), so the stream handed to the TLS
//! handshake carries any bytes read past the response header in a
//! [`PrefixedStream`] instead of discarding them.

use std::error::Error;
use std::fmt;
use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use rustls::pki_types::ServerName;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::TcpStream;

/// How outbound TCP connections are established.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProxyConfig {
    /// Connect straight to the destination.
    Direct,
    /// Tunnel through an HTTP CONNECT proxy. `auth` holds the raw
    /// `user:pass` pair and is present only when the URL carries it.
    Http {
        host: String,
        port: u16,
        auth: Option<String>,
    },
}

/// A proxy configuration problem. Retrying a bad config until a session
/// deadline only burns the recording window, so callers fail fast on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid proxy configuration: {}", self.0)
    }
}

impl Error for ConfigError {}

impl ProxyConfig {
    /// Parse a proxy URL of the form `http://[user:pass@]host:port`.
    /// `None` or blank means direct. Credentials never appear in errors:
    /// no error message interpolates the supplied URL or any part of it.
    ///
    /// Scheme table:
    /// - `http://`: supported. Plaintext TCP CONNECT tunnel; TLS is
    ///   established to the destination after CONNECT.
    /// - `https://`: rejected. TLS to the proxy is not supported; use
    ///   `http://` for the proxy URL.
    /// - anything else: rejected as an unsupported scheme.
    pub fn parse(url: Option<&str>) -> Result<Self, ConfigError> {
        let url = match url {
            None => return Ok(ProxyConfig::Direct),
            Some(u) if u.trim().is_empty() => return Ok(ProxyConfig::Direct),
            Some(u) => u.trim(),
        };
        if url.starts_with("https://") {
            return Err(ConfigError(
                "https:// proxy URLs are not supported: TLS to the proxy is not \
                 implemented and the CONNECT tunnel is plaintext TCP. Use \
                 http://host:port for the proxy (TLS is established to the \
                 destination after CONNECT) or unset https_proxy for a direct \
                 connection"
                    .to_string(),
            ));
        }
        let without_scheme = url.strip_prefix("http://").ok_or_else(|| {
            ConfigError(
                "proxy URL scheme is not supported; only http:// proxy URLs are \
                 supported. Either set the proxy URL to http://host:port or unset \
                 https_proxy for a direct connection"
                    .to_string(),
            )
        })?;
        let (auth, hostport) = match without_scheme.split_once('@') {
            Some((a, h)) if !a.is_empty() => (Some(a.to_string()), h),
            _ => (None, without_scheme),
        };
        let (host, port) = hostport.split_once(':').ok_or_else(|| {
            ConfigError("proxy URL has no port; expected http://[user:pass@]host:port".to_string())
        })?;
        if host.is_empty() {
            return Err(ConfigError(
                "proxy URL has no host; expected http://[user:pass@]host:port".to_string(),
            ));
        }
        let port: u16 = port.parse().map_err(|_| {
            ConfigError(
                "proxy port is not a number; expected http://[user:pass@]host:port".to_string(),
            )
        })?;
        Ok(ProxyConfig::Http {
            host: host.to_string(),
            port,
            auth,
        })
    }

    /// Read the standard proxy env vars (`https_proxy` / `HTTPS_PROXY`).
    /// Absent or blank means direct.
    pub fn from_env() -> Result<Self, ConfigError> {
        let url = std::env::var("https_proxy")
            .or_else(|_| std::env::var("HTTPS_PROXY"))
            .ok();
        Self::parse(url.as_deref())
    }

    /// One-line description safe for logs: credentials are never shown.
    pub fn describe(&self) -> String {
        match self {
            ProxyConfig::Direct => "direct".to_string(),
            ProxyConfig::Http { host, port, auth } => {
                if auth.is_some() {
                    format!("proxy {host}:{port} (credentials redacted)")
                } else {
                    format!("proxy {host}:{port} (no credentials)")
                }
            }
        }
    }
}

/// A stream that replays `prefix` bytes before reading from the inner
/// stream. The CONNECT handshake reads the proxy response header from
/// the socket, and a single read can return header and tunnel bytes
/// together; the tunnel bytes become the prefix, so the next reader
/// (the TLS handshake) sees the tunnel from its first byte. Writes go
/// straight to the inner stream.
#[derive(Debug)]
pub struct PrefixedStream<S> {
    prefix: Vec<u8>,
    prefix_pos: usize,
    inner: S,
}

impl<S> PrefixedStream<S> {
    /// Wrap `inner`, serving `prefix` first on reads.
    pub fn new(prefix: Vec<u8>, inner: S) -> Self {
        Self {
            prefix,
            prefix_pos: 0,
            inner,
        }
    }

    /// Prefix bytes not yet consumed by a reader.
    pub fn buffered_len(&self) -> usize {
        self.prefix.len() - self.prefix_pos
    }

    /// The wrapped stream. Any unconsumed prefix bytes are dropped,
    /// so callers that need them read them first.
    pub fn into_inner(self) -> S {
        self.inner
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for PrefixedStream<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.prefix_pos < self.prefix.len() {
            let available = &self.prefix[self.prefix_pos..];
            let n = available.len().min(buf.remaining());
            buf.put_slice(&available[..n]);
            self.prefix_pos += n;
            if self.prefix_pos == self.prefix.len() {
                // Release the header buffer once it is drained.
                self.prefix = Vec::new();
                self.prefix_pos = 0;
            }
            return Poll::Ready(Ok(()));
        }
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for PrefixedStream<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write_vectored(cx, bufs)
    }
}

/// Locate the end of a CONNECT response header in `head`. Returns the
/// status code and the offset of the first tunnel byte when the full
/// header is present, or `None` while more header bytes are needed.
/// Both CRLF and bare LF header terminators are accepted.
fn connect_response(head: &[u8]) -> Option<(u16, usize)> {
    let crlf = head
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|i| (i, i + 4));
    let lf = head
        .windows(2)
        .position(|w| w == b"\n\n")
        .map(|i| (i, i + 2));
    let (header_end, tunnel_start) = match (crlf, lf) {
        (Some(c), Some(l)) => {
            if c.0 <= l.0 {
                c
            } else {
                l
            }
        }
        (Some(c), None) => c,
        (None, Some(l)) => l,
        (None, None) => return None,
    };
    let status_line = String::from_utf8_lossy(&head[..header_end]);
    let mut parts = status_line.lines().next().unwrap_or("").split_whitespace();
    let version = parts.next().unwrap_or("");
    let code: u16 = parts.next().and_then(|c| c.parse().ok()).unwrap_or(0);
    if !version.starts_with("HTTP/1.") || code == 0 {
        // A complete but unparseable header is a refusal, reported
        // with its status line by the caller.
        return Some((0, tunnel_start));
    }
    Some((code, tunnel_start))
}

/// TCP stream to `host:port`, directly or via an HTTP CONNECT proxy.
/// Any tunnel bytes that arrived with the CONNECT response are kept
/// as the returned stream's prefix.
async fn tcp_stream(
    host: &str,
    port: u16,
    proxy: &ProxyConfig,
) -> Result<PrefixedStream<TcpStream>, Box<dyn Error>> {
    match proxy {
        ProxyConfig::Direct => Ok(PrefixedStream::new(
            Vec::new(),
            TcpStream::connect((host, port)).await?,
        )),
        ProxyConfig::Http {
            host: phost,
            port: pport,
            auth,
        } => {
            let mut stream = TcpStream::connect((phost.as_str(), *pport)).await?;
            let mut req = format!("CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n");
            if let Some(creds) = auth {
                let encoded = base64::Engine::encode(
                    &base64::engine::general_purpose::STANDARD,
                    creds.as_bytes(),
                );
                req.push_str(&format!("Proxy-Authorization: Basic {encoded}\r\n"));
            }
            req.push_str("Connection: keep-alive\r\n\r\n");
            stream.write_all(req.as_bytes()).await?;
            let mut buf = vec![0u8; 4096];
            let mut head = Vec::new();
            let (code, tunnel_start) = loop {
                let n = stream.read(&mut buf).await?;
                if n == 0 {
                    return Err("proxy closed the CONNECT tunnel".into());
                }
                head.extend_from_slice(&buf[..n]);
                if let Some(parsed) = connect_response(&head) {
                    break parsed;
                }
                if head.len() > 8192 {
                    return Err("proxy CONNECT response too large".into());
                }
            };
            if tunnel_start > 8192 {
                return Err("proxy CONNECT response too large".into());
            }
            // Any 2xx status establishes the tunnel (RFC 9110); the
            // previous check accepted only exactly 200.
            if !(200..300).contains(&code) {
                let status = String::from_utf8_lossy(&head);
                return Err(format!(
                    "proxy refused CONNECT to {host}:{port}: {}",
                    status.lines().next().unwrap_or("")
                )
                .into());
            }
            let leftover = head.split_off(tunnel_start);
            Ok(PrefixedStream::new(leftover, stream))
        }
    }
}

/// TLS stream to `host:443`, ready for a websocket handshake.
/// The connection policy is validated up front so a bad proxy URL fails
/// here instead of somewhere downstream.
pub async fn tls_stream(
    host: &str,
) -> Result<tokio_rustls::client::TlsStream<PrefixedStream<TcpStream>>, Box<dyn Error>> {
    let proxy = ProxyConfig::from_env().map_err(|e| Box::new(e) as Box<dyn Error>)?;
    let tcp = tcp_stream(host, 443, &proxy).await?;
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13, &rustls::version::TLS12])?
        .with_root_certificates(roots)
        .with_no_client_auth();
    let connector = tokio_rustls::TlsConnector::from(Arc::new(config));
    let server_name = ServerName::try_from(host.to_string())?;
    Ok(connector.connect(server_name, tcp).await?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::net::TcpListener;

    #[test]
    fn parse_direct_when_absent_or_blank() {
        assert_eq!(ProxyConfig::parse(None), Ok(ProxyConfig::Direct));
        assert_eq!(ProxyConfig::parse(Some("")), Ok(ProxyConfig::Direct));
        assert_eq!(ProxyConfig::parse(Some("   ")), Ok(ProxyConfig::Direct));
    }

    #[test]
    fn parse_proxy_without_auth() {
        assert_eq!(
            ProxyConfig::parse(Some("http://proxy.internal:8080")),
            Ok(ProxyConfig::Http {
                host: "proxy.internal".to_string(),
                port: 8080,
                auth: None,
            })
        );
    }

    #[test]
    fn parse_proxy_with_auth() {
        assert_eq!(
            ProxyConfig::parse(Some("http://user:pass@proxy.internal:8080")),
            Ok(ProxyConfig::Http {
                host: "proxy.internal".to_string(),
                port: 8080,
                auth: Some("user:pass".to_string()),
            })
        );
    }

    #[test]
    fn parse_rejects_bad_urls_with_actionable_errors() {
        for bad in [
            "socks5://proxy:8080",
            "proxy:8080",
            "http://proxy",
            "http://:8080",
            "http://proxy:notaport",
            "http://",
        ] {
            let err = ProxyConfig::parse(Some(bad)).expect_err("should reject");
            let msg = err.to_string();
            assert!(
                msg.starts_with("invalid proxy configuration: "),
                "actionable prefix, got: {msg}"
            );
        }
    }

    #[test]
    fn describe_redacts_credentials() {
        // A URL can be syntactically fine yet must never surface its
        // credentials in describe() output.
        let cfg = ProxyConfig::parse(Some("http://alice:s3cret@proxy:3128")).unwrap();
        let desc = cfg.describe();
        assert!(!desc.contains("s3cret"), "password redacted: {desc}");
        assert!(!desc.contains("alice"), "username redacted: {desc}");
        assert!(desc.contains("credentials redacted"));
    }

    #[test]
    fn describe_direct_and_anonymous() {
        assert_eq!(ProxyConfig::Direct.describe(), "direct");
        let cfg = ProxyConfig::parse(Some("http://proxy:8080")).unwrap();
        assert!(cfg.describe().contains("no credentials"));
    }

    /// A fake HTTP CONNECT proxy: captures the request, then answers `status`.
    async fn fake_proxy(status: &'static str) -> (u16, Arc<Mutex<Option<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let seen_clone = seen.clone();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let mut head = Vec::new();
            loop {
                let n = sock.read(&mut buf).await.unwrap();
                if n == 0 {
                    break;
                }
                head.extend_from_slice(&buf[..n]);
                if head.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            *seen_clone.lock().unwrap() = Some(String::from_utf8_lossy(&head).to_string());
            sock.write_all(status.as_bytes()).await.unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        });
        (port, seen)
    }

    #[tokio::test]
    async fn direct_tcp_reaches_local_endpoint() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let accept = tokio::spawn(async move { listener.accept().await.unwrap() });
        let stream = tcp_stream("127.0.0.1", port, &ProxyConfig::Direct)
            .await
            .expect("direct connect");
        assert!(accept.await.is_ok());
        drop(stream);
    }

    #[tokio::test]
    async fn proxy_tunnel_sends_auth_header() {
        let (port, seen) = fake_proxy("HTTP/1.1 200 OK\r\n\r\n").await;
        let proxy = ProxyConfig::Http {
            host: "127.0.0.1".to_string(),
            port,
            auth: Some("user:pass".to_string()),
        };
        let _stream = tcp_stream("example.com", 443, &proxy)
            .await
            .expect("tunnel");
        let req = seen.lock().unwrap().clone().expect("proxy saw a request");
        assert!(
            req.starts_with("CONNECT example.com:443 "),
            "tunnels the target: {req}"
        );
        let want = base64::Engine::encode(
            &base64::engine::general_purpose::STANDARD,
            "user:pass".as_bytes(),
        );
        assert!(
            req.contains(&format!("Proxy-Authorization: Basic {want}\r\n")),
            "auth header present: {req}"
        );
    }

    #[tokio::test]
    async fn proxy_tunnel_omits_auth_header_without_credentials() {
        let (port, seen) = fake_proxy("HTTP/1.1 200 OK\r\n\r\n").await;
        let proxy = ProxyConfig::Http {
            host: "127.0.0.1".to_string(),
            port,
            auth: None,
        };
        let _stream = tcp_stream("example.com", 443, &proxy)
            .await
            .expect("tunnel");
        let req = seen.lock().unwrap().clone().expect("proxy saw a request");
        assert!(req.starts_with("CONNECT example.com:443 "));
        assert!(
            !req.contains("Proxy-Authorization"),
            "no auth header without credentials: {req}"
        );
    }

    #[tokio::test]
    async fn proxy_tunnel_preserves_bytes_coalesced_with_connect_response() {
        // A proxy may forward the destination's first bytes (the TLS
        // ServerHello) in the same TCP segment as its CONNECT
        // response. Those bytes belong to the tunnel, not the header:
        // dropping them corrupts the TLS handshake that follows.
        let payload = b"first-tunnel-bytes";
        let (port, _) = fake_proxy(
            "HTTP/1.1 200 Connection Established\r\nProxy-Agent: test\r\n\r\nfirst-tunnel-bytes",
        )
        .await;
        let proxy = ProxyConfig::Http {
            host: "127.0.0.1".to_string(),
            port,
            auth: None,
        };
        let mut stream = tcp_stream("example.com", 443, &proxy)
            .await
            .expect("tunnel");
        let mut got = vec![0u8; payload.len()];
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            stream.read_exact(&mut got),
        )
        .await
        .expect("coalesced tunnel bytes must not be discarded")
        .expect("read coalesced tunnel bytes");
        assert_eq!(&got, payload);
    }

    #[tokio::test]
    async fn proxy_tunnel_accepts_any_2xx_and_split_response() {
        // The header arrives in pieces and the tunnel bytes after it;
        // a 201 status establishes the tunnel just as 200 does.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let mut head = Vec::new();
            while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = sock.read(&mut buf).await.unwrap();
                if n == 0 {
                    return;
                }
                head.extend_from_slice(&buf[..n]);
            }
            sock.write_all(b"HTTP/1.1 201 Created\r\n").await.unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            sock.write_all(b"\r\nsplit-tunnel-bytes").await.unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        });
        let proxy = ProxyConfig::Http {
            host: "127.0.0.1".to_string(),
            port,
            auth: None,
        };
        let mut stream = tcp_stream("example.com", 443, &proxy)
            .await
            .expect("201 establishes the tunnel");
        let mut got = vec![0u8; 18];
        stream.read_exact(&mut got).await.expect("tunnel bytes");
        assert_eq!(&got, b"split-tunnel-bytes");
    }

    #[tokio::test]
    async fn prefixed_stream_drains_prefix_then_inner_and_writes_through() {
        let (mut peer, inner) = tokio::io::duplex(64);
        peer.write_all(b"inner-bytes").await.unwrap();
        let mut stream = PrefixedStream::new(b"prefix-".to_vec(), inner);
        assert_eq!(stream.buffered_len(), 7);
        // Reads smaller than the prefix drain it piece by piece, then
        // continue into the inner stream without a gap.
        let mut got = [0u8; 4];
        stream.read_exact(&mut got).await.unwrap();
        assert_eq!(&got, b"pref");
        assert_eq!(stream.buffered_len(), 3);
        let mut rest = vec![0u8; 14];
        stream.read_exact(&mut rest).await.unwrap();
        assert_eq!(&rest, b"ix-inner-bytes");
        assert_eq!(stream.buffered_len(), 0);
        stream.write_all(b"outbound").await.unwrap();
        let mut sent = [0u8; 8];
        peer.read_exact(&mut sent).await.unwrap();
        assert_eq!(&sent, b"outbound");
    }

    #[tokio::test]
    async fn proxy_refusal_is_an_error() {
        let (port, _) = fake_proxy("HTTP/1.1 407 Proxy Authentication Required\r\n\r\n").await;
        let proxy = ProxyConfig::Http {
            host: "127.0.0.1".to_string(),
            port,
            auth: None,
        };
        let err = tcp_stream("example.com", 443, &proxy)
            .await
            .expect_err("refused");
        assert!(
            err.to_string().contains("407"),
            "surfaces the refusal: {err}"
        );
    }
}
