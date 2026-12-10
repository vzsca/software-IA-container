use std::{
    collections::HashMap,
    net::IpAddr,
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use reqwest::{Client, Url};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;

use crate::{
    chat::{ChatStreamEvent, InferenceBackend},
    storage::{Message, ModelRecord},
};

const MAX_RESPONSE_BYTES: usize = 1024 * 1024;
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(300);

/// Wait for the local inference server to finish loading its model.
/// Only the validated loopback endpoint is contacted; proxies and redirects
/// are disabled, and every individual request has a short timeout.
pub(crate) async fn wait_until_ready(endpoint: &str, timeout: Duration) -> Result<(), String> {
    if timeout.is_zero() {
        return Err("inference readiness timeout must be greater than zero".into());
    }
    let mut health_url = validate_loopback_endpoint(endpoint)?;
    health_url.set_path("/health");

    let client = Client::builder()
        .connect_timeout(Duration::from_secs(2))
        .timeout(Duration::from_secs(3))
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|error| format!("could not build inference health client: {error}"))?;

    let deadline = tokio::time::Instant::now() + timeout;
    let mut last_status = None;
    loop {
        let response = tokio::time::timeout_at(deadline, client.get(health_url.clone()).send())
            .await
            .map_err(|_| readiness_timeout_error(last_status))?;

        match response {
            Ok(response) if response.status().is_success() => return Ok(()),
            Ok(response) => last_status = Some(response.status()),
            Err(_) => {}
        }

        tokio::time::timeout_at(deadline, tokio::time::sleep(Duration::from_millis(250)))
            .await
            .map_err(|_| readiness_timeout_error(last_status))?;
    }
}

fn readiness_timeout_error(last_status: Option<reqwest::StatusCode>) -> String {
    match last_status {
        Some(status) => format!(
            "inference server did not become ready before the deadline (last HTTP status: {status})"
        ),
        None => "inference server did not become ready before the deadline".into(),
    }
}

/// OpenAI-compatible HTTP adapter for local inference servers such as
/// llama.cpp server. The endpoint must be an explicit loopback IP and port;
/// callers cannot use this adapter to make Core perform arbitrary HTTP calls.
#[derive(Clone)]
pub struct LocalOpenAiBackend {
    client: Client,
    endpoint: Url,
}

/// Routes chat requests to the ready inference instance registered for
/// the selected managed model. The endpoint is resolved from Core-owned
/// controller state on every request; callers cannot supply an arbitrary URL.
pub struct ManagedLocalOpenAiBackend {
    controller: Arc<crate::controller::RuntimeController>,
    clients: Mutex<HashMap<String, LocalOpenAiBackend>>,
}

impl ManagedLocalOpenAiBackend {
    pub(crate) fn new(controller: Arc<crate::controller::RuntimeController>) -> Self {
        Self {
            controller,
            clients: Mutex::new(HashMap::new()),
        }
    }
}

#[async_trait]
impl InferenceBackend for ManagedLocalOpenAiBackend {
    async fn generate(
        &self,
        model: &ModelRecord,
        context: &[Message],
        events: Option<mpsc::Sender<ChatStreamEvent>>,
    ) -> Result<String, String> {
        let endpoint = self
            .controller
            .inference_endpoint_for_model(&model.id)
            .map_err(|error| error.to_string())?
            .ok_or_else(|| {
                format!(
                    "model '{}' has no ready, managed inference instance",
                    model.id
                )
            })?;
        // Reuse each endpoint's reqwest client so repeated turns retain the
        // connection pool instead of rebuilding TLS/HTTP state per message.
        let backend = {
            let mut clients = self
                .clients
                .lock()
                .map_err(|_| "inference client cache is unavailable".to_owned())?;
            if let Some(backend) = clients.get(&endpoint) {
                backend.clone()
            } else {
                if clients.len() >= 16 {
                    clients.clear();
                }
                let backend = LocalOpenAiBackend::new(&endpoint)?;
                clients.insert(endpoint, backend.clone());
                backend
            }
        };
        backend.generate(model, context, events).await
    }
}

impl LocalOpenAiBackend {
    pub fn new(endpoint: &str) -> Result<Self, String> {
        Self::with_timeout(endpoint, DEFAULT_TIMEOUT)
    }

    pub fn with_timeout(endpoint: &str, timeout: Duration) -> Result<Self, String> {
        if timeout.is_zero() {
            return Err("inference timeout must be greater than zero".into());
        }
        let endpoint = validate_loopback_endpoint(endpoint)?;
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(timeout)
            // Do not let environment proxies or HTTP redirects route a
            // nominally local request to another host.
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|error| format!("could not build inference HTTP client: {error}"))?;

        Ok(Self { client, endpoint })
    }
}

#[async_trait]
impl InferenceBackend for LocalOpenAiBackend {
    async fn generate(
        &self,
        model: &ModelRecord,
        context: &[Message],
        events: Option<mpsc::Sender<ChatStreamEvent>>,
    ) -> Result<String, String> {
        let messages = context
            .iter()
            .map(|message| {
                if !matches!(message.role.as_str(), "system" | "user" | "assistant") {
                    return Err(format!("unsupported chat role '{}'", message.role));
                }
                Ok(json!({
                    "role": message.role,
                    "content": message.content
                }))
            })
            .collect::<Result<Vec<_>, String>>()?;

        let mut endpoint = self.endpoint.clone();
        endpoint.set_path("/v1/chat/completions");

        let response = self
            .client
            .post(endpoint)
            .json(&json!({
                "model": model.id,
                "messages": messages,
                "stream": true
            }))
            .send()
            .await
            .map_err(|error| format!("local inference request failed: {error}"))?;

        let status = response.status();
        if !status.is_success() {
            return Err(format!("local inference server returned HTTP {status}"));
        }

        if response
            .content_length()
            .is_some_and(|length| length > MAX_RESPONSE_BYTES as u64)
        {
            return Err("local inference response exceeded the 1 MiB limit".into());
        }

        let mut response_stream = response.bytes_stream();
        let mut pending = Vec::new();
        let mut event_data = Vec::new();
        let mut received_bytes = 0usize;
        let mut generated = String::new();
        let mut finished = false;

        while let Some(chunk) = response_stream.next().await {
            let chunk =
                chunk.map_err(|error| format!("could not read inference stream: {error}"))?;
            received_bytes = received_bytes.saturating_add(chunk.len());
            if received_bytes > MAX_RESPONSE_BYTES {
                return Err("local inference stream exceeded the 1 MiB limit".into());
            }
            pending.extend_from_slice(&chunk);

            while let Some(line) = take_sse_line(&mut pending, false) {
                finished =
                    process_sse_line(&line, &mut event_data, &mut generated, events.as_ref())
                        .await?;
                if finished {
                    break;
                }
            }

            if finished {
                break;
            }
            if pending.len() > MAX_RESPONSE_BYTES {
                return Err("local inference stream contained an oversized event".into());
            }
        }

        // Dispatch a final event even when the server closes without the
        // optional blank line after its last data field. A trailing CR is a
        // complete line ending at EOF, not an incomplete CRLF prefix.
        if !finished {
            while let Some(line) = take_sse_line(&mut pending, true) {
                finished =
                    process_sse_line(&line, &mut event_data, &mut generated, events.as_ref())
                        .await?;
                if finished {
                    break;
                }
            }
            if !finished && !pending.is_empty() {
                let line = std::mem::take(&mut pending);
                finished =
                    process_sse_line(&line, &mut event_data, &mut generated, events.as_ref())
                        .await?;
            }
            if !finished && !event_data.is_empty() {
                finished = process_sse_data(&event_data, &mut generated, events.as_ref()).await?;
            }
        }

        if !finished {
            return Err("local inference stream ended before the [DONE] terminator".into());
        }

        if generated.trim().is_empty() {
            return Err("local inference server returned an empty assistant message".into());
        }
        Ok(generated)
    }
}

/// Remove one complete SSE line from the pending byte buffer. CRLF is
/// treated as one delimiter; a CR at the end of a non-final chunk is held
/// until the next chunk determines whether it is CRLF or a CR-only delimiter.
fn take_sse_line(pending: &mut Vec<u8>, final_chunk: bool) -> Option<Vec<u8>> {
    let index = pending
        .iter()
        .position(|byte| matches!(byte, b'\r' | b'\n'))?;
    let delimiter = pending[index];
    if delimiter == b'\r' && index + 1 == pending.len() && !final_chunk {
        return None;
    }
    let width = if delimiter == b'\r' && pending.get(index + 1) == Some(&b'\n') {
        2
    } else {
        1
    };
    let line = pending[..index].to_vec();
    pending.drain(..index + width);
    Some(line)
}

async fn process_sse_line(
    line: &[u8],
    event_data: &mut Vec<u8>,
    generated: &mut String,
    events: Option<&mpsc::Sender<ChatStreamEvent>>,
) -> Result<bool, String> {
    if line.is_empty() {
        if event_data.is_empty() {
            return Ok(false);
        }
        let finished = process_sse_data(event_data, generated, events).await?;
        event_data.clear();
        return Ok(finished);
    }

    // SSE comments and fields other than data are intentionally ignored.
    if let Some(data) = line.strip_prefix(b"data:") {
        if !event_data.is_empty() {
            event_data.push(b'\n');
        }
        event_data.extend_from_slice(data.strip_prefix(b" ").unwrap_or(data));
        if event_data.len() > MAX_RESPONSE_BYTES {
            return Err("local inference stream contained an oversized event".into());
        }
    }
    Ok(false)
}

async fn process_sse_data(
    data: &[u8],
    generated: &mut String,
    events: Option<&mpsc::Sender<ChatStreamEvent>>,
) -> Result<bool, String> {
    let data = data.trim_ascii();
    if data == b"[DONE]" {
        return Ok(true);
    }
    if data.is_empty() {
        return Ok(false);
    }

    let payload: Value = serde_json::from_slice(data)
        .map_err(|error| format!("local inference stream returned invalid JSON: {error}"))?;
    if let Some(error) = payload.get("error") {
        return Err(format!("local inference server reported an error: {error}"));
    }
    let Some(token) = payload
        .pointer("/choices/0/delta/content")
        .and_then(Value::as_str)
    else {
        return Ok(false);
    };
    if token.is_empty() {
        return Ok(false);
    }
    if generated.len().saturating_add(token.len()) > MAX_RESPONSE_BYTES {
        return Err("generated assistant response exceeded the 1 MiB limit".into());
    }
    generated.push_str(token);
    if let Some(events) = events {
        events
            .send(ChatStreamEvent::Token {
                content: token.to_owned(),
            })
            .await
            .map_err(|_| "chat stream consumer disconnected".to_owned())?;
    }
    Ok(false)
}

fn validate_loopback_endpoint(endpoint: &str) -> Result<Url, String> {
    let url = Url::parse(endpoint)
        .map_err(|error| format!("invalid local inference endpoint: {error}"))?;

    if url.scheme() != "http"
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || !matches!(url.path(), "" | "/")
        || url.port().is_none()
    {
        return Err(
            "inference endpoint must be http://<loopback-ip>:<port> without credentials or path"
                .into(),
        );
    }

    let host = url
        .host_str()
        .ok_or_else(|| "inference endpoint is missing a host".to_owned())?;
    let host = host
        .strip_prefix('[')
        .and_then(|value| value.strip_suffix(']'))
        .unwrap_or(host);
    let ip = host
        .parse::<IpAddr>()
        .map_err(|_| "inference endpoint host must be a literal loopback IP address".to_owned())?;

    if !ip.is_loopback() {
        return Err("inference endpoint must use a loopback IP address".into());
    }

    Ok(url)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_only_explicit_loopback_http_endpoints() {
        assert!(validate_loopback_endpoint("http://127.0.0.1:8080").is_ok());
        assert!(validate_loopback_endpoint("http://[::1]:8080").is_ok());
        assert!(validate_loopback_endpoint("http://192.168.1.10:8080").is_err());
        assert!(validate_loopback_endpoint("https://127.0.0.1:8080").is_err());
        assert!(validate_loopback_endpoint("http://localhost:8080").is_err());
        assert!(validate_loopback_endpoint("http://127.0.0.1").is_err());
        assert!(validate_loopback_endpoint("http://127.0.0.1:8080/admin").is_err());
        assert!(validate_loopback_endpoint("http://user@127.0.0.1:8080").is_err());
        assert!(validate_loopback_endpoint("http://127.0.0.1:8080/?token=x").is_err());
    }

    #[test]
    fn rejects_zero_timeout() {
        assert!(LocalOpenAiBackend::with_timeout("http://127.0.0.1:8080", Duration::ZERO).is_err());
    }

    async fn serve_one_response(response: String) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();

        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 8192];
            let _ = stream.read(&mut request).await.unwrap();
            stream.write_all(response.as_bytes()).await.unwrap();
        });

        format!("http://{address}")
    }

    #[tokio::test]
    async fn openai_backend_posts_to_local_chat_completions_and_reads_response() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello from the local model\"}}]}\n",
            "\n",
            "data: [DONE]\n",
            "\n"
        );
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let endpoint = serve_one_response(response).await;
        let backend = LocalOpenAiBackend::with_timeout(&endpoint, Duration::from_secs(2)).unwrap();
        let model = ModelRecord {
            id: "test-model".into(),
            name: "Test model".into(),
            format: "gguf".into(),
            relative_path: "test-model.gguf".into(),
            size_bytes: 1,
            sha256: None,
            license: None,
            created_at: String::new(),
        };
        let context = [Message {
            id: "message-1".into(),
            conversation_id: "conversation-1".into(),
            sequence: 1,
            role: "user".into(),
            content: "Hello".into(),
            created_at: String::new(),
        }];

        let response = backend.generate(&model, &context, None).await.unwrap();
        assert_eq!(response, "Hello from the local model");
    }

    #[tokio::test]
    async fn openai_backend_handles_crlf_multiline_events_and_ignored_fields() {
        let body = concat!(
            ": keepalive\r\n",
            "event: message\r\n",
            "id: 42\r\n",
            "data: {\"choices\":[{\"delta\":\r\n",
            "data: {\"content\":\"Hello over CRLF\"}}]}\r\n",
            "\r\n",
            "data: [DONE]\r\n",
            "\r\n"
        );
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let endpoint = serve_one_response(response).await;
        let backend = LocalOpenAiBackend::with_timeout(&endpoint, Duration::from_secs(2)).unwrap();
        let model = ModelRecord {
            id: "test-model".into(),
            name: "Test model".into(),
            format: "gguf".into(),
            relative_path: "test-model.gguf".into(),
            size_bytes: 1,
            sha256: None,
            license: None,
            created_at: String::new(),
        };
        let context = [Message {
            id: "message-1".into(),
            conversation_id: "conversation-1".into(),
            sequence: 1,
            role: "user".into(),
            content: "Hello".into(),
            created_at: String::new(),
        }];

        let response = backend.generate(&model, &context, None).await.unwrap();
        assert_eq!(response, "Hello over CRLF");
    }

    #[tokio::test]
    async fn openai_backend_accepts_cr_only_sse_line_endings() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello over CR-only\"}}]}\r",
            "\r",
            "data: [DONE]\r",
            "\r"
        );
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let endpoint = serve_one_response(response).await;
        let backend = LocalOpenAiBackend::with_timeout(&endpoint, Duration::from_secs(2)).unwrap();
        let model = ModelRecord {
            id: "test-model".into(),
            name: "Test model".into(),
            format: "gguf".into(),
            relative_path: "test-model.gguf".into(),
            size_bytes: 1,
            sha256: None,
            license: None,
            created_at: String::new(),
        };
        let context = [Message {
            id: "message-1".into(),
            conversation_id: "conversation-1".into(),
            sequence: 1,
            role: "user".into(),
            content: "Hello".into(),
            created_at: String::new(),
        }];

        let response = backend.generate(&model, &context, None).await.unwrap();
        assert_eq!(response, "Hello over CR-only");
    }

    #[tokio::test]
    async fn openai_backend_rejects_streams_without_done_terminator() {
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n";
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let endpoint = serve_one_response(response).await;
        let backend = LocalOpenAiBackend::with_timeout(&endpoint, Duration::from_secs(2)).unwrap();
        let model = ModelRecord {
            id: "test-model".into(),
            name: "Test model".into(),
            format: "gguf".into(),
            relative_path: "test-model.gguf".into(),
            size_bytes: 1,
            sha256: None,
            license: None,
            created_at: String::new(),
        };
        let context = [Message {
            id: "message-1".into(),
            conversation_id: "conversation-1".into(),
            sequence: 1,
            role: "user".into(),
            content: "Hello".into(),
            created_at: String::new(),
        }];

        let error = backend.generate(&model, &context, None).await.unwrap_err();
        assert!(error.contains("[DONE]"));
    }

    #[tokio::test]
    async fn readiness_probe_accepts_a_successful_local_health_response() {
        let endpoint = serve_one_response(String::from(
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
        ))
        .await;

        wait_until_ready(&endpoint, Duration::from_secs(2))
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn readiness_probe_rejects_non_loopback_before_connecting() {
        let error = wait_until_ready("http://192.0.2.10:8080", Duration::from_secs(1))
            .await
            .unwrap_err();
        assert!(error.contains("loopback"));
    }

    #[tokio::test]
    async fn readiness_probe_rejects_zero_timeout() {
        assert!(
            wait_until_ready("http://127.0.0.1:8080", Duration::ZERO)
                .await
                .unwrap_err()
                .contains("greater than zero")
        );
    }
}
