use crate::{Permissions, embed::LentFiles, project::Host, schema::Access};
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};

const VERSION: &str = "2025-11-25";
const MAX_FRAME: u64 = 1024 * 1024;
#[derive(PartialEq)]
enum Phase {
    New,
    Negotiated,
    Ready,
}
/// One client's protocol state. The host it calls is passed to [`Server::dispatch`], so a
/// shared host can serve several clients, each with its own handshake, name and grant.
pub(crate) struct Server {
    phase: Phase,
    /// The name the client gave in `initialize`.
    client: Option<String>,
    /// What this client was launched to do; the host's own grant still applies.
    grant: Permissions,
}
pub(crate) fn error(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}
fn reply(id: &Value, result: Value) -> Value {
    json!({"jsonrpc":"2.0","id":id,"result":result})
}

impl Server {
    pub(crate) fn new(grant: Permissions) -> Self {
        Self {
            phase: Phase::New,
            client: None,
            grant,
        }
    }
    /// The name the client gave in `initialize`, or the host's rename of it.
    /// What this client was launched to do.
    pub(crate) fn grant(&self) -> Permissions {
        self.grant
    }
    pub(crate) fn client(&self) -> Option<&str> {
        self.client.as_deref()
    }
    /// Names this client otherwise from its next request on.
    pub(crate) fn rename(&mut self, name: String) {
        self.client = Some(name);
    }
    /// Answers one request from this client, calling `session` as this client: its name and
    /// grant are applied first.
    /// `files` is the project of a program lending its map, for a file action ([`crate::embed`]).
    fn dispatch(
        &mut self,
        session: &mut Host,
        request: Value,
        files: Option<&mut dyn LentFiles>,
    ) -> Option<Value> {
        session.set_grant(self.grant);
        if let Some(client) = &self.client {
            session.set_actor(client);
        }
        let id = request.get("id");
        let method = request.get("method").and_then(Value::as_str);
        if request.get("jsonrpc").and_then(Value::as_str) != Some("2.0")
            || method.is_none()
            || id.is_some_and(|v| !(v.is_string() || v.is_i64() || v.is_u64()))
        {
            return Some(error(&Value::Null, -32600, "Invalid JSON-RPC request"));
        }
        let method = method?;
        let Some(id) = id else {
            if method == "notifications/initialized" && self.phase == Phase::Negotiated {
                self.phase = Phase::Ready;
            }
            return None;
        };
        let params = request.get("params");
        let result = match method {
            "initialize" if self.phase == Phase::New => {
                let Some(params) = params else {
                    return Some(error(id, -32602, "Expected initialize parameters"));
                };
                let Some(client) = params["clientInfo"]["name"].as_str() else {
                    return Some(error(id, -32602, "Expected clientInfo.name"));
                };
                if !params["protocolVersion"].is_string()
                    || !params["capabilities"].is_object()
                    || !params["clientInfo"]["version"].is_string()
                {
                    return Some(error(
                        id,
                        -32602,
                        "Expected protocolVersion, capabilities, and clientInfo.version",
                    ));
                }
                session.set_actor(client);
                self.client = Some(client.to_owned());
                self.phase = Phase::Negotiated;
                json!({"protocolVersion":VERSION,"capabilities":{"tools":{"listChanged":true}},"serverInfo":{"name":"patina-mcp","version":env!("CARGO_PKG_VERSION")}})
            }
            "ping" => json!({}),
            _ if self.phase != Phase::Ready => {
                return Some(error(id, -32002, "Complete the initialize handshake first"));
            }
            "tools/list" => {
                let mut entries = Vec::new();
                for tool in session.tools() {
                    if (!session.writable() && matches!(tool.access, Access::Write))
                        || (!session.executable() && matches!(tool.access, Access::Execute))
                    {
                        continue;
                    }
                    let read = matches!(tool.access, Access::Read)
                        || (matches!(tool.access, Access::PreviewOrWrite) && !session.writable())
                        || (matches!(tool.access, Access::ReadWriteExecute)
                            && !session.writable()
                            && !session.executable());
                    // Only what differs from MCP's defaults (readOnlyHint false, openWorldHint
                    // true), and destructiveHint only where it applies (not read-only): the same
                    // meaning in fewer bytes of the 32 KiB tools/list budget.
                    let annotations = if read {
                        json!({"readOnlyHint": true, "openWorldHint": false})
                    } else {
                        json!({"destructiveHint": !crate::schema::destructive_commands(tool.name).is_empty(),
                            "openWorldHint": false})
                    };
                    entries.push(json!({
                        "name": tool.name, "description": tool.description, "inputSchema": tool.input,
                        "annotations": annotations
                    }));
                }
                json!({"tools":entries})
            }
            "tools/call" => {
                let Some(params) = params else {
                    return Some(error(id, -32602, "Expected tool name and arguments"));
                };
                let Some((name, access)) = session
                    .tools()
                    .iter()
                    .find(|t| Some(t.name) == params["name"].as_str())
                    .map(|tool| (tool.name, tool.access))
                else {
                    return Some(error(id, -32602, "Unknown tool name"));
                };
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                if !args.is_object() {
                    return Some(error(id, -32602, "Tool arguments must be an object"));
                }
                // Reject a queued call before any tool dispatch, including host-level
                // commands and retries that could otherwise return a cached answer.
                let result = session
                    .session_mut()
                    .map_or(Ok(()), |s| s.check_binding())
                    .and_then(|()| session.call_with(name, access, args, files));
                let (is_error, mut data) = match result {
                    Ok(data) => (false, data),
                    Err(e) => (true, e),
                };
                let image = if name == "animator_sample" && !is_error {
                    data.as_object_mut().and_then(|v| v.remove("image"))
                } else {
                    None
                };
                let mut content = vec![json!({"type":"text","text":data.to_string()})];
                content.extend(image);
                json!({"structuredContent":data,"content":content,"isError":is_error})
            }
            _ => return Some(error(id, -32601, "Method not found")),
        };
        Some(reply(id, result))
    }
}

/// Answers one frame from `server`'s client: a parse error, or the request's answer (none for
/// a notification).
pub(crate) fn respond(server: &mut Server, session: &mut Host, frame: &[u8]) -> Option<Value> {
    respond_with(server, session, frame, None)
}

/// [`respond`], with the project of the program lending the map for a file action.
pub(crate) fn respond_with(
    server: &mut Server,
    session: &mut Host,
    frame: &[u8],
    files: Option<&mut dyn LentFiles>,
) -> Option<Value> {
    match serde_json::from_slice(frame) {
        Ok(request) => server.dispatch(session, request, files),
        Err(_) => Some(error(&Value::Null, -32700, "Parse error")),
    }
}

/// Reads one frame of at most 1 MiB, ending at a newline. `Ok(false)` is the end of input.
pub(crate) fn read_frame(input: &mut impl BufRead, frame: &mut Vec<u8>) -> io::Result<bool> {
    frame.clear();
    let n = input
        .by_ref()
        .take(MAX_FRAME + 1)
        .read_until(b'\n', frame)?;
    if n == 0 {
        return Ok(false);
    }
    if u64::try_from(n).unwrap_or(u64::MAX) > MAX_FRAME {
        return Err(io::Error::other("MCP frame exceeds 1 MiB"));
    }
    Ok(true)
}

pub fn serve(mut session: Host, mut input: impl BufRead, mut output: impl Write) -> io::Result<()> {
    // One client, launched with the host's own grant: nothing narrows it.
    let mut server = Server::new(Permissions {
        write: true,
        execute: true,
    });
    let mut frame = Vec::new();
    while read_frame(&mut input, &mut frame)? {
        let was_cold = session.is_cold();
        let response = respond(&mut server, &mut session, &frame);
        if let Some(response) = response {
            serde_json::to_writer(&mut output, &response)?;
            output.write_all(b"\n")?;
            if was_cold && !session.is_cold() {
                serde_json::to_writer(
                    &mut output,
                    &json!({"jsonrpc":"2.0","method":"notifications/tools/list_changed"}),
                )?;
                output.write_all(b"\n")?;
            }
            output.flush()?;
        }
    }
    Ok(())
}
