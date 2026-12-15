use crate::{project::Host, schema::Access};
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
struct Server {
    session: Host,
    phase: Phase,
}
fn error(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}
fn reply(id: &Value, result: Value) -> Value {
    json!({"jsonrpc":"2.0","id":id,"result":result})
}

impl Server {
    fn dispatch(&mut self, request: Value) -> Option<Value> {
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
                self.session.set_actor(client);
                self.phase = Phase::Negotiated;
                json!({"protocolVersion":VERSION,"capabilities":{"tools":{"listChanged":true}},"serverInfo":{"name":"patina-mcp","version":env!("CARGO_PKG_VERSION")}})
            }
            "ping" => json!({}),
            _ if self.phase != Phase::Ready => {
                return Some(error(id, -32002, "Complete the initialize handshake first"));
            }
            "tools/list" => {
                let mut entries = Vec::new();
                for tool in self.session.tools() {
                    if (!self.session.writable() && matches!(tool.access, Access::Write))
                        || (!self.session.executable() && matches!(tool.access, Access::Execute))
                    {
                        continue;
                    }
                    let read = matches!(tool.access, Access::Read)
                        || (matches!(tool.access, Access::PreviewOrWrite)
                            && !self.session.writable());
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
                let Some((name, access)) = self
                    .session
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
                let (is_error, mut data) = match self.session.call(name, access, args) {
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

pub fn serve(session: Host, mut input: impl BufRead, mut output: impl Write) -> io::Result<()> {
    let mut server = Server {
        session,
        phase: Phase::New,
    };
    let mut frame = Vec::new();
    loop {
        frame.clear();
        let n = input
            .by_ref()
            .take(MAX_FRAME + 1)
            .read_until(b'\n', &mut frame)?;
        if n == 0 {
            return Ok(());
        }
        if u64::try_from(n).unwrap_or(u64::MAX) > MAX_FRAME {
            return Err(io::Error::other("MCP frame exceeds 1 MiB"));
        }
        let was_cold = server.session.is_cold();
        let response = match serde_json::from_slice(&frame) {
            Ok(request) => server.dispatch(request),
            Err(_) => Some(error(&Value::Null, -32700, "Parse error")),
        };
        if let Some(response) = response {
            serde_json::to_writer(&mut output, &response)?;
            output.write_all(b"\n")?;
            if was_cold && !server.session.is_cold() {
                serde_json::to_writer(
                    &mut output,
                    &json!({"jsonrpc":"2.0","method":"notifications/tools/list_changed"}),
                )?;
                output.write_all(b"\n")?;
            }
            output.flush()?;
        }
    }
}
