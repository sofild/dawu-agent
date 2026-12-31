/**
 * Backend API client, including the fetch-based SSE chat stream.
 */

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function redirectToLogin() {
  if (window.location.pathname !== "/login") {
    window.location.href = "/login";
  }
}

function extractDetail(data, fallback) {
  if (!data) return fallback;
  if (typeof data === "string") return data.slice(0, 300) || fallback;
  if (typeof data.detail === "string") return data.detail;
  if (Array.isArray(data.detail)) {
    return data.detail.map((item) => item.msg || JSON.stringify(item)).join("; ");
  }
  return fallback;
}

export async function apiRequest(path, options = {}) {
  const {
    method = "GET",
    body,
    signal,
    redirectOn401 = true,
  } = options;
  let response;
  try {
    response = await fetch(path, {
      method,
      credentials: "same-origin",
      headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (error) {
    if (error && error.name === "AbortError") throw error;
    throw new ApiError("网络请求失败，请检查服务是否正常运行", 0);
  }
  if (response.status === 401 && redirectOn401) {
    redirectToLogin();
    throw new ApiError("登录已失效，请重新登录", 401);
  }
  const contentType = response.headers.get("content-type") || "";
  let data = null;
  if (contentType.includes("json")) {
    data = await response.json().catch(() => null);
  } else {
    data = await response.text().catch(() => "");
  }
  if (!response.ok) {
    throw new ApiError(
      extractDetail(data, `请求失败（${response.status}）`),
      response.status
    );
  }
  return data;
}

export const apiGet = (path, options = {}) => apiRequest(path, { ...options, method: "GET" });
export const apiPost = (path, body = {}, options = {}) =>
  apiRequest(path, { ...options, method: "POST", body });

function parseSseBlock(block, onEvent) {
  const dataLines = [];
  block.split("\n").forEach((line) => {
    if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  });
  if (!dataLines.length) return;
  const raw = dataLines.join("\n");
  try {
    const payload = JSON.parse(raw);
    if (payload && typeof payload === "object") onEvent(payload);
  } catch (error) {
    console.warn("Ignoring malformed SSE payload", error);
  }
}

/**
 * POST /api/chat/stream and parse SSE frames from the response body.
 * The caller controls cancellation through an AbortSignal.
 */
export async function streamChat(message, sessionId, { signal, onEvent, onOpen } = {}) {
  let response;
  try {
    response = await fetch("/api/chat/stream", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, session_id: sessionId }),
      signal,
    });
  } catch (error) {
    if (error && error.name === "AbortError") throw error;
    throw new ApiError("无法连接到会话服务，请稍后重试", 0);
  }
  if (response.status === 401) {
    redirectToLogin();
    throw new ApiError("登录已失效，请重新登录", 401);
  }
  if (!response.ok) {
    const contentType = response.headers.get("content-type") || "";
    let payload = null;
    if (contentType.includes("json")) {
      payload = await response.json().catch(() => null);
    } else {
      payload = await response.text().catch(() => "");
    }
    throw new ApiError(
      extractDetail(payload, `发送失败（${response.status}）`),
      response.status
    );
  }
  const resolvedSessionId = response.headers.get("x-session-id") || sessionId;
  if (typeof onOpen === "function") onOpen({ sessionId: resolvedSessionId });
  if (!response.body) {
    throw new ApiError("浏览器不支持流式响应", 0);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      buffer = buffer.replace(/\r\n/g, "\n");
      let boundary = buffer.indexOf("\n\n");
      while (boundary !== -1) {
        const block = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        if (block.trim()) parseSseBlock(block, onEvent);
        boundary = buffer.indexOf("\n\n");
      }
    }
    buffer += decoder.decode();
    buffer = buffer.replace(/\r\n/g, "\n");
    if (buffer.trim()) {
      buffer.split("\n\n").forEach((block) => {
        if (block.trim()) parseSseBlock(block, onEvent);
      });
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      /* stream already closed */
    }
  }
  return { sessionId: resolvedSessionId };
}

export function getSessions(limit = 50) {
  return apiGet(`/api/sessions?limit=${encodeURIComponent(limit)}`);
}

export function getSession(sessionId) {
  return apiGet(`/api/sessions/${encodeURIComponent(sessionId)}`);
}

export function clearSession(sessionId) {
  return apiPost(`/api/chat/clear?session_id=${encodeURIComponent(sessionId)}`, {});
}

export function respondPermission(sessionId, toolUseId, approved, alwaysAllow = false) {
  return apiPost("/api/chat/permission", {
    session_id: sessionId,
    tool_use_id: toolUseId,
    approved,
    always_allow: alwaysAllow,
  });
}

/** “确认正确”：把本轮成功查询沉淀为可信解法（语义指标 / 配方可后续复用）。 */
export function confirmAnswer(sessionId, body = {}) {
  return apiPost("/api/chat/confirm", { session_id: sessionId, ...body });
}

export function getAgentInfo() {
  return apiGet("/api/agent/info");
}

export function getDataOverview() {
  return apiGet("/api/data/overview");
}

export function getSourceTables(source) {
  return apiGet(`/api/data/sources/${encodeURIComponent(source)}/tables`);
}

export function getTableDetail({ source, schema = "", table }) {
  const params = new URLSearchParams({ source, table });
  if (schema) params.set("schema", schema);
  return apiGet(`/api/data/table?${params.toString()}`);
}

export function getRelationships(status = "") {
  const suffix = status ? `?status=${encodeURIComponent(status)}` : "";
  return apiGet(`/api/data/relationships${suffix}`);
}

export function updateRelationship(relId, status) {
  return apiPost(`/api/data/relationships/${encodeURIComponent(relId)}`, { status });
}

export function logout() {
  return apiPost("/api/auth/logout", {}, { redirectOn401: false });
}

export function downloadUrl(path) {
  return `/api/download?path=${encodeURIComponent(path)}`;
}

export function getFilePreview(path) {
  return apiGet(`/api/preview?path=${encodeURIComponent(path)}`);
}
