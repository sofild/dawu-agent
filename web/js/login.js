/**
 * Login page controller.
 */

import { apiGet, apiPost } from "./api.js";
import { hydrateIcons, icon } from "./ui.js";

function setError(message) {
  const el = document.getElementById("error-message");
  if (el) el.textContent = message || "";
}

function setLoading(loading) {
  const btn = document.getElementById("login-btn");
  const input = document.getElementById("password");
  if (!btn) return;
  btn.disabled = loading;
  if (input) input.disabled = loading;
  const label = btn.querySelector(".btn-label");
  if (label) label.textContent = loading ? "验证中…" : "进入工作台";
}

async function initLogin() {
  hydrateIcons();
  const form = document.getElementById("login-form");
  const passwordInput = document.getElementById("password");
  const toggleBtn = document.getElementById("toggle-password-btn");
  if (!form || !passwordInput) return;

  if (toggleBtn) {
    toggleBtn.innerHTML = icon("eye", 16);
    toggleBtn.addEventListener("click", () => {
      const visible = passwordInput.type === "text";
      passwordInput.type = visible ? "password" : "text";
      toggleBtn.innerHTML = icon(visible ? "eye" : "eye-off", 16);
      toggleBtn.setAttribute("aria-label", visible ? "显示密码" : "隐藏密码");
      passwordInput.focus();
    });
  }

  try {
    const me = await apiGet("/api/auth/me", { redirectOn401: false });
    if (me && me.authenticated) {
      window.location.replace("/app");
      return;
    }
  } catch {
    /* not logged in: stay on the form */
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const password = passwordInput.value;
    if (!password.trim()) {
      setError("请输入访问密码");
      passwordInput.focus();
      return;
    }
    setError("");
    setLoading(true);
    try {
      await apiPost("/api/auth/login", { password }, { redirectOn401: false });
      window.location.href = "/app";
    } catch (error) {
      setError(error?.message || "登录失败，请检查密码");
      setLoading(false);
      passwordInput.select();
    }
  });

  passwordInput.focus();
}

initLogin();
