(function (global) {
  const TOKEN_KEY = "sms_token";

  function authHeaders() {
    const t = localStorage.getItem(TOKEN_KEY);
    return t ? { Authorization: "Bearer " + t } : {};
  }

  async function api(path, opts) {
    const o = opts == null ? {} : opts;
    const r = await fetch(path, {
      ...o,
      headers: { ...(o.headers || {}), ...authHeaders() },
    });
    const text = await r.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
    if (!r.ok) {
      let msg = text;
      if (typeof data === "object" && data !== null && data.detail !== undefined) {
        msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
      throw new Error(msg);
    }
    return data;
  }

  async function me() {
    return api("/api/auth/me");
  }

  function setToken(tok) {
    if (tok) localStorage.setItem(TOKEN_KEY, tok);
    else localStorage.removeItem(TOKEN_KEY);
  }

  function logout() {
    setToken(null);
    window.location.href = "/login";
  }

  /**
   * @param {string[]} allowed - e.g. ['admin'] or ['researcher','admin']
   * @returns {Promise<object|null>} user or null after redirect
   */
  async function requireRole(allowed) {
    const t = localStorage.getItem(TOKEN_KEY);
    if (!t) {
      window.location.href = "/login";
      return null;
    }
    let u;
    try {
      u = await me();
    } catch {
      setToken(null);
      window.location.href = "/login";
      return null;
    }
    if (!allowed.includes(u.role)) {
      const map = { admin: "/app/admin", researcher: "/app/researcher", user: "/app/user" };
      window.location.href = map[u.role] || "/app/user";
      return null;
    }
    return u;
  }

  function roleHome(role) {
    const map = { admin: "/app/admin", researcher: "/app/researcher", user: "/app/user" };
    return map[role] || "/app/user";
  }

  global.SmsApp = {
    api,
    me,
    setToken,
    logout,
    authHeaders,
    requireRole,
    roleHome,
  };
})(window);
