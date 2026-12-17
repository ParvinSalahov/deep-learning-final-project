// The browser only sends a session cookie. Modal credentials stay on the Worker.
class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function session(request, db, headers) {
  const key = request.headers
    .get("Cookie")
    ?.match(/(?:^|; *)elan=([a-f0-9-]{36})(?:;|$)/)?.[1];
  if (
    key &&
    (await db
      .prepare("SELECT id FROM sessions WHERE id=? AND demo_name IS NULL")
      .bind(key)
      .first())
  )
    return key;
  const id = crypto.randomUUID();
  await db.prepare("INSERT INTO sessions (id) VALUES (?)").bind(id).run();
  const secure = request.url.startsWith("https:") ? "; Secure" : "";
  headers.set(
    "Set-Cookie",
    "elan=" + id + "; Path=/; Max-Age=2592000; HttpOnly; SameSite=Lax" + secure,
  );
  return id;
}

async function profile(db, id) {
  const [choices, saved, purchased] = await db.batch([
    db
      .prepare("SELECT kind,value FROM preferences WHERE session_id=?")
      .bind(id),
    db
      .prepare(
        "SELECT product_id FROM favorites WHERE session_id=? ORDER BY created_at DESC, rowid DESC",
      )
      .bind(id),
    db
      .prepare(
        "SELECT product_id FROM interactions WHERE session_id=? AND type='purchase' ORDER BY created_at DESC,id DESC LIMIT 20",
      )
      .bind(id),
  ]);
  const values = (kind) =>
    choices.results.filter((p) => p.kind === kind).map((p) => p.value);
  return {
    styles: values("style"),
    colors: values("color"),
    favorites: saved.results.map((p) => String(p.product_id)),
    history: purchased.results.reverse().map((p) => String(p.product_id)),
  };
}

async function modal(env, path, data) {
  if (!env.MODAL_API_KEY) throw new HttpError(503, "Model key missing");
  const response = await fetch(env.MODAL_URL + path, {
    method: data ? "POST" : "GET",
    headers: {
      "X-API-Key": env.MODAL_API_KEY,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(data),
    redirect: "manual",
    signal: AbortSignal.timeout(60000),
  });
  if (!response.ok)
    throw new HttpError(502, "Recommendation service unavailable");
  return response.json();
}

async function dispatch(request, env, headers) {
  const db = env.DB;
  const url = new URL(request.url);
  const path = url.pathname.slice(4);
  const method = request.method;
  if (
    request.headers.has("Origin") &&
    request.headers.get("Origin") !== url.origin
  )
    throw new HttpError(403, "Invalid origin");
  if (method === "GET" && path === "/catalog") {
    const { results } = await db
      .prepare("SELECT * FROM products ORDER BY launched_on DESC,id")
      .all();
    return results.map((p) => ({ ...p, id: String(p.id) }));
  }
  if (method === "GET" && path === "/profile") {
    const id = await session(request, db, headers);
    const { results } = await db
      .prepare(
        "SELECT demo_name FROM sessions WHERE demo_name IS NOT NULL ORDER BY demo_name",
      )
      .all();
    return {
      ...(await profile(db, id)),
      personas: results.map((p) => p.demo_name),
    };
  }
  const key = request.headers
    .get("Cookie")
    ?.match(/(?:^|; *)elan=([a-f0-9-]{36})(?:;|$)/)?.[1];
  if (
    !key ||
    !(await db
      .prepare("SELECT id FROM sessions WHERE id=? AND demo_name IS NULL")
      .bind(key)
      .first())
  )
    throw new HttpError(401, "Refresh to start a session");
  if (method === "POST") {
    if (!request.headers.get("Content-Type")?.startsWith("application/json"))
      throw new HttpError(415, "Expected JSON");
    const body = await request.json().catch(() => null);
    if (!body || typeof body !== "object")
      throw new HttpError(400, "Invalid request");
    if (path === "/preferences") {
      const statements = [
        db.prepare("DELETE FROM preferences WHERE session_id=?").bind(key),
      ];
      for (const kind of ["style", "color"]) {
        const choices = body[kind + "s"];
        if (!Array.isArray(choices) || choices.length > 20)
          throw new HttpError(400, "Invalid preferences");
        const options = await db
          .prepare("SELECT DISTINCT " + kind + " AS value FROM products")
          .all();
        for (const value of new Set(choices)) {
          if (!options.results.some((p) => p.value === value))
            throw new HttpError(400, "Unknown preference");
          statements.push(
            db
              .prepare("INSERT INTO preferences VALUES (?,?,?)")
              .bind(key, kind, value),
          );
        }
      }
      await db.batch(statements);
      return { ok: true };
    }
    if (path === "/favorite" || path === "/view") {
      if (
        typeof body.id !== "string" ||
        !/^\d{7}$/.test(body.id) ||
        !(await db
          .prepare("SELECT id FROM products WHERE id=?")
          .bind(body.id)
          .first())
      )
        throw new HttpError(400, "Unknown product");
      const event = (type) =>
        db
          .prepare(
            "INSERT INTO interactions (session_id,product_id,type) VALUES (?,?,?)",
          )
          .bind(key, body.id, type);
      if (path === "/view") await event("view").run();
      else if (body.saved === true)
        await db.batch([
          db
            .prepare(
              "INSERT OR IGNORE INTO favorites (session_id,product_id) VALUES (?,?)",
            )
            .bind(key, body.id),
          event("favorite"),
        ]);
      else if (body.saved === false)
        await db
          .prepare("DELETE FROM favorites WHERE session_id=? AND product_id=?")
          .bind(key, body.id)
          .run();
      else throw new HttpError(400, "Expected saved flag");
      return { ok: true };
    }
  }
  if (method === "GET" && /^\/similar\/\d{7}$/.test(path))
    return modal(env, path + "?top_k=4");
  if (method === "GET" && (path === "/compare" || path === "/recommend")) {
    let id = key;
    const name = url.searchParams.get("persona");
    if (name && name !== "Guest") {
      const demo = await db
        .prepare("SELECT id FROM sessions WHERE demo_name=?")
        .bind(name)
        .first();
      if (!demo) throw new HttpError(404, "Unknown demo shopper");
      id = demo.id;
    }
    const p =
      name === "Guest"
        ? { history: [], favorites: [], styles: [], colors: [] }
        : await profile(db, id);
    const favorites = p.favorites.slice(0, 50);
    const result = await modal(env, path, {
      history_ids: p.history,
      favorite_ids: favorites,
      styles: p.styles,
      colors: p.colors,
      mode: "reranked",
      top_k: 12,
    });
    if (result.model_version === "synthetic-v1")
      throw new HttpError(503, "Neural ranking is awaiting the model update.");
    // Attach the same snapshot used for this comparison, without session identifiers.
    if (path === "/compare") {
      result.shopper = { ...p, favorites };
    }
    return result;
  }
  throw new HttpError(404, "Unknown endpoint");
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const legacy = url.pathname.match(/^\/products\/(\d+)\/?$/);
    if (legacy)
      return Response.redirect(url.origin + "/products?id=" + legacy[1], 302);
    if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(request);
    const headers = new Headers({ "Cache-Control": "private, no-store" });
    try {
      const client = request.headers.get("CF-Connecting-IP") || "local";
      if (!(await env.LIMIT.limit({ key: client })).success)
        throw new HttpError(429, "Too many requests. Try again in a minute.");
      const result = await dispatch(request, env, headers);
      return Response.json(result, { headers });
    } catch (error) {
      const known = error instanceof HttpError;
      if (!known) console.error(error.name, error.message);
      return Response.json(
        { error: known ? error.message : "Service unavailable" },
        { status: known ? error.status : 503, headers },
      );
    }
  },
};
