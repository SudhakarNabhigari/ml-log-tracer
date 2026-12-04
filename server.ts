import { spawn, ChildProcess } from "child_process";
import express, { Request, Response } from "express";
import fs from "fs";
import http from "http";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function resolveExpressPort(): number {
  const portArgIdx = process.argv.findIndex((a) => a === "--port");
  if (portArgIdx !== -1 && process.argv[portArgIdx + 1]) {
    return Number(process.argv[portArgIdx + 1]);
  }
  const eqArg = process.argv.find((a) => a.startsWith("--port="));
  if (eqArg) {
    return Number(eqArg.split("=")[1]);
  }
  const envPort = Number(process.env.PORT || 3000);
  // In container shells where nginx already occupies 8080, default Express back to 3000
  return envPort === 8080 ? 3000 : envPort;
}

const PORT = resolveExpressPort();
const FASTAPI_BIND_HOST = process.env.FASTAPI_HOST || "0.0.0.0";
const FASTAPI_CONNECT_HOST = FASTAPI_BIND_HOST === "0.0.0.0" ? "127.0.0.1" : FASTAPI_BIND_HOST;
const FASTAPI_PORT = Number(process.env.FASTAPI_PORT || 8765);

let pythonProc: ChildProcess | null = null;

function resolvePythonBin(): string {
  const venvPython = path.join(__dirname, ".venv", "bin", "python");
  if (fs.existsSync(venvPython)) {
    return venvPython;
  }
  return "python3";
}

function checkBackendHealth(): Promise<boolean> {
  return new Promise((resolve) => {
    const req = http.get(
      { host: FASTAPI_CONNECT_HOST, port: FASTAPI_PORT, path: "/health", timeout: 1000 },
      (res) => {
        res.resume();
        resolve(res.statusCode === 200);
      }
    );
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function ensureFastApiRunning(): Promise<void> {
  const alreadyUp = await checkBackendHealth();
  if (alreadyUp) {
    console.log(`[Log Tracer] FastAPI backend already running on ${FASTAPI_CONNECT_HOST}:${FASTAPI_PORT}`);
    return;
  }

  const pythonBin = resolvePythonBin();
  console.log(`[Log Tracer] Starting FastAPI ML backend (${pythonBin}) on ${FASTAPI_BIND_HOST}:${FASTAPI_PORT}...`);
  pythonProc = spawn(
    pythonBin,
    ["-m", "uvicorn", "backend.main:app", "--host", FASTAPI_BIND_HOST, "--port", String(FASTAPI_PORT)],
    {
      cwd: __dirname,
      stdio: ["ignore", "pipe", "pipe"],
      env: process.env,
    }
  );

  pythonProc.stdout?.on("data", (chunk) => {
    process.stdout.write(`[FastAPI] ${chunk}`);
  });
  pythonProc.stderr?.on("data", (chunk) => {
    process.stderr.write(`[FastAPI] ${chunk}`);
  });
  pythonProc.on("exit", (code) => {
    console.log(`[FastAPI] Process exited with code ${code}`);
    pythonProc = null;
  });

  // Wait up to 15s for FastAPI to become healthy
  for (let i = 0; i < 30; i++) {
    if (await checkBackendHealth()) {
      console.log("[Log Tracer] FastAPI backend is ready.");
      return;
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  console.warn("[Log Tracer] FastAPI backend did not respond in time; continuing server startup.");
}

function proxyApiRequest(req: Request, res: Response): void {
  const options: http.RequestOptions = {
    hostname: FASTAPI_CONNECT_HOST,
    port: FASTAPI_PORT,
    path: req.originalUrl,
    method: req.method,
    headers: {
      ...req.headers,
      host: `${FASTAPI_CONNECT_HOST}:${FASTAPI_PORT}`,
    },
  };

  const proxyReq = http.request(options, (proxyRes) => {
    res.writeHead(proxyRes.statusCode || 502, proxyRes.headers);
    proxyRes.pipe(res, { end: true });
  });

  proxyReq.on("error", (err) => {
    console.error("[Proxy Error]", err.message);
    if (!res.headersSent) {
      res.status(502).json({
        detail: "FastAPI ML backend is unavailable. Ensure Python dependencies and trained model artifacts exist.",
      });
    }
  });

  req.pipe(proxyReq, { end: true });
}

async function startServer() {
  await ensureFastApiRunning();

  const app = express();

  // Stream /api/* directly to FastAPI before any body parsers
  app.use("/api", (req, res) => {
    proxyApiRequest(req, res);
  });

  const distDir = path.resolve(__dirname, "dist");
  const isProd = process.env.NODE_ENV === "production" && fs.existsSync(distDir);

  if (isProd) {
    app.use(express.static(distDir));
    app.get("/{*splat}", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  } else {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  const server = app.listen(PORT, "0.0.0.0", () => {
    console.log(`[Log Tracer] Full-stack server listening on http://0.0.0.0:${PORT}`);
  });

  const cleanup = () => {
    server.close();
    if (pythonProc && !pythonProc.killed) {
      pythonProc.kill("SIGTERM");
    }
    process.exit(0);
  };

  process.on("SIGINT", cleanup);
  process.on("SIGTERM", cleanup);
}

startServer().catch((err) => {
  console.error("Failed to start Log Tracer server:", err);
  process.exit(1);
});
